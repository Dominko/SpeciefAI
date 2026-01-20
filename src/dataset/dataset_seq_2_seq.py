import json
import numpy as np
import torch
import datasets
import os

from src.utils import LargeWeightedRandomSampler

from ..configs import DatasetConfigs
from ..constants import START_TOKEN, AA_DICT
from .bpe_tokenizer import BPE_Tokenizer
from .tokenizer import Tokenizer
from ..utils.DataCollatorForT5MLM import DataCollatorForT5MLM


from transformers.utils.generic import PaddingStrategy

# from datasets import set_caching_enabled

from tqdm import tqdm

from transformers import PreTrainedTokenizer

def load_sequences_file(filename):
    with open(filename, "r") as file:
        viral_seqs = file.readlines()
    return np.array([viral_seq.replace("\n", "") for viral_seq in viral_seqs])

class SequenceDatasetS2S:
    def __init__(
        self,
        dataset_configs: DatasetConfigs,
        tokenizer: PreTrainedTokenizer,
        split: str,
        max_seq_len: int,
        target_length: int,
        sequence_one_hot: bool = True,
        label_one_hot: bool = True,
        prepend_start_token: bool = False,
        num_workers: int = 4,
        run_validation: bool = True,
    ):
        self.max_seq_len = max_seq_len
        self.sequence_one_hot = sequence_one_hot
        self.label_one_hot = label_one_hot
        self.prepend_start_token = prepend_start_token
        self.tokenizer = tokenizer

        self.species_counts_path = dataset_configs.dataset_freqs_path

        # Intialise datasets
        if split == "train":
            output_sequences_path = dataset_configs.train.output_sequences_path
        elif split == "val":
            output_sequences_path = dataset_configs.val.output_sequences_path
        elif split == "test":
            output_sequences_path = dataset_configs.test.output_sequences_path
        elif split == "sample":
            output_sequences_path = dataset_configs.sample.output_sequences_path

        print("Loading sequences from:", output_sequences_path)

        self.sequences = datasets.load_dataset("csv", 
                                               data_files=output_sequences_path, 
                                               column_names=['species', 'run', 'chain_type', 'sequence', 'cdr1', 'cdr2', 'cdr3', 'fwr1', 'fwr2', 'fwr3', 'fwr4'],
                                            #    download_mode="force_redownload"
                                               )["train"]
        print(f"Loaded {len(self.sequences)} sequences for split '{split}'")

        if (dataset_configs.dataset_temperature is not None and dataset_configs.dataset_rebalance_strength is not None):
            raise ValueError("Only one of dataset_temperature or dataset_rebalance_strength should be set.")

        if (dataset_configs.dataset_temperature is not None or dataset_configs.dataset_rebalance_strength is not None) and self.species_counts_path is None:
            print("Calculating species counts for reweighting...")
            self.species_counts = {}
            for entry in tqdm(self.sequences):
                species = entry['species']
                if species not in self.species_counts:
                    self.species_counts[species] = 0
                self.species_counts[species] += 1
                
        # set_caching_enabled(False)
        print("Tokenizing sequences...")
        self.sequences = self.sequences.map(
                tokenize_function,
                batched=True,
                fn_kwargs={
                    'tokenizer': self.tokenizer,
                    'prepend_start_token': self.prepend_start_token,
                },
                remove_columns=['species', 'run', 'chain_type', 'sequence', 'cdr1', 'cdr2', 'cdr3', 'fwr1', 'fwr2', 'fwr3', 'fwr4'],
                num_proc=num_workers,
                # load_from_cache_file=False
            )
        print("Tokenization complete.")

        # print(self.sequences[0]["input_ids"])
        # print("\r\n" + self.tokenizer.decode(self.sequences[0]["input_ids"]) + "\r\n")
        # raise NotImplementedError()

        # TODO: Consider whether we want the target length to be max_seq_len or the "target lenght" at PT

        # self.data_collator = DataCollatorForT5MLM(
        #     tokenizer=self.tokenizer,
        #     noise_density=dataset_configs.corrupted_percentage,
        #     mean_noise_span_length=dataset_configs.mean_noise_span_length,
        #     input_length=self.max_seq_len,
        #     target_length=target_length,
        #     pad_token_id=self.tokenizer.pad_token_id,
        #     decoder_start_token_id=self.tokenizer.bos_token_id,
        # )


        self.data_collator = DataCollatorForT5MLM(
            tokenizer=self.tokenizer,
            noise_density=dataset_configs.corrupted_percentage,
            mean_noise_span_length=dataset_configs.mean_noise_span_length,
            input_length=self.max_seq_len,
            target_length=self.max_seq_len,
            pad_token_id=self.tokenizer.pad_token_id,
            max_sentinel_token_idx = self.tokenizer.additional_special_tokens_ids[0],
            decoder_start_token_id=self.tokenizer.bos_token_id,
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]
    
    def getCollator(self):
        return self.data_collator
    
    def getTemperatureSampler(self, temperature: float = 1.0):
        print("Creating weighted sampler with temperature:", temperature)
        weights = []
        if self.species_counts_path is not None:
            with open(self.species_counts_path, "r") as file:
                self.species_counts = json.load(file) 

        for entry in self.sequences:
            species = entry['species']
            count = self.species_counts[species]
            weight = 1.0 / (count ** temperature)
            weights.append(weight)
        sampler = LargeWeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        print("Sampler created.")
        return sampler
        
def tokenize_function(examples, tokenizer, prepend_start_token):
        examples["species"] = ["mouse" if species in ["mouse_BALB/c", 
                                                  "mouse_RAG2-GFP/129Sve",
                                                  "mouse_Swiss-Webster",
                                                  "HIS-Mouse",
                                                  "mouse_C57BL/6"] else species for species in examples["species"]]
        # print(examples)
        # Concatenate relevant fields into a single string for each example
        concatenated = [
            "<" + chain_type +"><" + species + ">" +  sequence
            for chain_type, species, sequence in zip(
            examples["chain_type"], examples["species"], examples["sequence"]
            )
        ]

        tokenizer_out = tokenizer(
            text=concatenated,
            return_attention_mask=False,
            # max_length=in_length,
            # pad_to_multiple_of=in_length,
            # padding=PaddingStrategy.DO_NOT_PAD,
        )
        

        for i in range(0, len(tokenizer_out["input_ids"])):
            if prepend_start_token:
                # TODO handle whitespace gracefully
                tokenizer_out["input_ids"][i][0] = tokenizer.bos_token_id
            else:
                raise NotImplementedError("Currently prepend_start_token must be True. If using multiple processing, whitespace token is added at the start despite the flag being false.")

        return tokenizer_out