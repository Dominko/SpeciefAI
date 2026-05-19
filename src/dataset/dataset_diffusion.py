import numpy as np
import pandas as pd
import torch

from src.utils.DataSaverCollator import DataSaverCollator
from src.utils.LargeWeightedRandomSampler import LargeWeightedRandomSampler
from src.utils.PrecomputedClassWeightedSampler import PrecomputedClassWeightedSampler

from ..configs import DatasetConfigs
from ..constants import START_TOKEN, AA_DICT
from .bpe_tokenizer import BPE_Tokenizer
from .tokenizer import Tokenizer

from transformers import PreTrainedTokenizer, DefaultDataCollator
import datasets

from tqdm import tqdm
import json

def load_sequences_file(filename):
    with open(filename, "r") as file:
        viral_seqs = file.readlines()
    return [viral_seq.replace("\n", "") for viral_seq in viral_seqs]

class SequenceDataset:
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
        input_only: bool = False,
    ):
        self.max_seq_len = max_seq_len
        self.sequence_one_hot = sequence_one_hot
        self.label_one_hot = label_one_hot
        self.prepend_start_token = prepend_start_token
        self.tokenizer = tokenizer

        self.species_counts_path = dataset_configs.dataset_freqs_path

        column_names=['species', 'run', 'chain_type', 'sequence', 'cdr1', 'cdr2', 'cdr3', 'fwr1', 'fwr2', 'fwr3', 'fwr4']
        columns_to_remove = ['run', 'chain_type', 'sequence', 'cdr1', 'cdr2', 'cdr3', 'fwr1', 'fwr2', 'fwr3', 'fwr4']
        # Intialise datasets
        if split == "train":
            output_sequences_path = dataset_configs.train.output_sequences_path
        elif split == "val":
            output_sequences_path = dataset_configs.val.output_sequences_path
        elif split == "test":
            output_sequences_path = dataset_configs.test.output_sequences_path
        elif split == "sample":
            output_sequences_path = dataset_configs.sample.output_sequences_path
            if input_only:
                column_names = ['species', 'run', 'chain_type', 'cdr1', 'cdr2', 'cdr3']
                columns_to_remove = ['run', 'chain_type', 'sequence', 'cdr1', 'cdr2', 'cdr3']

        print("Loading sequences from:", output_sequences_path)

        self.sequences = datasets.load_dataset("csv", 
                                               data_files=output_sequences_path, 
                                               column_names=column_names,
                                            #    download_mode="force_redownload"
                                               )["train"]
        print(f"Loaded {len(self.sequences)} sequences for split '{split}'")
        
        if (dataset_configs.dataset_temperature is not None and dataset_configs.dataset_rebalance_strength is not None):
            raise ValueError("Only one of dataset_temperature or dataset_rebalance_strength should be set.")

        if (dataset_configs.dataset_temperature is not None or dataset_configs.dataset_rebalance_strength is not None) and self.species_counts_path is None:
            print("Calculating species counts for reweighting...")
            self.species_counts = {}
            self.species_list = []
            for entry in tqdm(self.sequences):
                species = entry['species']
                self.species_list.append(species)
                if species not in self.species_counts:
                    self.species_counts[species] = 0
                self.species_counts[species] += 1

        if dataset_configs.save_randomized_sequences and split == "train":
            columns_to_remove = []

        print("Tokenizing sequences...")
        self.sequences = self.sequences.map(
                tokenize_function,
                batched=True,
                fn_kwargs={
                    'tokenizer': self.tokenizer,
                    'prepend_start_token': self.prepend_start_token,
                    'max_seq_len': self.max_seq_len,
                    'input_only': input_only
                },
                remove_columns=columns_to_remove,
                num_proc=num_workers,
                # load_from_cache_file=False
            )
        print("Tokenization complete.")
        
        if dataset_configs.save_randomized_sequences and split == "train":
            self.data_collator = DataSaverCollator(dataset_configs.save_randomized_sequences_path)
        else:
            self.data_collator = DefaultDataCollator()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]
    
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
    
    def getPrecomputedClassWeightedSampler(self, indices_file, rebalance_strength: float = 0.5, batch_size: int = 64):
        print("Creating precomputed class weighted sampler with rebalance strength:", rebalance_strength)
        if self.species_counts_path is not None:
            with open(self.species_counts_path, "r") as file:
                self.species_counts = json.load(file) 

        sampler = PrecomputedClassWeightedSampler(
            class_index_dir=indices_file,
            rebalance_strength=rebalance_strength,
            batch_size=batch_size  # Dummy value, not used in this context
        )
        print("Sampler created.")
        return sampler

    def getCollator(self):
        return self.data_collator
    
def tokenize_function(examples, tokenizer, prepend_start_token, max_seq_len, input_only):
    # if prepend_start_token:
    #     max_seq_len -= 1

    # map all murine types to a single token
    examples["species"] = ["mouse" if species in ["mouse_BALB/c", 
                                                  "mouse_RAG2-GFP/129Sve",
                                                  "mouse_Swiss-Webster",
                                                  "HIS-Mouse",
                                                  "mouse_C57BL/6"] else species for species in examples["species"]]

    # Prepare input sequences
    input_seqs = [f"<{species}><{chain_type}><H-CDR-1>{cdr1}<H-CDR-2>{cdr2}<H-CDR-3>{cdr3}" for species, chain_type, cdr1, cdr2, cdr3 in zip(examples["species"], examples["chain_type"], examples["cdr1"], examples["cdr2"], examples["cdr3"])]
    # Prepare output sequences
    if input_only: 
        seqs_tokenized = tokenizer(
            text=input_seqs,
            return_attention_mask=False,
            padding='max_length',
            max_length=max_seq_len,
        )
    else:
        output_seqs = [f"<{species}><{chain_type}>{fwr1}<H-CDR-1>{fwr2}<H-CDR-2>{fwr3}<H-CDR-3>{fwr4}" for species, chain_type, fwr1, fwr2, fwr3, fwr4 in zip(examples["species"], examples["chain_type"], examples["fwr1"], examples["fwr2"], examples["fwr3"], examples["fwr4"])]

        seqs_tokenized = tokenizer(
            text=input_seqs,
            text_target=output_seqs,
            return_attention_mask=False,
            padding='max_length',
            max_length=max_seq_len,
        )
    
        seqs_tokenized["output_ids"] = seqs_tokenized.pop("labels")

    # output_seqs_tokenized = tokenizer(
    #     text=output_seqs,
    #     return_attention_mask=False
    # )

    # Pad
    for i in range(0, len(seqs_tokenized["input_ids"])):
        if prepend_start_token:
            # TODO handle whitespace gracefully
            seqs_tokenized["input_ids"][i][0] = tokenizer.bos_token_id
            if not input_only:
                seqs_tokenized["output_ids"][i][0] = tokenizer.bos_token_id

        else:
            raise NotImplementedError("Currently prepend_start_token must be True. If using multiple processing, whitespace token is added at the start despite the flag being false.")

    return seqs_tokenized