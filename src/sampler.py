import json
import os
import pickle

import torch
import tqdm
from torch import nn
from torch.utils.data import DataLoader
from safetensors.torch import load_file

import wandb

from src.utils.generation_utils import generate_sequences
from src.utils.validation_utils import reconstruct_pt_sequences

from .configs import ModelConfigs, TestingConfigs, TrainingConfigs
from .constants import START_TOKEN
from .dataset.dataset import SequenceDataset
from .models.DoggyTransformer import DoggyTransformer
from .models.DoggyT5 import DoggyT5
from .models.DoggyT5Simple import DoggyT5Simple
from transformers import PreTrainedTokenizer
from transformers import BatchEncoding
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from .utils.common_utils import reconstruct_pt_sequence, reconstruct_ft_sequence, strip_tags

from Bio import Align
from Bio.Align import substitution_matrices
from Bio.SeqUtils import ProtParam
from Bio.Seq import Seq

from accelerate import Accelerator
from accelerate import load_checkpoint_in_model

import numpy as np

MODELS_MAP = {"DoggyTransformer": DoggyTransformer, "t5": DoggyT5, "t5_simple": DoggyT5Simple}

class Sampler:
    def __init__(
        self,
        configs: TestingConfigs,
        train_configs: TrainingConfigs,
        full_filename: str,
        input_only: bool,
        sample_dataset: SequenceDataset,
        outputs_dir: str,
        prepend_start_token: bool,
        tokenizer: PreTrainedTokenizer, 
        target_length: int,
        device: torch.device = None,
        verbose: bool = False,
    ):
        """
        A Sample class that contains necessary components for sampling from existing model

        Args:
            configs (TrainingConfigs): Config file for training
            sample_dataset (SequenceDataset): Sampling Dataset
            outputs_dir (str): Path to the output directory
            device (torch.device, optional): Device used for the runs. Defaults to None.
            verbose (bool, optional): Regulate TQDM verbosity. Defaults to False.
        """
        # General setup
        self.configs = configs
        self.train_configs = train_configs

        self.input_only = input_only

        self.full_filename = full_filename

        # Dataset setup
        # self.padding_idx = train_dataset.tokenizer.enc_dict["-"]
        # if START_TOKEN in train_dataset.tokenizer.enc_dict:
        # if prepend_start_token:
            # self.start_idx = train_dataset.tokenizer.enc_dict[START_TOKEN]
            # self.start_idx = 1
        # else:
            # self.start_idx = 0

        self.sample_dataset = sample_dataset
        self.sequences_per_input = configs.samples_per_input

        # Operational setup
        self.outputs_dir = outputs_dir
        self.verbose = verbose
        self.mem_debug = self.train_configs.training_configs.mem_debug

        # Modelling setup
        self.model_type = train_configs.model_configs.model_type

        self.device = device

        self.tokenizer = tokenizer
        self.vocab_size = len(self.tokenizer)
        self.vocab_size_no_extra = self.tokenizer.vocab_size
        self.target_length = target_length

        self.model = self.setup_model(train_configs.model_configs, self.tokenizer)
        if self.mem_debug:
            print(f"Model loaded: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        self.load_checkpoint(configs.pretrained_model_state_dict_path)

        self.optimizer = self.setup_optimizer(
            train_configs.model_configs.hyperparameters.optimizer
        )

        self.scheduler = self.setup_scheduler(
            train_configs.model_configs.hyperparameters.scheduler
        )
        self.sample_dataloader = DataLoader(
            self.sample_dataset,
            self.train_configs.model_configs.hyperparameters.batch_size,
            collate_fn=self.sample_dataset.getCollator(),
            shuffle=False,
            num_workers=8,
            pin_memory=True,
            sampler= None,
        )
        if self.configs.distributed:
            self.accelerator = Accelerator(mixed_precision='bf16',
                                            gradient_accumulation_steps=self.train_configs.model_configs.hyperparameters.grad_accumulation_step,
                                            log_with="wandb"
                                            )
            
            self.device = self.accelerator.device
            self.model.to(self.device)

            self.model, self.optimizer, self.sample_dataloader, self.scheduler = self.accelerator.prepare(
                self.model, self.optimizer, self.sample_dataloader, self.scheduler
            )

            configs_dict = configs.dict()
            configs_dict.update(
                {"outputs_dir": outputs_dir, "device_count": torch.cuda.device_count()}
            )

        self.grad_accumulation_step = (
            train_configs.model_configs.hyperparameters.grad_accumulation_step
        )

        self.aligner = Align.PairwiseAligner()
        self.aligner.mode = 'global'
        self.aligner.open_gap_score = self.train_configs.validation_configs.gap_insertion_penalty
        self.aligner.extend_gap_score = self.train_configs.validation_configs.gap_extension_penalty

        self.identity_aligner = Align.PairwiseAligner()
        self.identity_aligner.mode = 'global'
        self.identity_aligner.open_gap_score = -1
        self.identity_aligner.extend_gap_score = -1

        self.aligner_protein = Align.PairwiseAligner()
        self.aligner_protein.mode = 'global'
        self.aligner_protein.open_gap_score = self.train_configs.validation_configs.gap_insertion_penalty
        self.aligner_protein.extend_gap_score = self.train_configs.validation_configs.gap_extension_penalty
        self.aligner_protein.substitution_matrix = substitution_matrices.load(
            self.train_configs.validation_configs.substitution_matrix
        )

        self.identity_aligner_protein = Align.PairwiseAligner()
        self.identity_aligner_protein.mode = 'global'
        self.identity_aligner_protein.open_gap_score = -1
        self.identity_aligner_protein.extend_gap_score = -1
            

    def setup_model(self, model_configs: ModelConfigs, tokenizer) -> nn.Module:
        """
        Setup model based on the model type, number of entities and relations
        mentioned in the config file

        Args:
            model_configs (dict): configurations

        Returns:
            nn.Module: The model to be trained
        """

        kwargs = {}
        if self.model_type in ["DoggyTransformer", "t5", "t5_simple"]:
            kwargs.update(
                {"bos_idx": self.tokenizer.bos_token_id,
                 "eos_idx": self.tokenizer.eos_token_id,
                 "padding_idx": self.tokenizer.pad_token_id,
                 "vocab_size": self.vocab_size,
                 "target_length": self.target_length}
            )

        if model_configs.model_type not in MODELS_MAP:
            raise NotImplementedError(
                f"Model {model_configs.model_type} not implemented"
            )

        return MODELS_MAP[model_configs.model_type](
            model_configs, tokenizer, self.device, **kwargs
        ).to(self.device)

    def setup_optimizer(self, optimizer: str) -> torch.optim.Optimizer:
        """
        Setup optimizer based on the optimizer name

        Args:
            optimizer (str): optimizer name

        Returns:
            torch.optim.Optimizer: Optimizer class
        """
        if optimizer == "adam":
            return torch.optim.Adam(
                list(self.model.parameters()),
                lr=self.train_configs.model_configs.hyperparameters.learning_rate,
            )
        elif optimizer == "Adafactor":
            return torch_optimizer.Adafactor(
                list(self.model.parameters()),
                lr=self.train_configs.model_configs.hyperparameters.learning_rate,
                beta1=self.train_configs.model_configs.hyperparameters.beta1
            )
        elif optimizer == "SGD":
            return torch.optim.SGD(
                list(self.model.parameters()),
                lr=self.train_configs.model_configs.hyperparameters.learning_rate
            )
        elif optimizer == "adamw":
            return torch.optim.AdamW(
                list(self.model.parameters()),
                lr=self.train_configs.model_configs.hyperparameters.learning_rate,
                weight_decay=self.train_configs.model_configs.hyperparameters.decayw
            )
        else:
            raise NotImplementedError(f"Optimizer {optimizer} is not implemented")
        
    def setup_scheduler(self, scheduler: str):
        """
        Setup scheduler based on the scheduler name

        Args:
            scheduler (str): scheduler name

        Returns:
            torch.optim.lr_scheduler: Scheduler class
        """
        if scheduler == "constant":
            return None
        elif scheduler == "cosine_with_warmup":
            total_steps = self.train_configs.training_configs.max_steps
            warmup_steps = int(0.1 * total_steps)
            return get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        elif scheduler == "linear_with_warmup":
            total_steps = self.train_configs.training_configs.max_steps
            warmup_steps = int(0.1 * total_steps)
            return get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        else:
            raise NotImplementedError(f"Scheduler {scheduler} is not implemented")

    def sample(self,) -> float:
        """
        Method that represents one epoch (multiple training steps).

        Args:
            dataset (tbd): Dataset object

        Returns:
            float: the averaged loss of the epoch
        """

        # Set model mode to train
        self.model.eval()
        data_loader = self.sample_dataloader
        dataset = self.sample_dataset
        data_length = dataset.__len__()
        
        if self.configs.fixed_residue_file is not None:
            print("Loading fixed residues")
            print(self.configs.fixed_residue_file)
            with open(self.configs.fixed_residue_file, "rb") as f:
                fixed_residues = pickle.load(f)
        else:
            fixed_residues = None
        

        if self.model_type in ["DoggyTransformer", "t5", "t5_simple"]:
            total_loss = {"combined_loss": 0, 
                            "perplexity": 0,
                            "avg_alignment_score_rna": 0,
                            "avg_alignment_loss_rna": 0,
                            "avg_alignment_identity_mismatch_rna": 0,
                            "avg_token_mismatch": 0,
                            "avg_alignment_score_protein": 0,
                            "avg_alignment_loss_protein": 0,
                            "avg_alignment_identity_mismatch_protein": 0,
                            "avg_alignment_log_probability":0,
                            # "avg_charge_at_pH7": 0,
                            # "avg_gravy": 0,
                            # "avg_instability_index": 0,
                            # "avg_molecular_weight": 0,
                            # "avg_charge_at_pH7_dev": 0,
                            # "avg_gravy_dev": 0,
                            # "avg_instability_index_dev": 0,
                            # "avg_molecular_weight_dev": 0,
                            "empty_sequences": 0,
                            "not_aligned": 0,
                            "num_examples": 0,
                            "num_valid": 0,
                            }
                        
        total_examples = 0
        valid_length = 0
        for iteration, batch in tqdm.tqdm(
            enumerate(data_loader),
            desc=f"Sample, batch ",
            unit="",
            total=len(data_loader),
            disable=self.verbose,
        ):
            with self.accelerator.accumulate(self.model):
                self.model.eval()
                # Load data to GPU
                # batch_sequences = batch
                batch_input_sequences = batch["input_ids"]
                batch_output_sequences = None
                batch_expected_output_sequences = None

                if not self.input_only:
                    batch_output_sequences = batch["output_ids"]
                    batch_provided_output_sequences = batch_output_sequences[:,:-1]
                    batch_expected_output_sequences = batch_output_sequences[:,1:]

                    # print(batch_input_sequences[0])
                    # print(batch_provided_output_sequences[0])
                    # print(batch_expected_output_sequences[0])
                    # raise Exception()
                    
                    outputs, combined_loss = self.model(batch_input_sequences, batch_provided_output_sequences, batch_expected_output_sequences)

                    # Stop training if loss becomes inf or nan
                    if torch.isinf(combined_loss):
                        raise Exception("Loss is infinity. Stopping training...")
                    elif torch.isnan(combined_loss):
                        raise Exception("Loss is NaN. Stopping training...")

                    # Average by gradient accumulation step if any
                    combined_loss = combined_loss / self.grad_accumulation_step
                    print(f"combined_loss: {combined_loss.item()}")
                    # Accumulate epoch loss
                    num_examples = batch_input_sequences.size(0)
                    if self.model_type in ["DoggyTransformer", "t5", "t5_simple"]:
                        n_batch_tokens = (batch_expected_output_sequences != self.tokenizer.pad_token_id).sum()
                        total_loss["combined_loss"] += combined_loss.item() * num_examples
                        total_loss["perplexity"] += combined_loss.item() * n_batch_tokens
                        total_loss["num_examples"] += num_examples

                    # Calculate biological metrics
                    valid_seqs, metrics = self.calculate_biological_metrics(batch_input_sequences, 
                                                                batch_output_sequences, 
                                                                "sample",
                                                                batch_expected_output_sequences)
                    
                    for key in metrics.keys():
                        total_loss[key] += metrics[key]
                    # valid_seqs, metrics = self.accelerator.gather_for_metrics(valid_seqs, 
                    #                                             metrics)
                    total_loss["num_valid"] += valid_seqs
                    
                # Generate and save sequences
                generated_sequences_dict = {}

                for i in range(self.configs.samples_per_input):
                    generated_seqs = self.construct_seqs(batch_input_sequences)
                    for j in range(len(batch_input_sequences)):
                        if self.input_only:
                            name = self.tokenizer.decode(batch_input_sequences[j],
                                                                skip_special_tokens=True)
                        else:
                            input_seq_str = self.tokenizer.decode(batch_input_sequences[j],
                                                                skip_special_tokens=False)
                            output_seq_str = self.tokenizer.decode(batch_output_sequences[j], 
                                                        skip_special_tokens=False)
                            species = self.tokenizer.decode(batch_input_sequences[j,1],
                                                    skip_special_tokens=True)
                            name = reconstruct_ft_sequence(output_seq_str, input_seq_str)
                            name = species + name
                        
                        # input_seq_str = strip_tags(input_seq_str)
                        if input_seq_str not in generated_sequences_dict:
                            generated_sequences_dict[name] = []
                        generated_sequences_dict[name].append(generated_seqs[j])

                # print(f"Saving generated sequences to {self.full_filename}...")
                # print(generated_sequences_dict)
                with open(self.full_filename.replace('.json', '_outputs.json'), "a") as full_output_file:
                    for key in generated_sequences_dict:
                        full_output_file.write(f'"{key}": {generated_sequences_dict[key]},')
                        
                    # json.dump(generated_sequences_dict, full_output_file)
                    
                    
            if not self.input_only:
                total_loss["avg_alignment_score_rna"] /= total_loss["num_valid"]
                total_loss["avg_alignment_loss_rna"] /= total_loss["num_valid"]
                total_loss["avg_alignment_identity_mismatch_rna"] /= total_loss["num_valid"]
                total_loss["avg_token_mismatch"] /= total_loss["num_valid"]
                total_loss["avg_alignment_score_protein"] /= total_loss["num_valid"]
                total_loss["avg_alignment_loss_protein"] /= total_loss["num_valid"]
                total_loss["avg_alignment_identity_mismatch_protein"] /= total_loss["num_valid"]
                total_loss["avg_alignment_log_probability"] /= total_loss["num_valid"]
                # total_loss["avg_charge_at_pH7"] /= total_loss["num_valid"]
                # total_loss["avg_gravy"] /= total_loss["num_valid"]
                # total_loss["avg_instability_index"] /= total_loss["num_valid"]
                # total_loss["avg_molecular_weight"] /= total_loss["num_valid"]

                # total_loss["avg_charge_at_pH7_dev"] /= total_loss["num_valid"]
                # total_loss["avg_gravy_dev"] /= total_loss["num_valid"]
                # total_loss["avg_instability_index_dev"] /= total_loss["num_valid"]
                # total_loss["avg_molecular_weight_dev"] /= total_loss["num_valid"]
                total_loss["combined_loss"] = total_loss["combined_loss"] / total_loss["num_examples"]
                total_loss["perplexity"] = np.exp(total_loss["combined_loss"])

                with torch.no_grad():
                    val_loss = total_loss

                # Log to WandB
                wandb_logs = {
                    "epoch": 0,
                }
                wandb_logs.update(
                    {
                        f"val_{metric_name}": value
                        for metric_name, value in val_loss.items()
                    }
                )
                print("test")

                # Print the log for verbosity
                for metric_name, value in wandb_logs.items():
                    print(f"- {metric_name}: {value:.4f}")

    def load_checkpoint(self, model_state_dict_path: str) -> None:
        """
        Load a training checkpoint

        Args:
            model_state_dict_path (str): Path to the pretrained model file
        """
        # unwrapped_model = self.accelerator.unwrap_model(self.model)
        # unwrapped_model.load_state_dict(torch.load(model_state_dict_path))

        # load_checkpoint_in_model(self.model, model_state_dict_path)
        # self.accelerator.load_state(model_state_dict_path)

        # In your load_checkpoint method

        checkpoint_folder = model_state_dict_path
        index_file = os.path.join(checkpoint_folder, "model.safetensors.index.json")

        if os.path.isdir(model_state_dict_path):
            # Load from sharded checkpoint
            index_file = os.path.join(model_state_dict_path, "model.safetensors.index.json")
            with open(index_file, 'r') as f:
                index = json.load(f)
            
            state_dict = {}
            for shard_file in set(index['weight_map'].values()):
                shard_path = os.path.join(model_state_dict_path, shard_file)
                state_dict.update(load_file(shard_path))
            
            self.model.load_state_dict(state_dict, strict=False)
        else:
            # Single file checkpoint
            state_dict = load_file(model_state_dict_path)
            # print("Loading PyTorch checkpoint file...")
            # checkpoint_data = torch.load(model_state_dict_path, map_location='cpu', weights_only=False)
            
            # # Unwrap if necessary
            # if isinstance(checkpoint_data, dict):
            #     if 'model' in checkpoint_data:
            #         state_dict = checkpoint_data['model']
            #     elif 'state_dict' in checkpoint_data:
            #         state_dict = checkpoint_data['state_dict']
            #     else:
            #         state_dict = checkpoint_data
            # else:
            #     state_dict = checkpoint_data
            self.model.load_state_dict(state_dict, strict=False)

        
        # self.model.load_state_dict(
        #     torch.load(model_state_dict_path, self.device)["model_state_dict"]
        # )
        # self.optimizer.load_state_dict(
        #     torch.load(model_state_dict_path, self.device)["optimizer_state_dict"]
        # )

    def construct_seqs(self, batch_input_sequences):
        with torch.no_grad():
            self.model.eval()
            # print(batch_input_sequences[0])
            y_init = batch_input_sequences[:,0].unsqueeze(
                            dim=1
                        )
            # if epoch >= 400:
            #     debug = True
            # else:
            #     debug = False
            predicted_outputs, prediction_probabilities = generate_sequences(
                                                    self.model,
                                                    1, 
                                                    batch_input_sequences, 
                                                    y_init = y_init,
                                                    tokenizer=self.tokenizer,
                                                    temperature=1, 
                                                    batch_size=len(batch_input_sequences),
                                                    input_length = self.train_configs.model_configs.hyperparameters.max_seq_len,
                                                    bos_idx=self.tokenizer.bos_token_id,
                                                    eos_idx=self.tokenizer.eos_token_id,
                                                    padding_idx=self.tokenizer.pad_token_id,
                                                    device=self.device,
                                                    sample_method = self.configs.sample_method,
                                                    topk=self.configs.top_k,
                                                    beam_width=self.configs.beam_width)
            predicted_outputs = predicted_outputs.cpu()
            prediction_probabilities = prediction_probabilities.cpu()
            input_sequences = batch_input_sequences.cpu()
            
            samples = []
            input_sequences_text = self.tokenizer.batch_decode(input_sequences,
                                                skip_special_tokens=False) 
            predicted_sequences_text = self.tokenizer.batch_decode(predicted_outputs,
                                                skip_special_tokens=False) 

            for i in range(len(batch_input_sequences)):
                samples.append(reconstruct_ft_sequence(predicted_sequences_text[i],input_sequences_text[i]))

        return samples


    def calculate_biological_metrics(self, 
                                    batch_input_sequences, 
                                    batch_output_sequences, 
                                    data_split,
                                    batch_expected_output_sequences):
        # print("\nCalculating biological metrics...\n")
        # print(data_split)
        valid_length = 0
        metrics = {"empty_sequences": 0,
                    "not_aligned": 0,
                    'avg_alignment_score_rna': 0,
                    'avg_alignment_loss_rna': 0,
                    'avg_alignment_identity_mismatch_rna': 0,
                    'avg_alignment_score_protein': 0,
                    'avg_alignment_loss_protein': 0,
                    'avg_alignment_identity_mismatch_protein': 0,
                    # 'avg_charge_at_pH7': 0,
                    # 'avg_gravy': 0,
                    # 'avg_instability_index': 0,
                    # 'avg_molecular_weight': 0,
                    # 'avg_charge_at_pH7_dev': 0,
                    # 'avg_gravy_dev': 0,
                    # 'avg_instability_index_dev': 0,
                    # 'avg_molecular_weight_dev': 0,
                    'avg_alignment_log_probability':0,
                    'avg_token_mismatch': 0,
                    }
        with torch.no_grad():
            self.model.eval()
            # print(batch_input_sequences[0])
            y_init = batch_input_sequences[:,0].unsqueeze(
                            dim=1
                        )
            # if epoch >= 400:
            #     debug = True
            # else:
            #     debug = False
            predicted_outputs, prediction_probabilities = generate_sequences(
                                                    self.model,
                                                    1, 
                                                    batch_input_sequences, 
                                                    y_init = y_init,
                                                    tokenizer=self.tokenizer,
                                                    temperature=1, 
                                                    batch_size=len(batch_input_sequences),
                                                    input_length = self.train_configs.model_configs.hyperparameters.max_seq_len,
                                                    bos_idx=self.tokenizer.bos_token_id,
                                                    eos_idx=self.tokenizer.eos_token_id,
                                                    padding_idx=self.tokenizer.pad_token_id,
                                                    device=self.device,
                                                    sample_method = self.train_configs.validation_configs.sample_method,
                                                    topk=self.train_configs.validation_configs.top_k,
                                                    beam_width=self.train_configs.validation_configs.beam_width)
            # print(samples)
            if data_split == "train":
                self.model.train()
            else:
                self.model.eval() 

            # print(batch_output_sequences[0])
            # print(batch_input_sequences[0])

            predicted_outputs = predicted_outputs.cpu()
            prediction_probabilities = prediction_probabilities.cpu()
            output_sequences = batch_output_sequences.cpu()
            input_sequences = batch_input_sequences.cpu()

            if self.train_configs.training_configs.training_type == "pt":
                reconstructed_sequences = reconstruct_pt_sequences( output_sequences, 
                                                                    input_sequences, 
                                                                    self.tokenizer, 
                                                                    self.train_configs.model_configs.hyperparameters.batch_size, 
                                                                    self.train_configs.model_configs.hyperparameters.max_seq_len, 
                                                                    self.vocab_size_no_extra, 
                                                                    self.device)  
                predicted_sequences = reconstruct_pt_sequences( predicted_outputs, 
                                                                    input_sequences, 
                                                                    self.tokenizer, 
                                                                    self.train_configs.model_configs.hyperparameters.batch_size, 
                                                                    self.train_configs.model_configs.hyperparameters.max_seq_len, 
                                                                    self.vocab_size_no_extra, 
                                                                    self.device)  
                reconstructed_sequences = reconstructed_sequences.cpu()
                predicted_sequences = predicted_sequences.cpu()
                prediction_probabilities = prediction_probabilities
                # cut away the species and chain tokens
                samples = self.tokenizer.batch_decode(predicted_sequences, 
                                                        skip_special_tokens=True)
                targets = self.tokenizer.batch_decode(reconstructed_sequences,
                                                    skip_special_tokens=True)
                for i in range(len(samples)):
                    samples[i] = strip_tags(samples[i]) 
                    targets[i] = strip_tags(targets[i])
            else:
                targets = []
                samples = []
                output_sequences_text = self.tokenizer.batch_decode(output_sequences, 
                                                        skip_special_tokens=False)
                input_sequences_text = self.tokenizer.batch_decode(input_sequences,
                                                    skip_special_tokens=False) 
                predicted_sequences_text = self.tokenizer.batch_decode(predicted_outputs,
                                                    skip_special_tokens=False) 

                for i in range(len(batch_input_sequences)):
                    targets.append(reconstruct_ft_sequence(output_sequences_text[i],input_sequences_text[i]))
                    samples.append(reconstruct_ft_sequence(predicted_sequences_text[i],input_sequences_text[i]))

            # Optionally, log or print the reconstructed sequence
            if self.train_configs.training_configs.verbose:
                raise NotImplementedError("Verbose output not implemented for this model type")
                with open(os.path.join(self.outputs_dir, self.configs.training_configs.verbose_output_file), "a") as output_file:
                    output_file.write(f"Reconstructed Sequence: {reconstructed_sequence_str}\r\n")


            

            # Compute local alignment scores
            # n = 0
            for sample, target in zip(samples, targets):   
                # n += 1
                # print(f"Sample: {sample}")
                sample = strip_tags(sample)
                # if n == 1:
                #     print(f"Target: {target}")
                #     print(f"Sample: {sample}")
                # print(f"Sample: {sample}")
                # print(f"Target: {target}")   
                if len(sample) == 0:
                    metrics["empty_sequences"] +=1
                    continue
                alignment_rna = self.aligner.align(target, 
                                            sample)

                identity_alignment_rna = self.identity_aligner.align(target, sample)

                try:
                    if len(alignment_rna) == 0 or len(identity_alignment_rna) == 0:
                        alignment_score_rna = 0
                        identity_alignment_score_rna = 0
                        metrics["not_aligned"] += 1
                    else:
                        alignment_score_rna = alignment_rna[0].score
                        identity_alignment_score_rna = identity_alignment_rna[0].score
                except OverflowError:
                    alignment_score_rna = 0
                    identity_alignment_score_rna = 0
                    metrics["not_aligned"] += 1

                alignment_target_rna = self.aligner.align(target, 
                                            target)
                identity_alignment_target_rna = self.identity_aligner.align(target, 
                                            target)
            

                target_protein = Seq(target).transcribe().translate()
                sample_protein = Seq(sample).transcribe().translate(to_stop=True)
                # print(f"Sample Protein: {sample_protein}")
                # print(f"Target Protein: {target_protein}")
                if len(sample_protein) == 0:
                    metrics["empty_sequences"] +=1
                    continue
                if "*" in sample_protein:
                    metrics["not_aligned"] += 1
                    continue
                valid_length += 1

                # if n == 1:
                #     print(f"Target protein: {target_protein}")
                #     print(f"Sample protein: {sample_protein}")
                alignment_protein = self.aligner_protein.align(target_protein, 
                                            sample_protein)

                identity_alignment_protein = self.identity_aligner_protein.align(target_protein, sample_protein)

                try:
                    if len(alignment_protein) == 0 or len(identity_alignment_protein) == 0:
                        alignment_score_protein = 0
                        identity_alignment_score_protein = 0
                        metrics["not_aligned"] += 1
                    else:
                        alignment_score_protein = alignment_protein[0].score
                        identity_alignment_score_protein = identity_alignment_protein[0].score
                except OverflowError:
                    alignment_score_protein = 0
                    identity_alignment_score_protein = 0
                    metrics["not_aligned"] += 1

                alignment_target_protein = self.aligner_protein.align(target_protein, 
                                            target_protein)
                identity_alignment_target_protein = self.identity_aligner_protein.align(target_protein, target_protein)
                
                alignment_target_rna = alignment_target_rna[0].score
                alignment_target_protein = alignment_target_protein[0].score
                identity_alignment_target_protein = identity_alignment_target_protein[0].score
                identity_alignment_target_rna = identity_alignment_target_rna[0].score
                

                # protein_params = ProtParam.ProteinAnalysis(sample_protein)
                # charge_at_pH7 = protein_params.charge_at_pH(7)
                # gravy = protein_params.gravy()
                # instability_index = protein_params.instability_index()
                # molecular_weight = protein_params.molecular_weight()

                # org_protein_params = ProtParam.ProteinAnalysis(target_protein)
                # org_charge_at_pH7 = org_protein_params.charge_at_pH(7)
                # org_gravy = org_protein_params.gravy()
                # org_instability_index = org_protein_params.instability_index()
                # org_molecular_weight = org_protein_params.molecular_weight()

                metrics["avg_alignment_score_rna"] += alignment_score_rna
                metrics["avg_alignment_loss_rna"] += (alignment_target_rna - alignment_score_rna)
                metrics["avg_alignment_identity_mismatch_rna"] += (identity_alignment_target_rna - identity_alignment_score_rna)
                metrics["avg_alignment_score_protein"] += alignment_score_protein
                metrics["avg_alignment_loss_protein"] += (alignment_target_protein - alignment_score_protein)
                metrics["avg_alignment_identity_mismatch_protein"] += (identity_alignment_target_protein - identity_alignment_score_protein)
                
                # metrics["avg_charge_at_pH7"] += charge_at_pH7
                # metrics["avg_gravy"] += gravy
                # metrics["avg_instability_index"] += instability_index
                # metrics["avg_molecular_weight"] += molecular_weight

                # metrics["avg_charge_at_pH7_dev"] += (charge_at_pH7 - org_charge_at_pH7)
                # metrics["avg_gravy_dev"] += (gravy - org_gravy)
                # metrics["avg_instability_index_dev"] += (instability_index - org_instability_index)
                # metrics["avg_molecular_weight_dev"] += (molecular_weight - org_molecular_weight)

                # if(self.configs.training_configs.verbose):
                #     with open(os.path.join(self.outputs_dir, self.configs.training_configs.samples_output_file), "a") as output_file:
                #         output_file.write(target + "\r\n")
                #         output_file.write(targets[i] + "\r\n")
                #         output_file.write(sample + "\r\n")
                #         output_file.write(samples[i] + "\r\n\r\n")
                
                # if(self.configs.training_configs.verbose and (alignment_target_rna - alignment_score_rna > 150)):
                #     with open(os.path.join(self.outputs_dir, self.configs.training_configs.verbose_output_file), "a") as output_file:
                #         output_file.write(target + "\r\n")
                #         output_file.write(targets[i] + "\r\n")
                #         output_file.write(sample + "\r\n")
                #         output_file.write(samples[i] + "\r\n\r\n")
            metrics["avg_alignment_log_probability"] += prediction_probabilities.sum().item()
            metrics["avg_token_mismatch"] += np.sum(np.asarray(batch_expected_output_sequences.cpu()) != np.asarray(predicted_outputs[:, :-1].cpu()))
        return valid_length, metrics