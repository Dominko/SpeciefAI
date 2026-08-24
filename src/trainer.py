from collections import Counter
import json
import os

import torch
import tqdm
from torch import nn
from torch.nn import LogSoftmax
from torch.utils.data import DataLoader
from safetensors.torch import load_file

import wandb

from src.utils.common_utils import log_data_mem_usage, log_tensor_mem_usage, reconstruct_ft_sequence, reconstruct_pt_sequence, strip_tags
from src.utils.generation_utils import generate_sequences
from src.utils.metric_utils import normalise_metrics, reset_metrics
from src.utils.model_utils import count_parameters

from .configs import ModelConfigs, TrainingConfigs
from .constants import START_TOKEN
from .dataset.dataset import SequenceDataset
from .models.DoggyTransformer import DoggyTransformer
from .models.DoggyT5 import DoggyT5
from .models.DoggyT5Simple import DoggyT5Simple
from transformers import PreTrainedTokenizer
from transformers import BatchEncoding
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from accelerate import Accelerator
from accelerate import load_checkpoint_in_model
from torch.distributed.fsdp import CPUOffload
from accelerate.utils import FullyShardedDataParallelPlugin
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# from .utils.common_utils import reconstruct_pt_sequence, reconstruct_ft_sequence
from .utils.validation_utils import reconstruct_pt_sequences

from Bio import Align
from Bio.Align import substitution_matrices
from Bio.SeqUtils import ProtParam
from Bio.Seq import Seq

import numpy as np

import gc

MODELS_MAP = {"DoggyTransformer": DoggyTransformer, "t5": DoggyT5, "t5_simple": DoggyT5Simple}

class Trainer:
    def __init__(
        self,
        configs: TrainingConfigs,
        train_dataset: SequenceDataset,
        val_dataset: SequenceDataset,
        outputs_dir: str,
        prepend_start_token: bool,
        tokenizer: PreTrainedTokenizer, 
        target_length: int,
        device: torch.device = None,
        verbose: bool = False,
        log_to_wandb: bool = True,
    ):
        """
        A Trainer class that contains necessary components for training and operational

        Args:
            configs (TrainingConfigs): Config file for training
            train_dataset (SequenceDataset): Training Dataset
            val_dataset (SequenceDataset): Validation Dataset
            test_dataset (SequenceDataset): Testing Dataset
            outputs_dir (str): Path to the output directory
            device (torch.device, optional): Device used for the runs. Defaults to None.
            verbose (bool, optional): Regulate TQDM verbosity. Defaults to False.
        """
        # General setup
        self.configs = configs

        # Dataset setup
        # self.padding_idx = train_dataset.tokenizer.enc_dict["-"]
        # if START_TOKEN in train_dataset.tokenizer.enc_dict:
        # if prepend_start_token:
        #     # self.start_idx = train_dataset.tokenizer.enc_dict[START_TOKEN]
        #     self.start_idx = 1
        # else:
        #     self.start_idx = 0

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # Operational setup
        self.outputs_dir = outputs_dir
        self.checkpoint_path = os.path.join(outputs_dir, "checkpoint")
        self.eval_steps = self.configs.training_configs.eval_steps
        self.checkpoint_steps = self.configs.training_configs.checkpoint_steps
        self.biological_eval_steps = self.configs.training_configs.biological_eval_steps

        self.verbose = verbose
        self.mem_debug = self.configs.training_configs.mem_debug

        # Modelling setup
        self.model_type = configs.model_configs.model_type

        self.device = device

        self.tokenizer = tokenizer
        self.vocab_size = len(self.tokenizer)
        self.vocab_size_no_extra = self.tokenizer.vocab_size
        self.target_length = target_length

        self.model = self.setup_model(configs.model_configs, self.tokenizer)
        if self.mem_debug:
            print(f"Model loaded: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        if configs.model_configs.model_state_dict_path:
            self.load_checkpoint(configs.model_configs.model_state_dict_path)

        self.optimizer = self.setup_optimizer(
            configs.model_configs.hyperparameters.optimizer
        )

        self.scheduler = self.setup_scheduler(
            configs.model_configs.hyperparameters.scheduler
        )

        train_sampler = None
        if (self.configs.dataset_configs.dataset_temperature is not None and self.configs.dataset_configs.dataset_rebalance_strength is not None):
            raise ValueError("Only one of dataset_temperature or dataset_rebalance_strength should be set.")
        if self.configs.dataset_configs.dataset_temperature is not None:
            train_sampler = self.train_dataset.getTemperatureSampler(self.configs.dataset_configs.dataset_temperature)
            self.train_dataloader = DataLoader(
                self.train_dataset,
                batch_size = self.configs.model_configs.hyperparameters.batch_size,
                collate_fn=self.train_dataset.getCollator(),
                shuffle=False,
                num_workers=8,
                pin_memory=True,
                sampler=train_sampler,
            )
            # val_sampler = self.val_dataset.getSampler(self.configs.dataset_configs.dataset_temperature)
        if self.configs.dataset_configs.dataset_rebalance_strength is not None and self.configs.dataset_configs.dataset_indices_path is None:
            train_sampler = self.train_dataset.getClassWeightedSampler(self.configs.dataset_configs.dataset_rebalance_strength, 
                                                                       self.configs.model_configs.hyperparameters.batch_size)
            # val_sampler = self.val_dataset.getRebalanceSampler(self.configs.dataset_configs.dataset_rebalance_strength)
            self.train_dataloader = DataLoader(
                self.train_dataset,
                collate_fn=self.train_dataset.getCollator(),
                shuffle=False,
                num_workers=8,
                pin_memory=True,
                batch_sampler=train_sampler,
            )
        if self.configs.dataset_configs.dataset_rebalance_strength is not None and self.configs.dataset_configs.dataset_indices_path is not None:
            train_sampler = self.train_dataset.getPrecomputedClassWeightedSampler(self.configs.dataset_configs.dataset_indices_path,
                                                                        self.configs.dataset_configs.dataset_rebalance_strength, 
                                                                       self.configs.model_configs.hyperparameters.batch_size)
            # val_sampler = self.val_dataset.getRebalanceSampler(self.configs.dataset_configs.dataset_rebalance_strength)
            self.train_dataloader = DataLoader(
                self.train_dataset,
                collate_fn=self.train_dataset.getCollator(),
                shuffle=False,
                num_workers=8,
                pin_memory=True,
                batch_sampler=train_sampler,
            )
        else:
            self.train_dataloader = DataLoader(
                self.train_dataset,
                batch_size = self.configs.model_configs.hyperparameters.batch_size,
                collate_fn=self.train_dataset.getCollator(),
                shuffle=True,
                num_workers=8,
                pin_memory=True,
            )

        self.val_dataloader = DataLoader(
            self.val_dataset,
            self.configs.model_configs.hyperparameters.batch_size,
            collate_fn=self.val_dataset.getCollator(),
            shuffle=True,
            num_workers=8,
            pin_memory=True,
        )

        fsdp_plugin = FullyShardedDataParallelPlugin(
            sharding_strategy="FULL_SHARD",  # or 1 for the enum value
            cpu_offload=CPUOffload(offload_params=True),  # Enable CPU offloading
            auto_wrap_policy=transformer_auto_wrap_policy,
            backward_prefetch="BACKWARD_PRE",
            sync_module_states=True,
            forward_prefetch=False,
            use_orig_params=True,  # Better for optimizer compatibility
        )

        if self.configs.training_configs.distributed:
            self.accelerator = Accelerator(mixed_precision='bf16',
                                            gradient_accumulation_steps=self.configs.model_configs.hyperparameters.grad_accumulation_step,
                                            log_with="wandb",
                                            fsdp_plugin=fsdp_plugin
                                            )
            
            self.device = self.accelerator.device
            self.model.to(self.device)

            self.model, self.optimizer, self.train_dataloader, self.val_dataloader, self.scheduler = self.accelerator.prepare(
                self.model, self.optimizer, self.train_dataloader, self.val_dataloader, self.scheduler
            )

            configs_dict = configs.dict()
            configs_dict.update(
                {"outputs_dir": outputs_dir, "device_count": torch.cuda.device_count()}
            )

            if configs.training_configs.wandb_id == None:
                self.accelerator.init_trackers(
                    configs.training_configs.wandb_project,
                    init_kwargs={"wandb":
                        {
                            'name':configs.training_configs.wandb_name,
                            'entity':"dominik-grabarczyk",
                            'mode':"online" if log_to_wandb else "disabled",
                        }
                    },
                    config=configs_dict
                )
            else:
                self.accelerator.init_trackers(
                    configs.training_configs.wandb_project,
                    init_kwargs={"wandb":
                        {
                            'name':configs.training_configs.wandb_name,
                            'entity':"dominik-grabarczyk",
                            'mode':"online" if log_to_wandb else "disabled",
                            'id':configs.training_configs.wandb_id, 
                            'resume':"must",
                        }
                    },
                    config=configs_dict
                )

        else: 
            if configs.training_configs.wandb_id == None:
                wandb.init(
                    project=configs.training_configs.wandb_project,
                    name=configs.training_configs.wandb_name,
                    entity="dominik-grabarczyk",
                    mode="online" if log_to_wandb.log_to_wandb else "disabled",
                )
            else:
                wandb.init(
                    project=configs.training_configs.wandb_project,
                    name=configs.training_configs.wandb_name,
                    entity="dominik-grabarczyk",
                    mode="online" if log_to_wandb.log_to_wandb else "disabled",
                    id=configs.mtraining_configs.wandb_id, 
                    resume="must"
                )
            
            wandb.config.update(configs.dict())
            wandb.config.update(
                {"outputs_dir": outputs_dir, "device_count": torch.cuda.device_count()}
            )
        
        self.grad_accumulation_step = (
            configs.model_configs.hyperparameters.grad_accumulation_step
        )

        self.steps = 0

        
        if configs.training_configs.start_step:
            self.steps = configs.training_configs.start_step

        self.aligner = Align.PairwiseAligner()
        self.aligner.mode = 'global'
        self.aligner.open_gap_score = self.configs.validation_configs.gap_insertion_penalty
        self.aligner.extend_gap_score = self.configs.validation_configs.gap_extension_penalty

        self.identity_aligner = Align.PairwiseAligner()
        self.identity_aligner.mode = 'global'
        self.identity_aligner.open_gap_score = -1
        self.identity_aligner.extend_gap_score = -1

        self.aligner_protein = Align.PairwiseAligner()
        self.aligner_protein.mode = 'global'
        self.aligner_protein.open_gap_score = self.configs.validation_configs.gap_insertion_penalty
        self.aligner_protein.extend_gap_score = self.configs.validation_configs.gap_extension_penalty
        self.aligner_protein.substitution_matrix = substitution_matrices.load(
            self.configs.validation_configs.substitution_matrix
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
                lr=self.configs.model_configs.hyperparameters.learning_rate,
            )
        elif optimizer == "Adafactor":
            return torch_optimizer.Adafactor(
                list(self.model.parameters()),
                lr=self.configs.model_configs.hyperparameters.learning_rate,
                beta1=self.configs.model_configs.hyperparameters.beta1
            )
        elif optimizer == "SGD":
            return torch.optim.SGD(
                list(self.model.parameters()),
                lr=self.configs.model_configs.hyperparameters.learning_rate
            )
        elif optimizer == "adamw":
            return torch.optim.AdamW(
                list(self.model.parameters()),
                lr=self.configs.model_configs.hyperparameters.learning_rate,
                weight_decay=self.configs.model_configs.hyperparameters.decayw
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
            total_steps = self.configs.training_configs.max_steps
            warmup_steps = int(0.1 * total_steps)
            return get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        elif scheduler == "linear_with_warmup":
            total_steps = self.configs.training_configs.max_steps
            warmup_steps = int(0.1 * total_steps)
            return get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
        else:
            raise NotImplementedError(f"Scheduler {scheduler} is not implemented")

    def epoch(self, epoch, data_split) -> float:
        """
        Method that represents one epoch (multiple training steps).

        Args:
            dataset (tbd): Dataset object

        Returns:
            float: the averaged loss of the epoch
        """

        # Set model mode to train
        if data_split == "train":
            self.model.train()
            dataset = self.train_dataset
            data_loader = self.train_dataloader
            data_length = dataset.__len__()
            if self.eval_steps > data_length:
                self.eval_steps = data_length
        elif data_split == "val":
            self.model.eval()
            dataset = self.val_dataset
            data_loader = self.val_dataloader
            data_length = dataset.__len__()
        
        if self.model_type in ["DoggyTransformer", "t5", "t5_simple"]:
            if data_split == "train":
                total_loss = reset_metrics()
            elif data_split == "val":
                total_loss = reset_metrics()

        steps_since_last_eval = 0
        valid_length = 0
        # TEST
        # Print the tokenizer vocabulary as a dictionary
        # tokenizer_vocab_dict = {idx: token for idx, token in enumerate(self.tokenizer.get_vocab())}
        # print(tokenizer_vocab_dict)
        loss_fn = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)

        if(self.configs.training_configs.verbose):
            with open(os.path.join(self.outputs_dir, self.configs.training_configs.samples_output_file), "a") as output_file:
                output_file.write(f"Epoch {epoch}, {data_split} \r\n")
            with open(os.path.join(self.outputs_dir, self.configs.training_configs.verbose_output_file), "a") as output_file:
                output_file.write(f"Epoch {epoch}, {data_split} \r\n")

        print(f"Rank {self.accelerator.process_index}/{self.accelerator.num_processes}: "
                f"Device: {self.accelerator.device}, ")

        batch_class_distributions = []

        for iteration, batch in tqdm.tqdm(
            enumerate(data_loader),
            desc=f"EPOCH {epoch}, {data_split}, batch ",
            unit="",
            total=len(data_loader),
            disable=self.verbose,
        ):
            with self.accelerator.accumulate(self.model):
                # raise NotImplementedError("Debugging output, stopping training...")
                # print(total_examples_since_checkpoint)

                if iteration < 10:  # Check first 10 batches
                    labels = batch['input_ids'][:,1]  # or however you access labels
                    class_dist = Counter(labels.cpu().numpy())
                    batch_class_distributions.append(class_dist)
                    print(f"Batch {iteration} distribution: {dict(class_dist)}")

                if data_split == "train":
                    self.model.train()
                    self.optimizer.zero_grad()
                else:
                    self.model.eval()
                # Load data to GPU
                # batch_sequences = batch


                batch_input_sequences = batch["input_ids"]
                batch_output_sequences = batch["output_ids"]
                #     cpu_batch = self.accelerator.gather(batch)
                #     print(cpu_batch)
                #     for line in cpu_batch:
                #         print(line)
                #         sequence = str(line['species']) + ',' + str(line['run']) + ',' + str(line['chain_type']) + ',' + str(line['sequence']) + ',' + str(line['cdr1']) + ',' + str(line['cdr2']) + ',' + str(line['cdr3']) + ',' + str(line['fwr1']) + ',' + str(line['fwr2']) + ',' + str(line['fwr3']) + ',' + str(line['fwr4']) + '\n'
                #         with open(self.configs.dataset_configs.save_randomized_sequences_path, "a") as seq_file:
                #             seq_file.write(sequence)

                batch_provided_output_sequences = batch_output_sequences[:,:-1]
                batch_expected_output_sequences = batch_output_sequences[:,1:]

                # if self.mem_debug:
                #     print(f"Iteration {iteration}, {data_split}")
                #     log_mem_usage()

                # print(batch_input_sequences.shape)
                # print(batch_output_sequences.shape)

                outputs, combined_loss = self.model(batch_input_sequences, batch_provided_output_sequences, batch_expected_output_sequences)
                # outputs = outputs.permute(0, 2, 1)

                # print(outputs.shape)

                # if self.mem_debug:
                #     print(f"Iteration {iteration}, {data_split}")
                #     log_mem_usage()
                # raise NotImplementedError("Debugging output, stopping training...")
                # combined_loss = loss_fn(outputs, batch_expected_output_sequences)

                # print(combined_loss)

                # Stop training if loss becomes inf or nan
                if torch.isinf(combined_loss):
                    raise Exception("Loss is infinity. Stopping training...")
                elif torch.isnan(combined_loss):
                    raise Exception("Loss is NaN. Stopping training...")

                # Average by gradient accumulation step if any
                combined_loss = combined_loss / self.grad_accumulation_step

                if data_split == "train":
                    # Compute combined_loss
                    self.accelerator.backward(combined_loss)
                    # combined_loss.backward()

                    # Run backprop if iteration falls on the gradient accumulation step
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()


                # if self.mem_debug:
                #     print(f"Iteration {iteration}, {data_split}")
                #     log_mem_usage()

                # Accumulate epoch loss
                num_examples = batch_input_sequences.size(0)
                if self.model_type in ["DoggyTransformer", "t5", "t5_simple"]:
                    
                    # Needed to calculate perplexity
                    n_batch_tokens = (batch_expected_output_sequences != self.tokenizer.pad_token_id).sum()

                    # combined_loss_all, num_examples_all, n_batch_tokens_all = self.accelerator.gather_for_metrics(combined_loss, num_examples, n_batch_tokens, n_batch_tokens)
                    total_loss["combined_loss"] += combined_loss.item() * num_examples
                    total_loss["perplexity"] += combined_loss.item() * n_batch_tokens
                    total_loss["num_examples"] += num_examples

                # total_examples_since_checkpoint += num_examples
                

                if (data_split == "val" or data_split == "train") and steps_since_last_eval < self.biological_eval_steps:
                    valid_seqs, metrics = self.calculate_biological_metrics(batch_input_sequences, 
                                                                batch_output_sequences, 
                                                                data_split,
                                                                batch_expected_output_sequences)
                    
                    for key in metrics.keys():
                        total_loss[key] += metrics[key]
                    # valid_seqs, metrics = self.accelerator.gather_for_metrics(valid_seqs, 
                    #                                             metrics)
                    total_loss["num_valid"] += valid_seqs

                if steps_since_last_eval == self.eval_steps and data_split == "train":
                    total_loss = normalise_metrics(total_loss)
                
                    with torch.no_grad():
                        val_loss = self.epoch(epoch, "val")
                    self.log_to_wandb(epoch, 
                                                    train_metrics=total_loss, 
                                                    val_metrics=val_loss)
                    
                    total_loss = reset_metrics()
                    valid_length = 0
                    steps_since_last_eval = 0
                steps_since_last_eval += 1
                if data_split == "train":
                    self.steps += 1
                    # Save checkpoint if it is the checkpoint step
                    if self.steps % self.checkpoint_steps == 0:
                        self.save_checkpoint(self.steps)

        total_loss = normalise_metrics(total_loss)
        return total_loss

    def train(self):
        epoch = 0
        while self.steps <= self.configs.training_configs.max_steps:
            # Run one epoch of training
            self.epoch(epoch, "train")
            epoch += 1
            

    def log_to_wandb(self, epoch: int, train_metrics: dict, val_metrics: dict) -> None:
        # Log to WandB
        wandb_logs = {
            "epoch": epoch,
            "steps": self.steps,
        }
        wandb_logs.update(
            {
                f"train_{metric_name}": value
                for metric_name, value in train_metrics.items()
            }
        )
        wandb_logs.update(
            {
                f"val_{metric_name}": value
                for metric_name, value in val_metrics.items()
            }
        )
        self.accelerator.log(wandb_logs)

        # Print the log for verbosity
        for metric_name, value in wandb_logs.items():
            print(f"- {metric_name}: {value:.4f}")

    def save_checkpoint(self, steps: int) -> None:
        """
        Save checkpoints of all training components

        Args:
            epoch (int): Current epoch
            metrics (dict): Current metrics achieved by the model
        """
        self.accelerator.wait_for_everyone()
        self.accelerator.save_model(self.model, f"{self.checkpoint_path}_{steps}.pt")
        # checkpoint = {
        #     "epoch": epoch,
        #     "model_state_dict": self.model.state_dict(),
        #     "optimizer_state_dict": self.optimizer.state_dict(),
        # }
        # checkpoint.update(metrics)
        # torch.save(checkpoint, f"{self.checkpoint_path}_{epoch}.pt")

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

    def calculate_biological_metrics(self, 
                                    batch_input_sequences, 
                                    batch_output_sequences, 
                                    data_split,
                                    batch_expected_output_sequences):
        # print("\nCalculating biological metrics...\n")
        # print(data_split)
        valid_length = 0
        metrics = reset_metrics()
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
                                                    input_length = self.configs.model_configs.hyperparameters.max_seq_len,
                                                    bos_idx=self.tokenizer.bos_token_id,
                                                    eos_idx=self.tokenizer.eos_token_id,
                                                    padding_idx=self.tokenizer.pad_token_id,
                                                    device=self.device,
                                                    sample_method = self.configs.validation_configs.sample_method,
                                                    topk=self.configs.validation_configs.top_k,
                                                    beam_width=self.configs.validation_configs.beam_width)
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

            if self.configs.training_configs.training_type == "pt":
                reconstructed_sequences = reconstruct_pt_sequences( output_sequences, 
                                                                    input_sequences, 
                                                                    self.tokenizer, 
                                                                    self.configs.model_configs.hyperparameters.batch_size, 
                                                                    self.configs.model_configs.hyperparameters.max_seq_len, 
                                                                    self.vocab_size_no_extra, 
                                                                    self.device)  
                predicted_sequences = reconstruct_pt_sequences( predicted_outputs, 
                                                                    input_sequences, 
                                                                    self.tokenizer, 
                                                                    self.configs.model_configs.hyperparameters.batch_size, 
                                                                    self.configs.model_configs.hyperparameters.max_seq_len, 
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
                
                species = self.tokenizer.batch_decode(input_sequences[:,1].unsqueeze(dim=1),
                                                    skip_special_tokens=True)
                # print(f"Species: {species[0]}")
                # raise NotImplementedError("PT sequence reconstruction not fully implemented")
                for i in range(len(samples)):
                    samples[i] = strip_tags(samples[i]) 
                    targets[i] = strip_tags(targets[i])

            else:
                targets = []
                samples = []
                species = self.tokenizer.batch_decode(input_sequences[:,1].unsqueeze(dim=1),
                                                    skip_special_tokens=True)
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
            if self.configs.training_configs.verbose:
                raise NotImplementedError("Verbose output not implemented for this model type")
                with open(os.path.join(self.outputs_dir, self.configs.training_configs.verbose_output_file), "a") as output_file:
                    output_file.write(f"Reconstructed Sequence: {reconstructed_sequence_str}\r\n")


            

            # Compute local alignment scores
            # n = 0
            for sample, target, species_instance in zip(samples, targets, species):   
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

                if species_instance == "<human>":
                    metrics["avg_alignment_loss_protein_human"] += (alignment_target_protein - alignment_score_protein)
                    metrics["avg_alignment_loss_rna_human"] += (alignment_target_rna - alignment_score_rna)
                    metrics["human_examples"] = metrics.get("human_examples", 0) + 1
                elif species_instance == "<canine>":
                    metrics["avg_alignment_loss_protein_canine"] += (alignment_target_protein - alignment_score_protein)
                    metrics["avg_alignment_loss_rna_canine"] += (alignment_target_rna - alignment_score_rna)
                    metrics["canine_examples"] = metrics.get("canine_examples", 0) + 1
                elif species_instance == "<alpaca>":
                    metrics["avg_alignment_loss_protein_alpaca"] += (alignment_target_protein - alignment_score_protein)
                    metrics["avg_alignment_loss_rna_alpaca"] += (alignment_target_rna - alignment_score_rna)
                    metrics["alpaca_examples"] = metrics.get("alpaca_examples", 0) + 1
                elif species_instance == "<mouse>":
                    metrics["avg_alignment_loss_protein_mouse"] += (alignment_target_protein - alignment_score_protein)
                    metrics["avg_alignment_loss_rna_mouse"] += (alignment_target_rna - alignment_score_rna)
                    metrics["mouse_examples"] = metrics.get("mouse_examples", 0) + 1
                
                # metrics["avg_charge_at_pH7"] += charge_at_pH7
                # metrics["avg_gravy"] += gravy
                # metrics["avg_instability_index"] += instability_index
                # metrics["avg_molecular_weight"] += molecular_weight

                # metrics["avg_charge_at_pH7_dev"] += (charge_at_pH7 - org_charge_at_pH7)
                # metrics["avg_gravy_dev"] += (gravy - org_gravy)
                # metrics["avg_instability_index_dev"] += (instability_index - org_instability_index)
                # metrics["avg_molecular_weight_dev"] += (molecular_weight - org_molecular_weight)

                if(self.configs.training_configs.verbose):
                    with open(os.path.join(self.outputs_dir, self.configs.training_configs.samples_output_file), "a") as output_file:
                        output_file.write(target + "\r\n")
                        output_file.write(targets[i] + "\r\n")
                        output_file.write(sample + "\r\n")
                        output_file.write(samples[i] + "\r\n\r\n")
                
                if(self.configs.training_configs.verbose and (alignment_target_rna - alignment_score_rna > 150)):
                    with open(os.path.join(self.outputs_dir, self.configs.training_configs.verbose_output_file), "a") as output_file:
                        output_file.write(target + "\r\n")
                        output_file.write(targets[i] + "\r\n")
                        output_file.write(sample + "\r\n")
                        output_file.write(samples[i] + "\r\n\r\n")
            metrics["avg_alignment_log_probability"] += prediction_probabilities.sum().item()
            metrics["avg_token_mismatch"] += np.sum(np.asarray(batch_expected_output_sequences.cpu()) != np.asarray(predicted_outputs[:, :-1].cpu()))
        return valid_length, metrics
    
