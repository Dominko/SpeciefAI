import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.autograd import Variable
import wandb

sys.path.append(os.getcwd())

from dotenv import load_dotenv

load_dotenv("env/.env")

from src.configs import TestingConfigs, TrainingConfigs
from src.dataset.dataset import SequenceDataset
from src.dataset.dataset_seq_2_seq import SequenceDatasetS2S
from src.models.DoggyTransformer import DoggyTransformer
# from src.models.vaxformer import Vaxformer
from src.utils import common_utils, model_utils

from transformers import T5Tokenizer

from src.utils.DataCollatorForT5MLM import compute_t5_input_and_target_lengths

from src.sampler import Sampler

def argument_parser():
    parser = argparse.ArgumentParser(
        description="Doggy AI project"
    )
    parser.add_argument("--config_filepath", type=str, required=True)
    parser.add_argument("--log_to_wandb", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4, required=False)
    parser.add_argument("--num_devices", type=int, default=1, required=False)
    args = parser.parse_args()
    return args


def main():
    args = argument_parser()
    configs = TestingConfigs(**common_utils.load_yaml(args.config_filepath))
    train_configs = TrainingConfigs(
        **common_utils.load_yaml(configs.pretrained_model_configs_path)
    )

    if configs.batch_size_override is not None:
        train_configs.model_configs.hyperparameters.batch_size = configs.batch_size_override

    common_utils.setup_random_seed(configs.random_seed)
    outputs_dir = common_utils.setup_experiment_folder(
        configs.run_name,
        os.path.join(os.getcwd(), configs.outputs_dir)
    )
    print(f"Outputs dir: {outputs_dir}")
    device = common_utils.setup_device(configs.device)
    print(f"Running on {device}")

    num_workers = args.num_workers
    num_devices = args.num_devices

    # verify that cuda is available
    if torch.cuda.is_available():
        print(f"Using {torch.cuda.device_count()} GPUs")
    else:
        raise RuntimeError("CUDA is not available, but requested.")


    full_filename = os.path.join(
            outputs_dir, f"{configs.run_name}_samples"
        )

    if train_configs.model_configs.model_type in [
        "DoggyTransformer", "t5", "t5_simple"
    ]:
        sequence_one_hot = False
        label_one_hot = False
        prepend_start_token = True

    expanded_inputs_length, target_length = compute_t5_input_and_target_lengths(
            inputs_length=train_configs.model_configs.hyperparameters.max_seq_len,
            noise_density=train_configs.dataset_configs.corrupted_percentage,
            mean_noise_span_length=train_configs.dataset_configs.mean_noise_span_length,
        )
    
    input_only = configs.input_only
    
    # Intialise tokeniser
    if train_configs.model_configs.tokenizer == "Base":
        tokenizer = T5Tokenizer(
            vocab_file=train_configs.model_configs.tokenizer_path,
            extra_ids=train_configs.dataset_configs.extra_ids,
            legacy=False,
            bos_token="<s>",
            add_prefix_space=False,
        )
        
    if tokenizer == "BPE":
        # TODO: Implement
        raise NotImplementedError()

    if tokenizer == "ProtGPT2":
        # TODO: Implement
        raise NotImplementedError()

    sample_dataset = setupDataset(
        configs.sample_conf,
        tokenizer,
        "sample",
        train_configs.model_configs.hyperparameters.max_seq_len,
        target_length,
        sequence_one_hot,
        label_one_hot,
        prepend_start_token,
        train_configs.training_configs.training_type,
        num_workers=num_workers,
        input_only=input_only
    )

    sampler = Sampler(
        configs,
        train_configs,
        full_filename,
        input_only,
        sample_dataset,
        outputs_dir,
        prepend_start_token,
        tokenizer,
        target_length,
        device=device,
    )

    sampler.sample()

def setupDataset(dataset_configs, 
                 tokenizer, 
                 split, 
                 max_seq_len, 
                 target_length,
                 sequence_one_hot,
                 label_one_hot,
                 prepend_start_token,
                 mode,
                 num_workers,
                 input_only
                 ):
    if mode == "pt":
        return SequenceDatasetS2S(
            dataset_configs,
            tokenizer,
            split,
            max_seq_len,
            target_length,
            sequence_one_hot,
            label_one_hot,
            prepend_start_token=prepend_start_token,
            num_workers=num_workers,
            input_only=input_only,
        )
    else:
        return SequenceDataset(
            dataset_configs,
            tokenizer,
            split,
            max_seq_len,
            target_length,
            sequence_one_hot,
            label_one_hot,
            prepend_start_token=prepend_start_token,
            num_workers=num_workers,
            input_only=input_only,
        )


if __name__ == "__main__":
    main()
