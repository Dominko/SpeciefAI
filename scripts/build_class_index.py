import argparse
import os
import sys
from dotenv import load_dotenv
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import json

sys.path.append(os.getcwd())
load_dotenv("env/.env")

from src.configs import TrainingConfigs
from src.dataset.dataset import SequenceDataset
from src.utils import common_utils
from src.utils.DataCollatorForT5MLM import compute_t5_input_and_target_lengths

from transformers import T5Tokenizer

def _append_to_npy(filepath, indices):
    """Append indices to .npy file"""
    new_data = np.array(indices, dtype=np.uint32)
    
    if os.path.exists(filepath):
        existing = np.load(filepath)
        combined = np.concatenate([existing, new_data])
        np.save(filepath, combined)
    else:
        np.save(filepath, new_data)

def build_class_index(dataset, output_dir, chunk_size=10000000, resume=True):
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_file = os.path.join(output_dir, 'checkpoint.json')
    
    # Try to resume
    start_idx = 0
    class_counts = {}
    class_files = {}
    
    if resume and os.path.exists(checkpoint_file):
        print("Found checkpoint, resuming...")
        with open(checkpoint_file, 'r') as f:
            checkpoint = json.load(f)
        start_idx = checkpoint['last_idx'] + 1
        class_counts = checkpoint['class_counts']
        
        # Open existing files in append mode
        for label in class_counts:
            filepath = os.path.join(output_dir, f"{label}.npy")
            class_files[label] = filepath
    
    # Process from start_idx
    temp_buffers = {label: [] for label in class_counts}
    buffer_size = 1_000_000
    
    print(f"Starting from index {start_idx:,}...")
    
    for idx in tqdm(range(start_idx, len(dataset)), initial=start_idx, total=len(dataset)):
        label = dataset[idx]['species']
        
        # Initialize new class
        if label not in class_counts:
            class_counts[label] = 0
            temp_buffers[label] = []
            class_files[label] = os.path.join(output_dir, f"{label}.npy")
        
        temp_buffers[label].append(idx)
        class_counts[label] += 1
        
        # Flush buffer when full
        if len(temp_buffers[label]) >= buffer_size:
            _append_to_npy(class_files[label], temp_buffers[label])
            temp_buffers[label] = []
        
        # Checkpoint
        if (idx + 1) % chunk_size == 0:
            # Flush all buffers
            for label in temp_buffers:
                if temp_buffers[label]:
                    _append_to_npy(class_files[label], temp_buffers[label])
                    temp_buffers[label] = []
            
            # Save checkpoint
            with open(checkpoint_file, 'w') as f:
                json.dump({
                    'last_idx': idx,
                    'class_counts': class_counts
                }, f)
            print(f"\nCheckpoint saved at index {idx:,}")
    
    # Final flush
    for label in temp_buffers:
        if temp_buffers[label]:
            _append_to_npy(class_files[label], temp_buffers[label])
    
    # Save metadata
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump({'class_counts': class_counts}, f, indent=2)
    
    print("Indexing complete!")
    return class_counts

def argument_parser():
    parser = argparse.ArgumentParser(
        description="Doggy AI project"
    )
    parser.add_argument("--config_filepath", type=str, required=True)
    parser.add_argument("--output_class_indices_file_path", type=str, required=True)
    parser.add_argument("--output_class_counts_file_path", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, required=True)
    args = parser.parse_args()
    return args

def main():
    args = argument_parser()

    configs = TrainingConfigs(**common_utils.load_yaml(args.config_filepath))

    sequence_one_hot = False
    label_one_hot = False
    prepend_start_token = True

    tokenizer = T5Tokenizer(
            vocab_file=configs.model_configs.tokenizer_path,
            extra_ids=configs.dataset_configs.extra_ids,
            legacy=False,
            bos_token="<s>",
            add_prefix_space=False,
        )
    expanded_inputs_length, target_length = compute_t5_input_and_target_lengths(
            inputs_length=configs.model_configs.hyperparameters.max_seq_len,
            noise_density=configs.dataset_configs.corrupted_percentage,
            mean_noise_span_length=configs.dataset_configs.mean_noise_span_length,
        )
    
    num_workers = 100

    dataset = SequenceDataset(
            configs.dataset_configs,
            tokenizer,
            "train",
            configs.model_configs.hyperparameters.max_seq_len,
            target_length,
            sequence_one_hot,
            label_one_hot,
            prepend_start_token=prepend_start_token,
            num_workers=num_workers,
        )

    output_class_indices_file_path = args.output_class_indices_file_path
    output_class_counts_file_path = args.output_class_counts_file_path
    chunk_size = args.chunk_size
    # Run once:
    class_counts = build_class_index(
        dataset, 
        output_dir=output_class_indices_file_path,
        chunk_size=chunk_size  # Adjust based on memory
    )

    # Save counts
    with open(output_class_counts_file_path, 'w') as f:
        json.dump(class_counts, f)


if __name__ == "__main__":
    main()