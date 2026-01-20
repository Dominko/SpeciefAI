import os
import random
from datetime import datetime
from typing import Optional, Tuple

import re

import numpy as np
import torch
import yaml
from torch import nn

from ..configs import TestingConfigs, TrainingConfigs

import re
import gc

def setup_experiment_folder(name, outputs_dir: str) -> Tuple[str, str]:
    """
    Utility function to create and setup the experiment output directory.
    Return both output and checkpoint directories.

    Args:
        outputs_dir (str): The parent directory to store
            all outputs across experiments.

    Returns:
        Tuple[str, str]:
            outputs_dir: Directory of the outputs (checkpoint_dir and logs)
            checkpoint_dir: Directory of the training checkpoints
    """
    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    outputs_dir = os.path.join(outputs_dir, f'{name}_{now}')
    checkpoint_dir = os.path.join(outputs_dir, "checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)

    return outputs_dir


def setup_device(device: Optional[str] = None, distributed:bool = None) -> torch.device:
    """
    Utility function to setup the device for training.
    Set to the selected CUDA device(s) if exist.
    Set to "mps" if using Apple silicon chip.
    Set to "cpu" for others.

    Args:
        device (Optional[str], optional): Integer of the GPU device id,
            or str of comma-separated device ids. Defaults to None.

    Returns:
        torch.device: The chosen device(s) for the training
    """
    if distributed:
        device = "cuda"
    elif torch.cuda.is_available():
        device = f"cuda:{device}"
    else:
        try:
            if torch.backends.mps.is_available():
                device = "mps"
        except:
            device = "cpu"
    return torch.device(device)


def setup_random_seed(seed: int, is_deterministic: bool = True) -> None:
    """
    Utility function to setup random seed. Apply this function early on the training script.

    Args:
        seed (int): Integer indicating the desired seed.
        is_deterministic (bool, optional): Set deterministic flag of CUDNN. Defaults to True.
    """
    # set the seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if is_deterministic is True:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def count_parameters(model: nn.Module) -> int:
    """
    Utility function to calculate the number of parameters in a model.

    Args:
        model (nn.Module): Model in question.

    Returns:
        int: Number of parameters of the model in question.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_yaml(filepath: str) -> dict:
    """
    Utility function to load yaml file, mainly for config files.

    Args:
        filepath (str): Path to the config file.

    Raises:
        exc: Stop process if there is a problem when loading the file.

    Returns:
        dict: Training configs.
    """
    with open(filepath, "r") as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            raise exc


def save_training_configs(configs: TrainingConfigs, output_dir: str):
    """
    Save training config

    Args:
        configs (TrainingConfigs): Configs used during training for reproducibility
        output_dir (str): Path to the output directory
    """
    filepath = os.path.join(output_dir, "configs.yaml")
    with open(filepath, "w") as file:
        _ = yaml.dump(configs.dict(), file)

def save_test_configs(configs: TestingConfigs, output_dir: str):
    """
    Save training config

    Args:
        configs (TrainingConfigs): Configs used during training for reproducibility
        output_dir (str): Path to the output directory
    """
    filepath = os.path.join(output_dir, "test_configs.yaml")
    with open(filepath, "w") as file:
        _ = yaml.dump(configs.dict(), file)


pattern = re.compile("[^AatTgGcC*?]")

def is_gene_valid(seq):
    if len(seq) % 3 != 0:
        return False
    if re.search(pattern, str(seq)):
        return False
    
    return True

def strip_tags(sequence):
    sequence = re.sub("<[^>]+>", "", sequence)
    return sequence.replace(" ", "")

def reconstruct_ft_sequence(sequence, cdrs ):
    
    # Get CDRs
    cdrs = cdrs[cdrs.find("<H-CDR-1>")+9:]
    cdr_1 = cdrs[:cdrs.find("<")]
    cdrs = cdrs[cdrs.find(">")+1:]
    cdr_2 = cdrs[:cdrs.find("<")]
    cdrs = cdrs[cdrs.find(">")+1:]
    cdr_3 = cdrs[:cdrs.find("<")]

    # Replace tags in sequence with CDRs
    sequence = sequence.replace("<H-CDR-1>", cdr_1).replace("<H-CDR-2>", cdr_2).replace("<H-CDR-3>", cdr_3)
    sequence = strip_tags(sequence)
    
    return sequence

extra_id_template = "<extra_id_?>"

def reconstruct_pt_sequence(sequence, generated ):
    sequence = sequence.replace(" ", "")
    generated = generated.replace(" ", "")
    i = 0
    reconstructed = sequence
    while True:
        # Find next id in input
        extra_id = extra_id_template.replace("?", str(i))
        
        idx = sequence.find(extra_id)

        # Check if extra id exsits
        if idx == -1:
            # print(reconstructed)
            return strip_tags(reconstructed)

        # Find extra id in generated
        start_idx = generated.find(extra_id)
        # If extra id is not found, skip (i.e. replace with "")
        if start_idx == -1:
            i += 1
            continue
        generated = generated[start_idx+len(extra_id):]
        end_idx = generated.find("<")
        if start_idx == -1:
            end_idx = len(generated)-1

        chunk = generated[:end_idx]
        # print(chunk)
        reconstructed = reconstructed.replace(extra_id, chunk)

        # print(generated)
        # print(reconstructed)

        i += 1

def log_data_mem_usage():
    total_sizes = 0
    available_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    objects = []
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) or (hasattr(obj, 'data') and torch.is_tensor(obj.data)):
                obj_names = []
                for referrer in gc.get_referrers(obj):
                    if isinstance(referrer, dict):
                        for k, v in referrer.items():
                            if v is obj:
                                obj_names.append(k)
                if len(obj_names) == 0:
                    obj_names.append("NONE")
                objects.append((obj, obj_names[0]))
                

        except:
            pass
    objects.sort(key=lambda x: x[1])
    for obj, obj_name in objects:
        if obj_name == "NONE":
            print(obj_name, type(obj), obj.size())
    
    # Print number of instances with each name
    name_count = {}
    sizes = {}
    for obj, obj_name in objects:
        if obj_name not in name_count:
            name_count[obj_name] = 0
            sizes[obj_name] = 0
        name_count[obj_name] += 1
        sizes[obj_name] += obj.element_size() * obj.nelement()
    
    for name, count in name_count.items():
        # print(f"{name}: {count}")
        if name == "NONE":
            print(f"{name}: {count}")
    for name, size in sizes.items():
        # print(f"{name}: {size}")
        if name == "NONE":
            print(f"{name}: {size}")
    print(f"Allocated memory {torch.cuda.memory_allocated(0)/(1024**3):.2f} GB")
    print(f"Cached memory {torch.cuda.memory_reserved(0)/(1024**3):.2f} GB")
    print(f"Total size of tensors {total_sizes:.2f} GB")

def log_tensor_mem_usage():
    total_memory = 0
    tensor_list = []
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj) and obj.is_cuda:
                size_mb = obj.element_size() * obj.nelement() / 1e6
                if size_mb > 1:  # Only show tensors > 1MB
                    tensor_list.append((size_mb, obj.shape, obj.dtype, type(obj)))
                    total_memory += size_mb
        except:
            pass

    # Sort by size
    tensor_list.sort(reverse=True)

    print(f"Total GPU memory in tensors: {total_memory:.2f} MB")
    print("\nLargest tensors:")
    for size_mb, shape, dtype, obj_type in tensor_list[:20]:
        print(f"{size_mb:8.2f} MB - shape: {shape} - dtype: {dtype}")