from typing import List, Optional

from pydantic import BaseModel



class DataSplitConfigs(BaseModel):
    input_sequences_path: Optional[str] = None
    output_sequences_path: Optional[str] = None


class DatasetConfigs(BaseModel):
    train: Optional[DataSplitConfigs] = None
    val: Optional[DataSplitConfigs] = None
    test: Optional[DataSplitConfigs] = None
    sample: Optional[DataSplitConfigs] = None
    corrupted_percentage: Optional[float] = 0.15
    mean_noise_span_length: Optional[float] = 3.0
    extra_ids: Optional[int] = 100
    dataset_temperature: Optional[float] = None
    dataset_rebalance_strength: Optional[float] = None
    dataset_freqs_path: Optional[str] = None
    dataset_indices_path: Optional[str] = None
    save_randomized_sequences: bool = False
    save_randomized_sequences_path: Optional[str] = None

class HyperparametersConfigs(BaseModel):
    # General hyperparameters
    max_seq_len: int
    dropout: float = 0.0
    batch_size: int = 64
    optimizer: str = "adam"
    scheduler: str = "constant"
    learning_rate: float = 0.1
    grad_accumulation_step: int = 1
    ff_size: int = 2048
    # If not based on LLM
    embedding_dim: Optional[int] = 32
    hidden_dim: Optional[int] = 512
    nhead: Optional[int] = 8
    num_layers: Optional[int] = 6
    # Adam
    decayw: Optional[float] = 0.01
    # Adafactor
    beta1: Optional[float] = None

class ModelConfigs(BaseModel):
    model_type: str
    model_state_dict_path: Optional[str] = None
    replace_output_head: bool = False
    hyperparameters: Optional[HyperparametersConfigs] = None
    extra_attribute: bool = False
    tokenizer:str = "Base"
    tokenizer_path:Optional[str] = None

class SetupConfigs(BaseModel):
    max_steps: int = 10000000
    eval_steps: int = 100000
    biological_eval_steps: int = 100
    checkpoint_steps: int = 100000
    device: Optional[int] = 0
    random_seed: int = 1234
    outputs_dir: str = "outputs"
    training_type: str = "pt"
    wandb_project: str = "doggy_ai"
    wandb_name: str = "doggy_ai"
    wandb_id: Optional[str] = None
    start_step: Optional[int] = None
    verbose: bool = False
    mem_debug: bool = False
    verbose_output_file: Optional[str] = "debug_output"
    samples_output_file: Optional[str] = "samples_output"
    distributed: bool = False

class ValidationConfigs(BaseModel):
    substitution_matrix: str = "PAM30"
    gap_insertion_penalty: int = -11
    gap_extension_penalty: int = -1
    sample_method: str = "topk"
    top_k: Optional[int] = 1
    beam_width: Optional[int] = 5

class TrainingConfigs(BaseModel):
    dataset_configs: DatasetConfigs
    model_configs: ModelConfigs
    training_configs: SetupConfigs
    validation_configs: ValidationConfigs

class TestingConfigs(BaseModel):
    run_name: str = "test_run"
    random_seed: int = 1234
    outputs_dir: str = "test_outputs"
    device: Optional[int] = 0
    pretrained_model_state_dict_path: str
    pretrained_model_configs_path: str
    top_k: Optional[int] = 5
    beam_width: Optional[int] = 5
    samples_per_input: int = 1
    sample_method: str = "topk"
    sample_conf: DatasetConfigs
    input_only: bool = True
    verbose: bool = False
    fixed_residue_file: Optional[str] = None
    distributed: bool = False
    batch_size_override: Optional[int] = None
