'''
Note that this code mostly comes from https://github.com/huggingface/transformers/blob/main/examples/flax/language-modeling/run_t5_mlm_flax.py with some modifications.
The code here doesn't rely on flax anymore.
'''

from typing import Dict, List
import numpy as np
from transformers import (
    BatchEncoding,
    PreTrainedTokenizerBase,
    DefaultDataCollator
)
from dataclasses import dataclass
import torch

@dataclass
class DataSaverCollator(DefaultDataCollator):
    def __init__(self, out_path: str):
        self.out_path = out_path
        super().__init__()

    def __call__(self, examples: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        # print(examples)

        batch = BatchEncoding(
            {
                k: np.array([examples[i][k] for i in range(len(examples))])
                for k, v in examples[0].items()
            }
        )

        species = batch['species']
        run = batch['run']
        chain_type = batch["chain_type"]
        sequence = batch["sequence"]
        cdr1 = batch["cdr1"]
        cdr2 = batch["cdr2"]
        cdr3 = batch["cdr3"]
        fwr1 = batch["fwr1"]
        fwr2 = batch["fwr2"]
        fwr3 = batch["fwr3"]
        fwr4 = batch["fwr4"]

        data_string = np.array([f"{species[i]},{run[i]},{chain_type[i]},{sequence[i]},{cdr1[i]},{cdr2[i]},{cdr3[i]},{fwr1[i]},{fwr2[i]},{fwr3[i]},{fwr4[i]}" for i in range(len(chain_type))])
        
        with open(self.out_path, "a") as f:
            for line in data_string:
                f.write(line + "\n")

        return super().__call__(examples)