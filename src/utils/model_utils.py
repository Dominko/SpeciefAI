from typing import Dict

import torch
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from torch import Tensor


def generate_square_subsequent_mask(size: int) -> Tensor:
    """Generates an upper-triangular matrix of -inf, with zeros on diag."""
    return torch.triu(torch.ones(size, size) * float("-inf"), diagonal=1)


def write_sequences_to_fasta(sequences: Dict[str, int], filename):
    """


    Args:
        sequences (Dict[str, int]): _description_
        filename (_type_): _description_

    Returns:
        _type_: _description_
    """
    records = []

    for sequence, count in sequences.items():
        record = SeqRecord(Seq(sequence), id=f"", description=f"{count}")
        records.append(record)

    fd = open(filename, "w")
    SeqIO.write(records, fd, format="fasta")
    fd.close()

    return records

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,} ({total/1e6:.1f}M)")
    print(f"Memory (FP32): {total * 4 / 1e9:.2f} GB")
    
    # Breakdown by component
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name}: {params:,} ({params/1e6:.1f}M)")