import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import TransformerDecoder, TransformerEncoder
from torch.nn import functional as F
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.configs import ModelConfigs
from src.utils.model_utils import generate_square_subsequent_mask

import random

# import torchaudio
# from torchaudio.models.decoder import ctc_decoder

from src.models.decoders.beam_search import beam_search
from src.models.decoders.beam_search_dominik import beam_search_dominik

import math

import numpy as np

class DoggyT5Simple(nn.Module):
    def __init__(self, model_configs: ModelConfigs, tokenizer: PreTrainedTokenizer, device=None, **kwargs):
        super().__init__()
        self.input_length = model_configs.hyperparameters.max_seq_len
        self.output_length = kwargs["target_length"]

        self.embedding_dim = model_configs.hyperparameters.embedding_dim
        self.hidden_dim = model_configs.hyperparameters.hidden_dim
        self.nhead = model_configs.hyperparameters.nhead
        self.num_layers = model_configs.hyperparameters.num_layers
        self.dropout = model_configs.hyperparameters.dropout
        self.ff_size = model_configs.hyperparameters.ff_size

        self.tokenizer = tokenizer

        # self.vocab_size = kwargs["vocab_size"] - 1
        self.vocab_size = kwargs["vocab_size"]

        self.padding_idx = kwargs["padding_idx"]
        self.bos_idx = kwargs["bos_idx"]
        self.eos_idx = kwargs["eos_idx"]

        self.device = device

        self._build_model()

    def _build_model(self):
        self.embedding = nn.Embedding(self.vocab_size, self.hidden_dim, padding_idx = self.padding_idx)
        # self.embedding = nn.Embedding(self.vocab_size, self.hidden_dim)

        # self.output_embedding = nn.Embedding(self.vocab_size, self.hidden_dim)

        self.positional_embedding = PositionalEncoder(
            self.hidden_dim, self.dropout, self.input_length, self.device
        )

        # self.output_positional_embedding = PositionalEncoder(
        #     self.hidden_dim, self.dropout, self.input_length, self.device
        # )
        
        self.transformer = nn.Transformer(
            d_model=self.hidden_dim,
            nhead=self.nhead,
            num_decoder_layers=self.num_layers,
            num_encoder_layers=self.num_layers,
            dim_feedforward=self.ff_size,
            dropout=self.dropout,
            batch_first=True
        )

        self.linear = nn.Linear(self.hidden_dim, self.vocab_size)

    def forward(self, input_sequence, output_sequence, expected_output_sequences=None, mask=None):
        print("Input sequences shape:", input_sequence.shape)
        print("Output sequences shape:", output_sequence.shape)
        
        input_embedded = self.embedding(input_sequence) 
        input_embedded =  math.sqrt(self.hidden_dim) * input_embedded
        input_positioned = self.positional_embedding(input_embedded)

        output_embedded = self.embedding(output_sequence) * math.sqrt(self.hidden_dim)
        output_positioned = self.positional_embedding(output_embedded)

        input_pad_mask = input_sequence == self.padding_idx
        output_pad_mask = output_sequence == self.padding_idx

        print("Input embeddings shape:", input_positioned.shape)
        print("Output embeddings shape:", output_positioned.shape)

        if mask is None:
            mask = nn.Transformer.generate_square_subsequent_mask(output_sequence.size(1)).to(self.device)

        print("Mask shape:", mask.shape)

        raise Exception()

        output_decoded = self.transformer(
            input_positioned,
            output_positioned,
            tgt_mask=mask,
            src_key_padding_mask=input_pad_mask,
            tgt_key_padding_mask=output_pad_mask
        )

        out = self.linear(output_decoded)

        # out = self.softmax(out)

        # out = out @ self.embedding.weight.T

        if expected_output_sequences is None:
            return out
        else:
            out = out.permute(0, 2, 1)
            loss = F.cross_entropy(out, expected_output_sequences, ignore_index=self.padding_idx)
            return out, loss

    def step(self, input_sequence, output_sequence, debug=False):
        input = input_sequence[:, :-1]
        output = output_sequence[:, :-1]
        target = output_sequence[:, 1:].contiguous().view(-1)

        # mask = generate_square_subsequent_mask(input.size(1)).to(self.device)
        mask = nn.Transformer.generate_square_subsequent_mask(input.size(1)).to(self.device)

        # print(input[0])
        # print(output[0])
        # print(mask[0])
        generated_sequences = self.forward(input, output, mask)
        # print(generated_sequences[0])
        generated_sequences = generated_sequences.view(-1, self.vocab_size)
        # print(generated_sequences[0])

        # if(debug):
        # print(generated_sequences.shape)
        # print(target.shape)

        # raise Exception()

        # loss = F.cross_entropy(generated_sequences, target, ignore_index=self.padding_idx)
        loss = F.cross_entropy(generated_sequences, target, ignore_index=self.padding_idx)
        # print(loss)
        # raise Exception()

        return {"loss": loss, 
                "perplexity": torch.exp(loss)}

    

class PositionalEncoder(nn.Module):
    def __init__(self, hidden_dim, dropout, max_seq_len=1300, device=None):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.position = torch.arange(max_seq_len).unsqueeze(1)
        self.positional_encoding = torch.zeros(1, max_seq_len, hidden_dim)

        _2i = torch.arange(0, hidden_dim, step=2).float()
        # PE(pos, 2i) = sin(pos/10000^(2i/d_model))
        self.positional_encoding[0, :, 0::2] = torch.sin(
            self.position / (10000 ** (_2i / hidden_dim))
        )
        # PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        self.positional_encoding[0, :, 1::2] = torch.cos(
            self.position / (10000 ** (_2i / hidden_dim))
        )

        self.device = device

    def forward(self, x):
        # batch_size, input_len, embedding_dim
        batch_size, seq_len, _ = x.size()

        position_encoding = self.positional_encoding[:batch_size, :seq_len, :].to(
            self.device
        )

        x += position_encoding

        return self.dropout(x)