# SpeciefAI

**Multi-species mRNA-level antibody framework generation using transformers.**

SpeciefAI is a T5-style encoder–decoder transformer that performs *species
sequence-harmonisation* of antibodies (Abs) and nanobodies (Nbs). Given the
Complementarity-Determining Regions (CDRs) of a variable domain and a target
species, the model generates matching Framework Regions (FRs) — and it does so
**directly in mRNA (nucleotide) space** rather than generating protein and
back-translating.

This addresses two species-dependent requirements at once:

- the encoded protein must resemble the natural Ab repertoire of the recipient
  species (e.g. humanisation, caninisation)
- the mRNA encoding must support efficient expression in the host species.

The model is trained on six species (human, mouse, rat, rhesus macaque, dog and
alpaca) and can re-harmonise a sequence to any of them by swapping the species
token at generation time.

This repository contains the code accompanying the paper *SpeciefAI:
Multi-species mRNA-level Antibody Framework Generation using Transformers*.

---

## Contents

- [How the model works](#how-the-model-works)
- [Installation](#installation)
- [Data format](#data-format)
- [Tokenisers](#tokenisers)
- [Usage](#usage)
  - [1. Build class indices (optional)](#1-build-class-indices-optional)
  - [2. Train](#2-train)
  - [3. Sample](#3-sample)
- [Configuration reference](#configuration-reference)
- [Outputs](#outputs)
- [Repository layout](#repository-layout)
- [Antibody numbering utilities](#antibody-numbering-utilities)
- [Known issues](#known-issues)
- [Data availability](#data-availability)
- [Citation](#citation)

---

## How the model works

**Architecture.** A standard encoder–decoder transformer (`nn.Transformer`) with
learned token embeddings and sinusoidal positional encoding. The published
configuration ("medium") uses 12 layers, 12 attention heads, a hidden dimension
of 1,536 and a feed-forward dimension of 4,096 — see
`configs/train/full_medium_ft_remote_6mer.yaml`.

**Two-stage training.**

| Stage | `training_type` | Dataset class | Task |
|---|---|---|---|
| Pretraining | `pt` | `SequenceDatasetS2S` | T5-style span corruption over whole mRNA Ab sequences. Random spans are replaced with sentinel tokens (`corrupted_percentage: 0.20`, `mean_noise_span_length: 10.0` in the published run) and the model reconstructs the masked spans. |
| Finetuning | `ft` | `SequenceDataset` | Supervised CDR → FR generation. |

**Sequence construction (finetuning).** Each dataset row is assembled into a
tagged input/target pair:

```
input   <species><chain_type><H-CDR-1>{cdr1}<H-CDR-2>{cdr2}<H-CDR-3>{cdr3}
target  <species><chain_type>{fwr1}<H-CDR-1>{fwr2}<H-CDR-2>{fwr3}<H-CDR-3>{fwr4}
```

Species tokens: `<human>`, `<mouse>`, `<rat>`, `<rhesus>`, `<canine>`,
`<alpaca>`, `<llama>`. The five murine strain labels present in OAS
(`mouse_BALB/c`, `mouse_C57BL/6`, `mouse_RAG2-GFP/129Sve`,
`mouse_Swiss-Webster`, `HIS-Mouse`) are collapsed to `<mouse>` during
tokenisation. Chain tokens: `<heavy>`, `<light_kappa>`, `<light_lambda>`.

**Class rebalancing.** The training corpus is dominated by human sequences, so
finetuning can oversample under-represented species using the following method:

- `dataset_rebalance_strength` — keeps the proportion of each species constant
  within every batch, using precomputed per-class index files
  (`PrecomputedClassWeightedSampler`). This is what
  `configs/train/rebalance_experiment_*.yaml` use, and it requires running
  `scripts/build_class_index.py` first.

**Validation.** Beyond cross-entropy and perplexity, the trainer computes
"biological" metrics every `biological_eval_steps`: it generates sequences and
scores them against the ground truth with Biopython pairwise alignment at both
the nucleotide and the translated-protein level (substitution matrix `PAM30`,
gap penalties `11`/`1` by default), broken down per species.

---

## Installation

The project ships a fully pinned Conda environment (`spike_rna`, Python 3.11,
PyTorch 2.3 + CUDA):

```bash
conda env create -f env.yml
conda activate spike_rna
```

**Weights & Biases.** Pass `--log_to_wandb` to enable logging; without it W&B
runs in disabled mode.

---

## Data format

Datasets are **headerless CSV** files loaded through HuggingFace `datasets`.
Columns, in order:

```
species, run, chain_type, sequence, cdr1, cdr2, cdr3, fwr1, fwr2, fwr3, fwr4
```

All sequence fields are DNA/mRNA nucleotide strings; `sequence` is the full
variable domain and the CDR/FR fields are its regions in order
(`fwr1 + cdr1 + fwr2 + cdr2 + fwr3 + cdr3 + fwr4 == sequence`).

Small examples are in `datasets/sample/` (`sample_train`, `sample_val`,
`sample_test`). A single line looks like:

```
canine,canine_dataset,light_lambda,TCCTATGTGCTGTCT...,CGTATCGGAAGTTACAGT,GGTGAC,CTGTCTATGGGT...,TCCTATGTG...,GTTGAGTGG...,AATACCAGG...,TTCGGCGGAGGC...
```

When sampling with `input_only: true`, only
`species, run, chain_type, cdr1, cdr2, cdr3` are read — no ground-truth
frameworks are needed, and no alignment metrics are computed.

---

## Tokenisers

SentencePiece models live in `datasets/vocab/`. All of them share the same set
of special/species/chain/region tokens and differ only in how nucleotides are
segmented:

| File | Segmentation | Vocab size |
|---|---|---|
| `char_rna` / `1mer_rna` | single nucleotide | 31 |
| `2mer_rna` | 2-mer | 46 |
| `3mer_rna` / `codon_rna` | 3-mer / codon | 95 |
| `4mer_rna` | 4-mer | 287 |
| `5mer_rna` | 5-mer | 1,055 |
| `6mer_rna` | 6-mer | 4,127 |
| `bpe_rna` | learned BPE | 2,000 |

The published model uses `6mer_rna.model`. The
`configs/train/tokeniser_experiment_*` configs sweep this choice; note that
`max_seq_len` must be scaled inversely with k-mer size (~600 for 1-mer, ~100–150
for 6-mer).

The tokeniser is instantiated as a HuggingFace `T5Tokenizer` with
`extra_ids = dataset_configs.extra_ids` sentinel tokens appended for span
corruption. `model_configs.tokenizer` must currently be `"Base"`; `"BPE"` and
`"ProtGPT2"` are stubs.

---

## Usage

All three entry points take a single `--config_filepath` and must be run from
the repository root (they do `sys.path.append(os.getcwd())`).

### 1. Build class indices (optional)

Only needed if you are using `dataset_rebalance_strength`. This walks the
training set once and writes one `.npy` file of row indices per species, plus
`metadata.json` and a resumable `checkpoint.json`.

```bash
python scripts/build_class_index.py \
  --config_filepath configs/train/rebalance_experiment_025_medium_ft_remote_6mer.yaml \
  --output_class_indices_file_path /path/to/frequencies/train_indices \
  --output_class_counts_file_path  /path/to/frequencies/train_freqs \
  --chunk_size 10000000
```

| Argument | Meaning |
|---|---|
| `--config_filepath` | Training config whose `dataset_configs.train` split will be indexed. |
| `--output_class_indices_file_path` | Output **directory** for the per-class index files. Point `dataset_indices_path` at this. |
| `--output_class_counts_file_path` | Output JSON file of per-class counts. Point `dataset_freqs_path` at this. |
| `--chunk_size` | How often to write a resume checkpoint. Useful for very large datasets. |

Because the pass is resumable, an interrupted run picks up from the last
checkpoint automatically.

### 2. Train

`train.py` handles both pretraining and finetuning — the difference is
`training_configs.training_type` (`pt` or `ft`) and, for finetuning, a
`model_configs.model_state_dict_path` pointing at the pretrained checkpoint.

Launch it with `accelerate`:

```bash
accelerate launch --num_processes=2 --num_machines=1 \
    --mixed_precision="bf16" --dynamo_backend="no" \
  scripts/train.py \
    --config_filepath configs/train/sample_small_pt.yaml \
    --log_to_wandb \
    --num_workers 8
```

| Argument | Default | Meaning |
|---|---|---|
| `--config_filepath` | required | Path to a pretraining or finetuning config. |
| `--log_to_wandb` | off | Log metrics to Weights & Biases. |
| `--num_workers` | 4 | Processes used for dataset tokenisation (`datasets.map(num_proc=...)`). |
| `--num_devices` | 1 | Currently unused by the training loop. |

`scripts/train.sh` (2 GPUs) and `scripts/train_large.sh` (4 GPUs) are SLURM
wrappers around exactly this command, taking the config path as argument.

To reproduce the published run: pretrain with
`configs/train/full_medium_pt_remote_6mer.yaml`, then finetune with
`configs/train/full_medium_ft_remote_6mer.yaml` (or one of the
`rebalance_experiment_*` variants) after pointing `model_state_dict_path` at the
best pretraining checkpoint.

### 3. Sample

```bash
python scripts/sample.py --config_filepath configs/test/sample_small_sampling.yaml
```

Sampling reads *two* configs: the testing config you pass, and the training
config of the model being loaded (`pretrained_model_configs_path`, i.e. the
`configs.yaml` written into the training run's output folder). Architecture,
tokeniser and `max_seq_len` all come from the latter, so they always match the
checkpoint.

Decoding is either `topk` (with `top_k`; `top_k: 1` is greedy) or `beam` (with
`beam_width`). `samples_per_input` controls how many candidates are drawn per
input, which is how the diverse-candidate experiments are run.

`configs/test/` contains the sampling configs for each experiment in the paper —
multi-species vs. single-species models, idealised-antibody harmonisation for
human and murine inputs, nanobody humanisation, high-throughput sampling, and
the full test set.

---

## Configuration reference

Configs are YAML files validated by the Pydantic models in `src/configs.py`.

### Training config (`TrainingConfigs`)

**`dataset_configs`**

| Key | Meaning |
|---|---|
| `train` / `val` / `test` / `sample` | Each has `output_sequences_path` — path to the CSV for that split. |
| `corrupted_percentage` | Fraction of tokens masked during pretraining (noise density). |
| `mean_noise_span_length` | Mean length of a masked span. |
| `extra_ids` | Number of sentinel tokens added to the tokeniser. |
| `dataset_temperature` | Temperature-based species reweighting. Mutually exclusive with `dataset_rebalance_strength`. |
| `dataset_rebalance_strength` | λ for per-batch class rebalancing. Requires `dataset_indices_path`. |
| `dataset_indices_path` | Directory of per-class `.npy` indices from `build_class_index.py`. |
| `dataset_freqs_path` | JSON of per-class counts. |
| `save_randomized_sequences` / `save_randomized_sequences_path` | Dump the collated (corrupted) training batches to disk for inspection. |

**`model_configs`**

| Key | Meaning |
|---|---|
| `model_type` | `t5_simple`. |
| `model_state_dict_path` | Checkpoint to initialise from — set this for finetuning. |
| `replace_output_head` | Reinitialise the output projection when loading. |
| `tokenizer` | Must be `"Base"`. |
| `tokenizer_path` | Path to a `.model` file in `datasets/vocab/`. |
| `hyperparameters` | `max_seq_len`, `hidden_dim`, `nhead`, `num_layers`, `ff_size`, `dropout`, `batch_size`, `optimizer` (`adam`/`adamw`/`adafactor`), `decayw`, `scheduler` (e.g. `constant`, `cosine_with_warmup`), `learning_rate`, `grad_accumulation_step`. |

**`training_configs`**

| Key | Meaning |
|---|---|
| `max_steps` | Total optimiser steps. |
| `eval_steps` | Steps between validation passes. |
| `biological_eval_steps` | Steps between generation-based alignment metrics (expensive). |
| `checkpoint_steps` | Steps between checkpoints. |
| `training_type` | `pt` or `ft` — selects the dataset and objective. |
| `outputs_dir` | Parent directory for run folders. |
| `wandb_project` / `wandb_name` | W&B project and run name; `wandb_name` also names the output folder. |
| `distributed` | Use `accelerate`. Should be `true` when launched with `accelerate launch`. |
| `random_seed`, `device`, `verbose`, `mem_debug` | Misc. |

**`validation_configs`** — `substitution_matrix` (default `PAM30`),
`gap_insertion_penalty`, `gap_extension_penalty`, `sample_method`, `top_k`,
`beam_width`.

### Testing config (`TestingConfigs`)

| Key | Meaning |
|---|---|
| `pretrained_model_state_dict_path` | Path to `checkpoint_<step>.pt/model.safetensors` (sharded checkpoints are also supported). |
| `pretrained_model_configs_path` | The `configs.yaml` from that training run. |
| `sample_conf.sample.output_sequences_path` | Input CSV to sample from. |
| `sample_method`, `top_k`, `beam_width` | Decoding strategy. |
| `samples_per_input` | Candidates generated per input row. |
| `input_only` | `true` = CDRs only, no ground truth, no alignment metrics. |
| `batch_size_override` | Override the training config's batch size at inference. |
| `fixed_residue_file` | Optional pickle of positions to hold fixed during generation. |
| `run_name`, `outputs_dir`, `device`, `random_seed`, `distributed` | Misc. |

---

## Outputs

Every run creates a timestamped folder:

```
<outputs_dir>/<wandb_name>_<YYYY_MM_DD__HH_MM_SS>/
├── configs.yaml                    # the resolved config (pass this to sample.py)
├── checkpoint/                     # created at startup
├── checkpoint_<step>.pt/
│   └── model.safetensors           # written by accelerate's save_model
├── samples_output                  # periodic generated samples
└── debug_outputs                   # verbose diagnostics (verbose: true)
```

Sampling runs write to `<outputs_dir>/<run_name>_<timestamp>/<run_name>_samples`,
containing `"<species + reconstructed input>": [generated sequences, ...]`
entries appended per batch.

---

## Repository layout

```
configs/
  train/            pretraining & finetuning configs (incl. tokeniser and
                    rebalancing sweeps)
  test/             sampling configs, one per paper experiment
datasets/
  sample/           small example CSVs + processed/numbered parquet examples
  vocab/            SentencePiece models and vocabularies
scripts/
  build_class_index.py   per-species index construction for rebalanced sampling
  train.py               pretraining and finetuning entry point
  sample.py              generation entry point
  *.sh                   SLURM wrappers
  ab_numbering/          IMGT numbering / positional alignment utilities
src/
  configs.py             Pydantic config schema
  constants.py           amino-acid vocabulary and special tokens
  trainer.py             main training loop (accelerate, W&B, checkpointing)
  sampler.py             generation + biological metric computation
  dataset/
    dataset.py           finetuning dataset (CDR → FR)
    dataset_seq_2_seq.py pretraining dataset (span corruption)
    tokenizer.py, bpe_tokenizer.py, bpe_trainer.py
  models/
    DoggyT5Simple.py     the main encoder-decoder model
    decoders/            beam search implementations
  utils/
    DataCollatorForT5MLM.py       T5 span-corruption collator
    PrecomputedClassWeightedSampler.py, LargeWeightedRandomSampler.py
    generation_utils.py, validation_utils.py, metric_utils.py
    common_utils.py, model_utils.py
```

---

## Data availability

- **OAS** (human, mouse, rat, rhesus): https://opig.stats.ox.ac.uk/webapps/oas/
- **COGNANO VHHCorpus-2M** (alpaca): https://cognanous.com/datasets/vhh-corpus
- **Canine data and pretrained model**: https://zenodo.org/records/22082403

Preprocessed versions of the OAS and COGNANO data are available on request.
Alpaca data requires an extra step: amino-acid sequences are back-translated
into mRNA using a high-expression *E. coli* codon frequency table.

---

## Citation


```bibtex
@article {Grabarczyk2026.03.16.712018,
	author = {Grabarczyk, Dominik and Kocikowski, Miko{\l}aj and Parys, Maciej and Cohen, Shay B. and Alfaro, Javier Antonio},
	title = {SpeciefAI: Multi-species mRNA-level Antibody Framework Generation using Transformers},
	elocation-id = {2026.03.16.712018},
	year = {2026},
	doi = {10.64898/2026.03.16.712018},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2026/03/18/2026.03.16.712018},
	eprint = {https://www.biorxiv.org/content/early/2026/03/18/2026.03.16.712018.full.pdf},
	journal = {bioRxiv}
}
```
