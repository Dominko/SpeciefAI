
# DoggyAI
## Introduction
This repository contains the code from the project SpeciefAI: Multi-species mRNA-level Antibody Framework Generation using Transformers.

## Getting started
Intall the conda env using the provided env.yml

There are three main scripts used to run the project.
Firstly, the scripts/build_class_index.py is used to compute the class index files for the dataset.
It takes the following arguments:

> --config_filepath
Which should point to the intended pretraining/finetuning config file
> 
> --output_class_indices_file_path
Which should point to the intended output path of the folder containing the indices and metadata
> 
> --output_class_counts_file_path
Which should point to the intended output path of the counts
> 
> --chunk_size
Which defines how often checkpoints should be made while processing the index files (useful for big datasets)


Secondly, the scripts/train.py is used to train the model (both pretraining and finetuning).
It should be ran using the accelerate command (see scripts/train.sh for example)
It takes the following arguments:

> --config_filepath 
> Which should point to the intended pretraining/finetuning config file
> 
> --log_to_wandb
> Flag specifying whether to log outputs to Weights and Biases
> 
> --num_workers
> Integer specifying how many workers to use when preprocessing the data

Lastly, the scripts/sample.py is used to sample using a trained model.
It takes the following arguments:
> --config_filepath
> Which should point to the intended sampling config file

Sample configs have been provided for the user's convenience.

## Project Structure
The project contains the following folders

### Configs
This folder contains the scripts used for training and sampling (in the test subfolder)

### Datasets
This folder contains sample data in the sample subfolder. Vocabulary files for the tokenizers in the vocab folder.

### Scripts
This contains the main scripts used to run the project, as well as sample slurm scripts

### Src
This folder contains the python code of the model.
