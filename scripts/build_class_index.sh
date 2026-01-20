#!/bin/sh
#SBATCH --job-name=doggify_rna
#SBATCH --output=logs/train_rna_%j.out
#SBATCH --time=23:59:59
#SBATCH --gpus=1

echo "Job running on ${SLURM_JOB_NODELIST}"

dt=$(date '+%d/%m/%Y %H:%M:%S')
echo "Job started: $dt"

module purge
module load brics/default
source ~/miniforge3/bin/activate

# Activate your conda environment
# Define the path to your existing Conda environment (modify as appropriate)
CONDA_ENV_NAME=spike_rna_phase_2
# CONDA_ENV_PATH="/bask/projects/j/jlxi8926-auto-sum/dgrabarczyk/envs/${CONDA_ENV_NAME}"
echo "Activating conda environment: ${CONDA_ENV_NAME}"
conda activate ${CONDA_ENV_NAME}

module load cuda/12.2
module load cudatoolkit

echo "Setting up Wandb API key"
key=`cat scripts/wandb_key`
export WANDB_API_KEY=$key

# echo "setting huggingface cache dir"
export HF_DATASETS_CACHE="/projects/u5cj/dominik/doggifai_2/tmp"

echo "Running experiment"
echo "Config: $1"
# limit of 12 GB GPU is hidden 256 and batch size 256
python scripts/build_class_index.py --config_filepath configs/train/rebalance_experiment_025_medium_ft_remote_6mer.yaml --output_class_indices_file_path /projects/public/u5cj/dominik/dominik/oas/data_final/frequencies/pretrain_oas_canine_alpaca_train_indices --output_class_counts_file_path /projects/public/u5cj/dominik/dominik/oas/data_final/frequencies/pretrain_oas_canine_alpaca_train_freqs --chunk_size 10000000
echo ""
echo "============"
echo "job finished successfully"
dt=$(date '+%d/%m/%Y %H:%M:%S')
echo "Job finished: $dt"
