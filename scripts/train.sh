#!/bin/sh
#SBATCH --job-name=doggify_rna
#SBATCH --output=logs/train_rna_%j.out
#SBATCH --time=23:59:59
#SBATCH --gpus=2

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
accelerate launch --num_processes=2 --num_machines=1 --mixed_precision="bf16" --dynamo_backend="no" scripts/train.py --config_filepath=$1 --log_to_wandb --num_workers=100 
echo ""
echo "============"
echo "job finished successfully"
dt=$(date '+%d/%m/%Y %H:%M:%S')
echo "Job finished: $dt"
