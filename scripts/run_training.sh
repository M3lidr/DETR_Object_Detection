#!/bin/bash
#SBATCH --job-name=detr_train
#SBATCH --partition=rtx8000
#SBATCH --output=outputs/logs/train_%j.out
#SBATCH --error=outputs/logs/train_%j.err
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB

# RTX 8000 GPU version - Most available partition on Greene

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Partition: rtx8000"
echo "Start time: $(date)"

# Create output directories
mkdir -p /scratch/ma7752/CV_Assignment3/outputs/logs
mkdir -p /scratch/ma7752/CV_Assignment3/outputs/checkpoints

# Run in Singularity container
singularity exec --nv \
  --bind /scratch \
  --overlay /scratch/ma7752/overlay-25GB-500K.ext3:ro \
  /scratch/ma7752/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif \
  /bin/bash -c "
source /ext3/env.sh
conda activate computer_vision
cd /scratch/ma7752/CV_Assignment3

# Set data path
export VIRAT_DATA_DIR=/scratch/ma7752/cv_data_hw2/data

# Run training
python -m src.train
"

echo "Training complete!"
echo "End time: $(date)"