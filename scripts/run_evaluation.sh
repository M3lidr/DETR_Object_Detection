#!/bin/bash
#SBATCH --job-name=detr_eval
#SBATCH --account=csci_ua_0480_042-2025fa
#SBATCH --partition=g2-standard-12
#SBATCH --output=outputs/logs/eval_%j.out
#SBATCH --error=outputs/logs/eval_%j.err
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --export=ALL

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"

# Create output directories
mkdir -p /scratch/ma7752/CV_Assignment3/outputs/logs
mkdir -p /scratch/ma7752/CV_Assignment3/outputs/visualizations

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

# Run evaluation - modify checkpoint path as needed
python -m src.evaluate --checkpoint outputs/checkpoints/final_model_all.pth
"

echo "Evaluation complete!"
echo "End time: $(date)"