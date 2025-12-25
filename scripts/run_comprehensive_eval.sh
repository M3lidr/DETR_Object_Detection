#!/bin/bash
#SBATCH --job-name=eval_comprehensive
#SBATCH --output=outputs/logs/evaluate_comprehensive_%j.out
#SBATCH --error=outputs/logs/evaluate_comprehensive_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=a100

# Print info
echo "Start: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"
echo ""
echo "This will run comprehensive evaluation of all strategies:"
echo "  - All 4 fine-tuning strategies"
echo "  - Multiple score thresholds (0.2, 0.3, 0.5)"
echo "  - With and without NMS"
echo "  - 50 visualizations per experiment"
echo ""

# Navigate to project directory
cd /scratch/ma7752/CV_Assignment3

# Run in Singularity container with overlay
singularity exec --nv \
    --overlay /scratch/ma7752/overlay-25GB-500K.ext3:ro \
    /scratch/work/public/singularity/cuda11.8.86-cudnn8.7-devel-ubuntu22.04.2.sif \
    /bin/bash -c "
source /ext3/env.sh
conda activate computer_vision
nvidia-smi
echo ''
python src/evaluate_all_comprehensive.py
"

echo ""
echo "End: $(date)"
echo ""
echo "Check outputs:"
echo "  - outputs/master_report.json"
echo "  - outputs/EXPERIMENT_SUMMARY.md"
echo "  - outputs/eval_*/predictions/"
