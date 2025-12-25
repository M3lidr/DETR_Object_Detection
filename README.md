# Assignment 3 - Moved Object Detection Using DETR

## Overview
This project implements an end-to-end DETR (Detection Transformer) pipeline to detect objects that have moved between two frames of surveillance footage from the VIRAT dataset.

## Architecture
The implementation uses **Option 1** from the assignment requirements:
- Pretrained DETR-ResNet50 backbone from HuggingFace
- ResNet processes both images through layer1-3 (frozen)
- Custom `FeatureDifferenceLayer` replaces layer4
- Computes feature difference: `feat2 - feat1`
- Projects difference to 2048 channels
- DETR transformer and heads process the difference for object detection

### Key Features
- Detects objects with IoU = 0 (completely moved)
- Detects objects with IoU > 0 but different classes (class changed)
- **Does not** detect objects with IoU > 0 and same class (per professor's clarification)

## Project Structure
```
CV_Assignment3/
├── data/
│   ├── matched_annotations/        # Ground truth annotation files
│   ├── train_files.txt             # Training split (80%)
│   └── test_files.txt              # Test split (20%)
├── outputs/
│   ├── checkpoints/                # Saved model checkpoints
│   ├── logs/                       # Training logs
│   └── visualizations/             # Prediction visualizations
├── src/
│   ├── config.py                   # Configuration and hyperparameters
│   ├── model.py                    # DETR model with custom layer4
│   ├── dataloader.py               # Dataset class for image pairs
│   ├── train.py                    # Training loop
│   ├── evaluate.py                 # Evaluation metrics and visualization
│   └── utils.py                    # Helper functions (train/test split)
|   |── evaluate_all_comprehensive.py # Comprehensive evaluation and reporting
├── scripts/
│   ├── run_training.sh             # SLURM script for training (V100/T4)
│   ├── run_training_a100.sh        # SLURM script for training (A100)
│   ├── run_training_v100.sh        # SLURM script for training (V100)
│   ├── run_training_t4.sh          # SLURM script for training (T4)
│   ├── run_comprehensive_eval.sh   # SLURM script for evaluation 
│   └── data_ground_truth_labeller.py  # Annotation generator (run first)
├── tests/
│   ├── conftest.py                 # Pytest fixtures
│   └── test_real_data.py           # Tests with real VIRAT data
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Setup Instructions

### 1. Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/WSL)
source venv/bin/activate

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Configuration
Set the path to your VIRAT dataset:

**Option A: Environment Variable (Recommended)**
```bash
# Linux/WSL
export VIRAT_DATA_DIR=/path/to/cv_data_hw2/data

# Windows PowerShell
$env:VIRAT_DATA_DIR="C:\path\to\cv_data_hw2\data"
```

**Option B: Edit config.py**
Modify `DATA_BASE_DIR` in `src/config.py` to your data path.

### 2b. Generate Matched Annotations
Run the annotation generator to create ground truth files:
```bash
python scripts/data_ground_truth_labeller.py
```
This will populate `data/matched_annotations/` with annotation files for all image pairs.

### 3. Create Train/Test Split
Before training, create the 80-20 train/test split:
```bash
python -c "from src.utils import create_train_test_split, save_split_files; train, test = create_train_test_split('data/matched_annotations'); save_split_files(train, test)"
```

This creates:
- `data/train_files.txt` - 80% of annotations for training
- `data/test_files.txt` - 20% of annotations for testing

## Usage

### Training


**Cluster Training (NYU Greene with SLURM)**
```bash
sbatch scripts/run_training.sh 
```

For A100 GPU nodes:
```bash
sbatch scripts/run_training_a100.sh
```

**Configuration**
Edit `src/config.py` to adjust:
- `NUM_EPOCHS` - Number of training epochs (default: 50)
- `BATCH_SIZE` - Batch size (default: 4)
- `LEARNING_RATE` - Learning rate (default: 1e-5)
- `FINETUNING_STRATEGY` - Fine-tuning method (see below)

### Fine-tuning Strategies
The code supports 4 fine-tuning methods (set via `Config.FINETUNING_STRATEGY`):

1. **`'all'`** (default) - Train all parameters
   - Trains: Custom layer4 + Transformer + Classification/BBox heads
   - Frozen: ResNet backbone (stem, layer1-3)

2. **`'head_only'`** - Only train classification and bounding box heads
   - Trains: Classification head + BBox predictor
   - Frozen: Everything else

3. **`'transformer'`** - Train transformer + heads
   - Trains: Transformer blocks + Classification/BBox heads
   - Frozen: Entire ResNet backbone (including custom layer4)

4. **`'custom_layer'`** - Train custom layer4 + heads
   - Trains: Custom layer4 + Classification/BBox heads
   - Frozen: Transformer + ResNet backbone

### Evaluation

**Basic Evaluation**
```bash
python -m src.evaluate --checkpoint outputs/checkpoints/final_model_all.pth
```

**Advanced Options**
```bash
python -m src.evaluate \
    --checkpoint outputs/checkpoints/checkpoint_epoch_50.pth \
    --output_dir outputs/results \
    --score_threshold 0.5 \
    --iou_threshold 0.5 \
    --num_vis 20
```

Or run comprehensive evaluation and reporting:
```bash
python scripts/evaluate_all_comprehensive.py
```

**Arguments:**
- `--checkpoint` - Path to trained model checkpoint (required)
- `--output_dir` - Output directory for results (default: outputs/visualizations)
- `--score_threshold` - Minimum confidence score (default: 0.5)
- `--iou_threshold` - IoU threshold for matching (default: 0.5)
- `--num_vis` - Number of visualizations to generate (default: 10)

**Outputs:**
- `evaluation_results.json` - Precision, recall, F1, mAP metrics
- `predictions/` - Visualization images with GT and predictions

**EXPERIMENT_SUMMARY.md** and **master_report.json** are generated for comprehensive experiment tracking.
# DETR_Object_Detection
