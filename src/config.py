'''
Store all hyperparameters (learning rate, batch size, epochs)
File paths (data directory, output directory)
Model configuration settings
Makes it easy to run experiments with different settings
'''


import os

class Config:
    # Paths - use environment variable or fallback to ma7752's path
    DATA_BASE_DIR = os.environ.get(
        'VIRAT_DATA_DIR', 
        '/scratch/ma7752/cv_data_hw2/data'
    )
    ANNOTATION_DIR = 'data/matched_annotations'
    OUTPUT_DIR = 'outputs'
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    VIS_DIR = os.path.join(OUTPUT_DIR, 'visualizations')
    
    # Model
    MODEL_NAME = 'facebook/detr-resnet-50'
    NUM_CLASSES = 6  # person=1, car=2, vehicle=3, object=4, bike=5, unknown=0
    
    # Class names - STANDARDIZED across all files
    # Format: Unknown=0, Person=1, Car=2, Vehicle=3, Object=4, Bike=5
    CLASS_NAMES = ['Unknown', 'Person', 'Car', 'Vehicle', 'Object', 'Bike']
    
    # Training
    BATCH_SIZE = 4  # Small batch size for limited memory
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-5
    WEIGHT_DECAY = 1e-4
    
    # Data split
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.2
    RANDOM_SEED = 42
    
    # Image dimensions
    IMG_WIDTH = 1920
    IMG_HEIGHT = 1080
    
    # DETR specific
    DETR_INPUT_SIZE = 800  # DETR typically uses 800x800
    
    # Evaluation/Inference
    SCORE_THRESHOLD = 0.2    # Minimum confidence score for predictions
    IOU_THRESHOLD = 0.5      # IoU threshold for matching predictions to GT
    NMS_THRESHOLD = 0.3      # NMS IoU threshold - suppress boxes with >30% overlap
    
    # Fine-tuning strategy
    # Options: 'all', 'head_only', 'transformer', 'custom_layer'
    #   'all'          - Train all parameters
    #   'head_only'    - Only train classification + bbox heads
    #   'transformer'  - Train transformer + heads, freeze backbone
    #   'custom_layer' - Train our custom layer4 + heads
    FINETUNING_STRATEGY = 'head_only'