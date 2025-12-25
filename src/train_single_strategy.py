"""
Training script that accepts strategy from environment variable.
This allows running different strategies without editing config.py
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.train import main

if __name__ == '__main__':
    # Override strategy from environment variable if set
    strategy = os.environ.get('FINETUNING_STRATEGY', Config.FINETUNING_STRATEGY)
    
    # Temporarily override config
    original_strategy = Config.FINETUNING_STRATEGY
    Config.FINETUNING_STRATEGY = strategy
    
    print(f"\n{'='*60}")
    print(f"Training with strategy: {strategy}")
    print(f"{'='*60}\n")
    
    # Run training
    main()
    
    # Restore original
    Config.FINETUNING_STRATEGY = original_strategy
