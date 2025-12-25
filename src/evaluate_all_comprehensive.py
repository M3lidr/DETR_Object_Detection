"""
Comprehensive evaluation of all fine-tuning strategies with detailed reporting.
Generates visualizations and updates a master report file.
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
import random

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import evaluate
from src.config import Config

def create_experiment_report(experiment_name, config_params, results, output_dir):
    """Create a detailed report for this experiment"""
    
    report = {
        "experiment_name": experiment_name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "configuration": config_params,
        "results": results,
        "visualizations_path": f"{output_dir}/predictions"
    }
    
    return report

def append_to_master_report(report, master_report_path="outputs/master_report.json"):
    """Append experiment results to master report file"""
    
    # Load existing report or create new
    if os.path.exists(master_report_path):
        with open(master_report_path, 'r') as f:
            master_report = json.load(f)
    else:
        master_report = {
            "project": "Moved Object Detection with DETR",
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "experiments": []
        }
    
    # Append new experiment
    master_report["experiments"].append(report)
    master_report["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Save updated report
    os.makedirs(os.path.dirname(master_report_path) if os.path.dirname(master_report_path) else ".", exist_ok=True)
    with open(master_report_path, 'w') as f:
        json.dump(master_report, f, indent=2)
    
    print(f"\n✓ Updated master report: {master_report_path}")

def generate_markdown_summary(master_report_path="outputs/master_report.json", 
                              output_md="outputs/EXPERIMENT_SUMMARY.md"):
    """Generate a human-readable markdown summary"""
    
    with open(master_report_path, 'r') as f:
        master_report = json.load(f)
    
    md = f"""# Moved Object Detection - Experiment Summary

**Project**: {master_report['project']}  
**Created**: {master_report['created']}  
**Last Updated**: {master_report['last_updated']}  
**Total Experiments**: {len(master_report['experiments'])}

---

## Experiment Results

"""
    
    for i, exp in enumerate(master_report['experiments'], 1):
        md += f"""### Experiment {i}: {exp['experiment_name']}

**Date**: {exp['timestamp']}

**Configuration**:
```
{json.dumps(exp['configuration'], indent=2)}
```

**Results**:
- **mAP@0.5**: {exp['results'].get('overall', {}).get('mAP_50', 0):.4f}
- **mAP@0.75**: {exp['results'].get('overall', {}).get('mAP_75', 0):.4f}
- **Precision**: {exp['results'].get('overall', {}).get('precision', 0):.4f}
- **Recall**: {exp['results'].get('overall', {}).get('recall', 0):.4f}
- **F1-Score**: {exp['results'].get('overall', {}).get('f1', 0):.4f}

**Per-Class Performance**:

| Class | Precision | Recall | F1 | AP@0.5 |
|-------|-----------|--------|-----|--------|
"""
        
        per_class = exp['results'].get('per_class', {})
        per_class_ap = exp['results'].get('per_class_ap', {})
        
        for class_name in Config.CLASS_NAMES:
            metrics = per_class.get(class_name, {})
            ap = per_class_ap.get(class_name, 0)
            md += f"| {class_name} | {metrics.get('precision', 0):.4f} | {metrics.get('recall', 0):.4f} | {metrics.get('f1', 0):.4f} | {ap:.4f} |\n"
        
        md += f"\n**Visualizations**: `{exp['visualizations_path']}`\n\n---\n\n"
    
    # Add comparison table
    md += """## Strategy Comparison

| Experiment | Strategy | mAP@0.5 | Precision | Recall | F1 | Score Threshold | NMS |
|------------|----------|---------|-----------|--------|-----|-----------------|-----|
"""
    
    for exp in master_report['experiments']:
        config = exp['configuration']
        results = exp['results'].get('overall', {})
        md += f"| {exp['experiment_name']} | {config.get('strategy', 'N/A')} | "
        md += f"{results.get('mAP_50', 0):.4f} | "
        md += f"{results.get('precision', 0):.4f} | "
        md += f"{results.get('recall', 0):.4f} | "
        md += f"{results.get('f1', 0):.4f} | "
        md += f"{config.get('score_threshold', 'N/A')} | "
        md += f"{config.get('nms_enabled', False)} |\n"
    
    md += "\n---\n\n*Generated automatically by evaluate_all_comprehensive.py*\n"
    
    with open(output_md, 'w') as f:
        f.write(md)
    
    print(f"✓ Generated markdown summary: {output_md}")

def evaluate_strategy(strategy, score_threshold, nms_enabled=True, num_vis=50):
    """Evaluate a single strategy and return results"""
    
    checkpoint_path = f'outputs/checkpoints/final_model_{strategy}.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"✗ Checkpoint not found: {checkpoint_path}")
        return None
    
    # Create output directory for this experiment
    nms_suffix = "_with_nms" if nms_enabled else "_no_nms"
    threshold_str = str(score_threshold).replace('.', '')
    output_dir = f'outputs/eval_{strategy}_thresh{threshold_str}{nms_suffix}'
    
    experiment_name = f"{strategy.upper()} (threshold={score_threshold}, NMS={nms_enabled})"
    
    print("\n" + "=" * 80)
    print(f"EVALUATING: {experiment_name}")
    print("=" * 80)
    
    # Store original NMS setting
    original_nms = Config.NMS_THRESHOLD
    if not nms_enabled:
        Config.NMS_THRESHOLD = 1.0  # Disable NMS by setting very high threshold
    
    # Select random indices for visualization
    # Assume test set size is available in Config.NUM_TEST_SAMPLES or similar
    num_test_samples = getattr(Config, 'NUM_TEST_SAMPLES', 50)
    if num_vis > num_test_samples:
        num_vis = num_test_samples
    random_indices = random.sample(range(num_test_samples), num_vis)

    # Run evaluation
    results = evaluate(
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        score_threshold=score_threshold,
        iou_threshold=0.5,
        num_vis=num_vis,
    )
    
    # Restore NMS setting
    Config.NMS_THRESHOLD = original_nms
    
    # Create experiment report
    config_params = {
        "strategy": strategy,
        "checkpoint": checkpoint_path,
        "score_threshold": score_threshold,
        "iou_threshold": 0.5,
        "nms_enabled": nms_enabled,
        "nms_threshold": Config.NMS_THRESHOLD if nms_enabled else None,
        "num_visualizations": num_vis,
        "num_epochs_trained": 50,
        "batch_size": Config.BATCH_SIZE,
        "learning_rate": Config.LEARNING_RATE
    }
    
    report = create_experiment_report(experiment_name, config_params, results, output_dir)
    
    return report

def main():
    print("=" * 80)
    print("COMPREHENSIVE EVALUATION OF ALL FINE-TUNING STRATEGIES")
    print("=" * 80)
    
    # Define experiments to run
    experiments = [
        # All strategies with threshold 0.5 (baseline)
        {'strategy': 'all', 'score_threshold': 0.5, 'nms_enabled': False},
        {'strategy': 'head_only', 'score_threshold': 0.5, 'nms_enabled': False},
        {'strategy': 'transformer', 'score_threshold': 0.5, 'nms_enabled': False},
        {'strategy': 'custom_layer', 'score_threshold': 0.5, 'nms_enabled': False},
        
        # Best strategy (all) with threshold 0.2 (no NMS)
        {'strategy': 'all', 'score_threshold': 0.2, 'nms_enabled': False},
        
        # Best strategy (all) with threshold 0.2 (with NMS)
        {'strategy': 'all', 'score_threshold': 0.2, 'nms_enabled': True},
        
        # Best strategy (all) with threshold 0.3 (with NMS) - balanced
        {'strategy': 'all', 'score_threshold': 0.3, 'nms_enabled': True},
    ]
    
    all_reports = []
    
    for exp in experiments:
        report = evaluate_strategy(
            strategy=exp['strategy'],
            score_threshold=exp['score_threshold'],
            nms_enabled=exp['nms_enabled'],
            num_vis=50
        )
        
        if report:
            all_reports.append(report)
            append_to_master_report(report)
    
    # Generate markdown summary
    generate_markdown_summary()
    
    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 80)
    print(f"Total experiments run: {len(all_reports)}")
    print("\nReports generated:")
    print("  - outputs/master_report.json (JSON format)")
    print("  - outputs/EXPERIMENT_SUMMARY.md (Markdown format)")
    print("\nVisualization directories created for each experiment in outputs/")
    print("=" * 80)

if __name__ == '__main__':
    main()




