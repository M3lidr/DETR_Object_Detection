"""
Quick view of experiment summary
"""

import json
import os

def print_summary():
    report_path = "outputs/master_report.json"
    
    if not os.path.exists(report_path):
        print("No master report found yet. Run comprehensive evaluation first.")
        return
    
    with open(report_path, 'r') as f:
        report = json.load(f)
    
    print("=" * 80)
    print(f"EXPERIMENT SUMMARY")
    print("=" * 80)
    print(f"Total Experiments: {len(report['experiments'])}")
    print(f"Last Updated: {report['last_updated']}")
    print("\n")
    
    print(f"{'#':<3} {'Experiment':<40} {'mAP@0.5':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 80)
    
    for i, exp in enumerate(report['experiments'], 1):
        name = exp['experiment_name'][:38]
        results = exp['results'].get('overall', {})
        print(f"{i:<3} {name:<40} "
              f"{results.get('mAP_50', 0):<10.4f} "
              f"{results.get('precision', 0):<10.4f} "
              f"{results.get('recall', 0):<10.4f} "
              f"{results.get('f1', 0):<10.4f}")
    
    print("\n")
    print("For detailed report, see: outputs/EXPERIMENT_SUMMARY.md")
    print("=" * 80)

if __name__ == '__main__':
    print_summary()
