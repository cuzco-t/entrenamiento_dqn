"""
Main entry point for the action selection pipeline.
"""
import json
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path

from src.pipeline_executor import PipelineExecutor


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="DQN-based action selection pipeline"
    )
    parser.add_argument(
        "--task-type",
        type=str,
        default="clasificacion",
        choices=["clasificacion", "regresion", "clustering"],
        help="Type of ML task"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run on"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize paths
    model_path = "dqn_model_20260502_182413.pt"
    model_info_path = "model_info.json"
    action_mapping_path = "action_mapping.json"
    fases_acciones_path = "fases_acciones.json"
    
    print("=" * 80)
    print("DQN PIPELINE EXECUTOR")
    print("=" * 80)
    print(f"Task Type: {args.task_type}")
    print(f"Device: {args.device}")
    print(f"Random Seed: {args.seed}")
    print()
    
    # Initialize executor
    print("Initializing pipeline executor...")
    executor = PipelineExecutor(
        model_path=model_path,
        model_info_path=model_info_path,
        action_mapping_path=action_mapping_path,
        fases_acciones_path=fases_acciones_path,
        device=args.device
    )
    print("✓ Pipeline executor initialized successfully\n")
    
    # Run pipeline
    print("Running pipeline...")
    print("-" * 80)
    results = executor.run_pipeline(task_type=args.task_type)
    print("-" * 80)
    print()
    
    # Display results
    print("SELECTED ACTIONS:")
    print("=" * 80)
    for i, result in enumerate(results, 1):
        print(f"\nPhase {result['fase']}: {result['nombre']}")
        action = result['accion']
        print(f"  Action #: {action['numero']}")
        print(f"  Name:    {action['nombre'] if action['nombre'] else 'None'}")
        print(f"  Dimension: {action['dimension']}")
    
    print("\n" + "=" * 80)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_path / f"pipeline_results_{args.task_type}_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total phases executed: {len(results)}")
    print(f"Task type: {args.task_type}")
    print(f"Timestamp: {timestamp}")
    
    return results


if __name__ == "__main__":
    main()
