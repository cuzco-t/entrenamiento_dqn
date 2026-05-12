"""
Example script showing how to use the DQN Pipeline programmatically.
"""
import json
import numpy as np
from src.pipeline_executor import PipelineExecutor


def example_1_basic_execution():
    """Example 1: Basic pipeline execution."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Basic Pipeline Execution")
    print("=" * 80)
    
    executor = PipelineExecutor(
        model_path="dqn_model_20260502_182413.pt",
        model_info_path="model_info.json",
        action_mapping_path="action_mapping.json",
        fases_acciones_path="fases_acciones.json",
        device="cpu"
    )
    
    # Run pipeline with default (zeros) input vector
    results = executor.run_pipeline(task_type="clasificacion")
    
    print(f"\nGenerated {len(results)} phases of actions")
    print("\nFirst 3 phases:")
    for result in results[:3]:
        print(f"  Phase {result['fase']}: {result['nombre']}")
        print(f"    Action: {result['accion']['nombre']} (dimension {result['accion']['dimension']})")


def example_2_custom_input():
    """Example 2: Pipeline execution with custom input vector."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Custom Input Vector")
    print("=" * 80)
    
    executor = PipelineExecutor(
        model_path="dqn_model_20260502_182413.pt",
        model_info_path="model_info.json",
        action_mapping_path="action_mapping.json",
        fases_acciones_path="fases_acciones.json",
        device="cpu"
    )
    
    # Create custom input vector
    custom_input = np.random.randn(280)
    
    print(f"\nUsing custom input vector with random values")
    print(f"Input shape: {custom_input.shape}")
    print(f"Input range: [{custom_input.min():.2f}, {custom_input.max():.2f}]")
    
    results = executor.run_pipeline(task_type="regresion", initial_input=custom_input)
    
    print(f"\nGenerated {len(results)} phases")
    print(f"Task type: regresion")


def example_3_save_results():
    """Example 3: Save pipeline results to JSON."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Save Pipeline Results")
    print("=" * 80)
    
    executor = PipelineExecutor(
        model_path="dqn_model_20260502_182413.pt",
        model_info_path="model_info.json",
        action_mapping_path="action_mapping.json",
        fases_acciones_path="fases_acciones.json",
        device="cpu"
    )
    
    results = executor.run_pipeline(task_type="clustering")
    
    # Save to JSON
    output_file = "data/results/example_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {output_file}")
    
    # Display summary
    print("\nPipeline Summary:")
    for result in results:
        print(f"  Phase {result['fase']:2d}: {result['nombre']:40s} -> "
              f"{result['accion']['nombre']:30s} (dim {result['accion']['dimension']})")


def example_4_analyze_results():
    """Example 4: Analyze pipeline results."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Analyze Pipeline Results")
    print("=" * 80)
    
    executor = PipelineExecutor(
        model_path="dqn_model_20260502_182413.pt",
        model_info_path="model_info.json",
        action_mapping_path="action_mapping.json",
        fases_acciones_path="fases_acciones.json",
        device="cpu"
    )
    
    results = executor.run_pipeline(task_type="clasificacion")
    
    # Analyze results
    print("\nPipeline Analysis:")
    
    # Count actions with None names
    none_count = sum(1 for r in results if r['accion']['nombre'] is None)
    print(f"  Actions with None name: {none_count}")
    
    # Get dimensions used
    dimensions = [r['accion']['dimension'] for r in results if r['accion']['dimension'] is not None]
    print(f"  Dimensions used: {sorted(dimensions)}")
    
    # Get phase names
    phases = [r['nombre'] for r in results]
    print(f"  Phases executed:")
    for i, phase_name in enumerate(phases, 1):
        print(f"    {i:2d}. {phase_name}")


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "DQN PIPELINE USAGE EXAMPLES" + " " * 32 + "║")
    print("╚" + "=" * 78 + "╝")
    
    try:
        example_1_basic_execution()
        example_2_custom_input()
        example_3_save_results()
        example_4_analyze_results()
        
        print("\n" + "=" * 80)
        print("✓ ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
