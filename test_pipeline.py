"""
Test script for the pipeline executor.
"""
import numpy as np
import json
from src.pipeline_executor import PipelineExecutor


def test_basic_pipeline():
    """Test basic pipeline execution."""
    print("=" * 80)
    print("TESTING: Basic Pipeline Execution")
    print("=" * 80)
    print()
    
    try:
        executor = PipelineExecutor(
            model_path="dqn_model_20260502_182413.pt",
            model_info_path="model_info.json",
            action_mapping_path="action_mapping.json",
            fases_acciones_path="fases_acciones.json",
            device="cpu"
        )
        print("✓ Pipeline executor initialized successfully\n")
        
        # Test with zeros vector
        print("Running pipeline with zeros vector...")
        results = executor.run_pipeline(task_type="clasificacion")
        
        print(f"✓ Pipeline executed successfully")
        print(f"✓ Generated {len(results)} phase results\n")
        
        # Print results
        print("Results:")
        print("-" * 80)
        for i, result in enumerate(results, 1):
            print(f"\nPhase {result['fase']}: {result['nombre']}")
            print(f"  Action #: {result['accion']['numero']}")
            print(f"  Name:    {result['accion']['nombre']}")
            print(f"  Dimension: {result['accion']['dimension']}")
        
        # Save test results
        with open("data/results/test_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print("\n" + "=" * 80)
        print("✓ Test completed successfully")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_phase_masks():
    """Test phase mask generation."""
    print("\n" + "=" * 80)
    print("TESTING: Phase Mask Generation")
    print("=" * 80)
    print()
    
    try:
        from src.phase_mask_generator import PhaseMaskGenerator
        
        mask_gen = PhaseMaskGenerator("action_mapping.json")
        print("✓ Phase mask generator initialized successfully\n")
        
        # Print mask info for first 3 phases
        for phase in range(1, 4):
            mask = mask_gen.get_phase_mask(phase)
            print(f"Phase {phase}: {len(mask)} valid actions")
            print(f"  Neuron indices: {sorted(list(mask))[:5]}... (showing first 5)")
        
        print("\n" + "=" * 80)
        print("✓ Mask generation test completed successfully")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_loading():
    """Test model loading and inference."""
    print("\n" + "=" * 80)
    print("TESTING: Model Loading and Inference")
    print("=" * 80)
    print()
    
    try:
        from src.neural_network import ModelLoader
        
        loader = ModelLoader(
            model_path="dqn_model_20260502_182413.pt",
            model_info_path="model_info.json",
            device="cpu"
        )
        print("✓ Model loaded successfully\n")
        
        # Test inference
        input_vector = np.zeros(280)
        probs, argmax = loader.predict(input_vector)
        
        print(f"✓ Inference completed successfully")
        print(f"  Output shape: {probs.shape}")
        print(f"  Argmax neuron: {argmax}")
        print(f"  Top 5 probabilities:")
        
        top_indices = np.argsort(probs)[-5:][::-1]
        for idx in top_indices:
            print(f"    Neuron {idx}: {probs[idx]:.6f}")
        
        print("\n" + "=" * 80)
        print("✓ Model loading test completed successfully")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "DQN PIPELINE TEST SUITE" + " " * 35 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    results = []
    
    # Run tests
    results.append(("Model Loading", test_model_loading()))
    results.append(("Phase Masks", test_phase_masks()))
    results.append(("Basic Pipeline", test_basic_pipeline()))
    
    # Summary
    print("\n")
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:.<50} {status}")
    
    all_passed = all(passed for _, passed in results)
    
    print("=" * 80)
    if all_passed:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 80)
