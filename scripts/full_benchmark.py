#!/usr/bin/env python3
"""
CoralTPU-Reborn Comprehensive Benchmark Suite
Tests all major capabilities with performance metrics
"""

import time
import numpy as np
import json
import pathlib
from datetime import datetime
from statistics import mean, median, stdev

from coral.device import EdgeTPU
from coral.executable import load_edgetpu_tflite
from coral.runtime import Model

class CoralBenchmark:
    def __init__(self):
        self.tpu = EdgeTPU()
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'benchmarks': []
        }
    
    def benchmark_classification(self, model_path: str, name: str):
        """Benchmark image classification"""
        print(f"\n=== Classification Benchmark: {name} ===")
        
        execs = load_edgetpu_tflite(model_path)
        model = Model(self.tpu, execs)
        
        # Get input size from hints
        exe = execs[0]
        input_size = None
        for hint in exe.hints:
            if hint.kind == 'dma' and hint.direction == 'INFEED' and hint.desc == 'INPUT':
                input_size = hint.size
                break
        
        if input_size is None:
            print("Could not determine input size")
            return
        
        # Create dummy input
        dummy = np.random.randint(0, 256, size=input_size).astype(np.uint8)
        
        # Warmup
        print("Warming up (10 iterations)...")
        for _ in range(10):
            model(dummy)
        
        # Benchmark
        print(f"Running benchmark (100 iterations)...")
        times = []
        for i in range(100):
            start = time.perf_counter()
            result = model(dummy)
            times.append(time.perf_counter() - start)
        
        # Calculate statistics
        stats = {
            'name': name,
            'type': 'classification',
            'input_size': input_size,
            'iterations': len(times),
            'median_ms': median(times) * 1000,
            'mean_ms': mean(times) * 1000,
            'min_ms': min(times) * 1000,
            'max_ms': max(times) * 1000,
            'std_ms': stdev(times) * 1000,
            'fps': 1000 / (median(times) * 1000),
            'result_type': type(result).__name__
        }
        
        print(f"\nResults:")
        print(f"  Median: {stats['median_ms']:.2f} ms")
        print(f"  Mean:   {stats['mean_ms']:.2f} ms")
        print(f"  Min:    {stats['min_ms']:.2f} ms")
        print(f"  Max:    {stats['max_ms']:.2f} ms")
        print(f"  Std:    {stats['std_ms']:.2f} ms")
        print(f"  FPS:    {stats['fps']:.1f}")
        
        self.results['benchmarks'].append(stats)
        return stats
    
    def benchmark_detection(self, model_path: str, name: str):
        """Benchmark object detection"""
        print(f"\n=== Detection Benchmark: {name} ===")
        
        execs = load_edgetpu_tflite(model_path)
        model = Model(self.tpu, execs)
        
        # Get input size
        exe = execs[0]
        input_size = None
        for hint in exe.hints:
            if hint.kind == 'dma' and hint.direction == 'INFEED' and hint.desc == 'INPUT':
                input_size = hint.size
                break
        
        if input_size is None:
            print("Could not determine input size")
            return
        
        # Create dummy input
        dummy = np.random.randint(0, 256, size=input_size).astype(np.uint8)
        
        # Warmup
        print("Warming up (10 iterations)...")
        for _ in range(10):
            model(dummy)
        
        # Benchmark
        print(f"Running benchmark (50 iterations)...")
        times = []
        for i in range(50):
            start = time.perf_counter()
            result = model(dummy)
            times.append(time.perf_counter() - start)
        
        # Calculate statistics
        stats = {
            'name': name,
            'type': 'detection',
            'input_size': input_size,
            'iterations': len(times),
            'median_ms': median(times) * 1000,
            'mean_ms': mean(times) * 1000,
            'min_ms': min(times) * 1000,
            'max_ms': max(times) * 1000,
            'std_ms': stdev(times) * 1000,
            'fps': 1000 / (median(times) * 1000),
            'result_type': type(result).__name__
        }
        
        print(f"\nResults:")
        print(f"  Median: {stats['median_ms']:.2f} ms")
        print(f"  Mean:   {stats['mean_ms']:.2f} ms")
        print(f"  Min:    {stats['min_ms']:.2f} ms")
        print(f"  Max:    {stats['max_ms']:.2f} ms")
        print(f"  FPS:    {stats['fps']:.1f}")
        
        self.results['benchmarks'].append(stats)
        return stats
    
    def benchmark_llm(self, model_name: str):
        """Benchmark LLM inference"""
        print(f"\n=== LLM Benchmark: {model_name} ===")
        
        try:
            from llm_reborn import LLM
            
            llm = LLM(model_name)
            
            # Warmup
            print("Warming up...")
            llm.generate("Test", max_tokens=10)
            
            # Benchmark
            print("Running benchmark...")
            prompt = "The quick brown fox jumps over the lazy dog. "
            start = time.perf_counter()
            result = llm.generate(prompt, max_tokens=100)
            elapsed = time.perf_counter() - start
            
            tokens_per_sec = len(result) / elapsed
            
            stats = {
                'name': model_name,
                'type': 'llm',
                'prompt_length': len(prompt),
                'response_length': len(result),
                'elapsed_s': elapsed,
                'tokens_per_second': tokens_per_sec
            }
            
            print(f"\nResults:")
            print(f"  Prompt tokens: {len(prompt.split())}")
            print(f"  Response tokens: {len(result.split())}")
            print(f"  Time: {elapsed:.2f} s")
            print(f"  Tokens/sec: {tokens_per_sec:.1f}")
            
            self.results['benchmarks'].append(stats)
            return stats
            
        except Exception as e:
            print(f"LLM benchmark failed: {e}")
            return None
    
    def save_results(self, filename: str = "benchmark_results.json"):
        """Save benchmark results to JSON"""
        output_path = pathlib.Path(filename)
        
        # Add summary
        total = len(self.results['benchmarks'])
        self.results['summary'] = {
            'total_benchmarks': total,
            'classification_count': sum(1 for b in self.results['benchmarks'] if b['type'] == 'classification'),
            'detection_count': sum(1 for b in self.results['benchmarks'] if b['type'] == 'detection'),
            'llm_count': sum(1 for b in self.results['benchmarks'] if b['type'] == 'llm'),
        }
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nResults saved to {output_path}")
        return output_path

def main():
    print("="*60)
    print("CoralTPU-Reborn Comprehensive Benchmark Suite")
    print("="*60)
    
    bench = CoralBenchmark()
    
    # Classification models
    models_dir = pathlib.Path("tinycoral/models/test_data")
    
    classification_models = [
        (models_dir / "mobilenet_v2_1.0_224_quant_edgetpu.tflite", "MobileNet V2 1.0 224"),
    ]
    
    for model_path, name in classification_models:
        if model_path.exists():
            bench.benchmark_classification(str(model_path), name)
        else:
            print(f"Model not found: {model_path}")
    
    # Detection models
    detection_models = [
        (models_dir / "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "SSD MobileNet V2 COCO"),
    ]
    
    for model_path, name in detection_models:
        if model_path.exists():
            bench.benchmark_detection(str(model_path), name)
        else:
            print(f"Model not found: {model_path}")
    
    # LLM models
    llm_models = ["fr-base-16k"]
    
    for model_name in llm_models:
        bench.benchmark_llm(model_name)
    
    # Save results
    bench.save_results()
    
    # Print summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    
    for benchmark in bench.results['benchmarks']:
        if benchmark['type'] == 'classification':
            print(f"\n{benchmark['name']} (Classification):")
            print(f"  Median: {benchmark['median_ms']:.2f} ms")
            print(f"  FPS: {benchmark['fps']:.1f}")
        elif benchmark['type'] == 'detection':
            print(f"\n{benchmark['name']} (Detection):")
            print(f"  Median: {benchmark['median_ms']:.2f} ms")
            print(f"  FPS: {benchmark['fps']:.1f}")
        elif benchmark['type'] == 'llm':
            print(f"\n{benchmark['name']} (LLM):")
            print(f"  Tokens/sec: {benchmark['tokens_per_second']:.1f}")

if __name__ == "__main__":
    main()
