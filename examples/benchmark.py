# Performance Benchmarking Tool for Coral TPU
# Comprehensive benchmarking of classification and detection performance
import argparse
import pathlib
import sys
import time
import json
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr
from coral import model_files

def benchmark_classification(model_path, labels_path, image_paths, clock="max", iterations=10):
    """Benchmark classification performance"""
    results = {
        'model': str(model_path),
        'clock': clock,
        'iterations': iterations,
        'images_tested': len(image_paths),
        'classifications': []
    }
    
    with cr.Classifier(model_path, clock) as clf:
        # Warmup
        warmup_image = cr.load_image(image_paths[0], clf.shape[:2])
        for _ in range(5):
            clf.classify(warmup_image, 1)
        
        # Benchmark each image
        for img_path in image_paths:
            image = cr.load_image(img_path, clf.shape[:2])
            
            times = []
            for i in range(iterations):
                st = time.perf_counter()
                best = clf.classify(image)
                ms = (time.perf_counter() - st) * 1e3
                times.append(ms)
            
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            results['classifications'].append({
                'image': str(img_path),
                'avg_ms': avg_time,
                'min_ms': min_time,
                'max_ms': max_time,
                'std_dev': (sum((t - avg_time)**2 for t in times) / len(times))**0.5
            })
    
    return results

def benchmark_detection(model_path, labels_path, image_paths, clock="max", iterations=10):
    """Benchmark detection performance"""
    results = {
        'model': str(model_path),
        'clock': clock,
        'iterations': iterations,
        'images_tested': len(image_paths),
        'detections': []
    }
    
    with cr.Detector(model_path, clock) as det:
        # Warmup
        warmup_image = cr.load_image(image_paths[0], det.shape[:2])
        for _ in range(5):
            det.detect(warmup_image)
        
        # Benchmark each image
        for img_path in image_paths:
            image = cr.load_image(img_path, det.shape[:2])
            
            times = []
            object_counts = []
            for i in range(iterations):
                st = time.perf_counter()
                detections = det.detect(image)
                ms = (time.perf_counter() - st) * 1e3
                times.append(ms)
                object_counts.append(len(detections))
            
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            avg_objects = sum(object_counts) / len(object_counts)
            
            results['detections'].append({
                'image': str(img_path),
                'avg_ms': avg_time,
                'min_ms': min_time,
                'max_ms': max_time,
                'std_dev': (sum((t - avg_time)**2 for t in times) / len(times))**0.5,
                'avg_objects_detected': avg_objects
            })
    
    return results

def main():
    ap = argparse.ArgumentParser(description="Coral TPU Performance Benchmarking")
    ap.add_argument("--mode", choices=["classify", "detect"], required=True, help="Benchmark mode")
    ap.add_argument("--model", required=True, help="Model path")
    ap.add_argument("--labels", required=True, help="Labels file path")
    ap.add_argument("--images", nargs="+", required=True, help="Test images")
    ap.add_argument("--clock", default="max", choices=("high", "max"), help="Clock speed")
    ap.add_argument("--iterations", type=int, default=10, help="Iterations per image")
    ap.add_argument("--output", help="Output JSON file")
    a = ap.parse_args()
    
    # Resolve paths
    try:
        model_path = model_files.vision_path(a.model) if a.model in model_files.VISION else pathlib.Path(a.model)
        labels_path = model_files.vision_path(a.labels) if a.labels in model_files.VISION else pathlib.Path(a.labels)
    except FileNotFoundError as e:
        sys.exit(str(e))
    
    print(f"Starting {a.mode} benchmark...")
    print(f"Model: {model_path.name}")
    print(f"Clock: {a.clock}")
    print(f"Iterations: {a.iterations}")
    print("-" * 50)
    
    if a.mode == "classify":
        results = benchmark_classification(model_path, labels_path, a.images, a.clock, a.iterations)
    else:
        results = benchmark_detection(model_path, labels_path, a.images, a.clock, a.iterations)
    
    # Add timestamp
    results['timestamp'] = datetime.now().isoformat()
    
    # Print summary
    if a.mode == "classify":
        total_time = sum(r['avg_ms'] for r in results['classifications'])
        avg_time = total_time / len(results['classifications'])
        print(f"\nClassification Summary:")
        print(f"  Total time: {total_time:.2f} ms")
        print(f"  Average time per image: {avg_time:.2f} ms")
    else:
        total_time = sum(r['avg_ms'] for r in results['detections'])
        avg_time = total_time / len(results['detections'])
        avg_objects = sum(r['avg_objects_detected'] for r in results['detections']) / len(results['detections'])
        print(f"\nDetection Summary:")
        print(f"  Total time: {total_time:.2f} ms")
        print(f"  Average time per image: {avg_time:.2f} ms")
        print(f"  Average objects detected: {avg_objects:.2f}")
    
    # Save results
    if a.output:
        with open(a.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {a.output}")

if __name__ == "__main__":
    main()
