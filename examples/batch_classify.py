# Batch Image Classification with Coral TPU
# Classify multiple images in batch for faster processing
import argparse
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr
from coral import model_files

_chip_lock = threading.Lock()  # one stick per process: chip calls serialize, host prep runs in parallel

MODEL, LABELS = "mobilenet_v2_1.0_224_quant_edgetpu.tflite", "imagenet_labels.txt"

def classify_single_image(image_path, clf, labels):
    """Classify one image: the resize runs in parallel, the chip call does not.

    One stick per process: two `clf.classify()` calls on the same EdgeTPU
    race on the USB transfers and hang the stick. A lock around the chip
    call keeps the parallelism where it helps (host prep) and serializes
    only the 2.3 ms of chip time."""
    try:
        image = cr.load_image(image_path, clf.shape[:2])
        st = time.perf_counter()
        with _chip_lock:
            best = clf.classify(image)
        ms = (time.perf_counter() - st) * 1e3
        
        results = []
        for score, i in best:
            label = labels[i] if i < len(labels) else str(i)
            results.append((score, label))
        
        return {
            'path': str(image_path),
            'time_ms': ms,
            'results': results,
            'success': True
        }
    except Exception as e:
        return {
            'path': str(image_path),
            'error': str(e),
            'success': False
        }

def main():
    ap = argparse.ArgumentParser(description="Batch classify multiple images with Coral TPU")
    ap.add_argument("pictures", nargs="+", help="Images to classify")
    ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
    ap.add_argument("--model", default=MODEL, help="Classifier model path")
    ap.add_argument("--labels", default=LABELS, help="Labels file path")
    ap.add_argument("--workers", type=int, default=4, help="Number of worker threads")
    ap.add_argument("--output", help="Output JSON file for results")
    a = ap.parse_args()
    
    # Resolve model and labels paths
    try:
        model = model_files.vision_path(a.model) if a.model in model_files.VISION else pathlib.Path(a.model)
        labels_path = model_files.vision_path(a.labels) if a.labels in model_files.VISION else pathlib.Path(a.labels)
    except FileNotFoundError as e:
        sys.exit(str(e))
    
    labels = cr.read_labels(labels_path)
    
    print(f"Model: {model.name}")
    print(f"Clock: {a.clock}")
    print(f"Images to process: {len(a.pictures)}")
    print("-" * 50)
    
    results = []
    
    with cr.Classifier(model, a.clock) as clf:
        # Warmup
        warmup_image = cr.load_image(a.pictures[0], clf.shape[:2])
        for _ in range(3):
            clf.classify(warmup_image, 1)
        
        # Process images with thread pool
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            future_to_path = {
                executor.submit(classify_single_image, img_path, clf, labels): img_path 
                for img_path in a.pictures
            }
            
            for future in as_completed(future_to_path):
                result = future.result()
                results.append(result)
                
                if result['success']:
                    print(f"✓ {pathlib.Path(result['path']).name}: {result['time_ms']:.2f} ms")
                    for score, label in result['results'][:3]:  # Show top 3
                        print(f"    {score:6.1%}  {label}")
                else:
                    print(f"✗ {pathlib.Path(result['path']).name}: {result['error']}")
    
    # Save results if output file specified
    if a.output:
        import json
        with open(a.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {a.output}")
    
    # Summary
    successful = sum(1 for r in results if r['success'])
    total_time = sum(r.get('time_ms', 0) for r in results if r['success'])
    avg_time = total_time / successful if successful > 0 else 0
    
    print(f"\nSummary:")
    print(f"  Successful: {successful}/{len(results)}")
    print(f"  Total time: {total_time:.2f} ms")
    print(f"  Average time: {avg_time:.2f} ms")

if __name__ == "__main__":
    main()
