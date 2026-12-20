# object_detection_benchmark.py - Benchmark de détection d'objets
# Mesure la performance et la stabilité de la détection d'objets sur le TPU
# Utilisation: python bench/object_detection_benchmark.py [model_path] [image_path] [duration_seconds]
import sys
import time
import numpy as np
from pathlib import Path
from PIL import Image
import cv2

# Ajouter le chemin du projet
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from coral_reborn import Detector
from coral_reborn import load_image

def benchmark_object_detection(model_path: str, image_path: str, duration: int = 60):
    """Benchmark de détection d'objets"""
    print(f"=== Benchmark de détection d'objets ===")
    print(f"Modèle: {model_path}")
    print(f"Image: {image_path}")
    print(f"Durée: {duration} secondes")
    print("-" * 50)
    
    # Charger le détecteur
    detector = Detector(model_path, clock="max")
    print(f"Max detections: {detector.max_detections}")
    print(f"Overlap threshold: {detector.iou}")
    print(f"Anchors: {len(detector.anchors)}")
    
    # Charger l'image
    image = load_image(image_path, detector.shape[:2])
    print(f"Image size: {image.shape}")
    
    # Warm-up
    print("Warm-up...")
    for _ in range(5):
        detector.detect(image, 0.0)
    
    # Benchmark
    results = []
    start_time = time.time()
    
    while time.time() - start_time < duration:
        st = time.perf_counter()
        detections = detector.detect(image, 0.0)
        ms = (time.perf_counter() - st) * 1000
        
        results.append({
            "detections": len(detections),
            "time_ms": ms,
            "timestamp": time.time()
        })
    
    # Analyse
    times = [r["time_ms"] for r in results]
    detections_count = [r["detections"] for r in results]
    
    print(f"\n=== Résultats ===")
    print(f"Inférences totales: {len(results)}")
    print(f"Temps moyen: {np.mean(times):.2f} ms")
    print(f"Temps median: {np.median(times):.2f} ms")
    print(f"Temps min: {np.min(times):.2f} ms")
    print(f"Temps max: {np.max(times):.2f} ms")
    print(f"Écart type: {np.std(times):.2f} ms")
    
    print(f"\nDétections moyennes: {np.mean(detections_count):.1f}")
    print(f"Détections median: {np.median(detections_count):.1f}")
    print(f"Détections min: {np.min(detections_count)}")
    print(f"Détections max: {np.max(detections_count)}")
    
    # Calculer le taux d'images par seconde
    ips = len(results) / duration
    print(f"\nTaux d'images par seconde: {ips:.2f}")
    
    # Vérifier la stabilité
    if np.std(times) < np.mean(times) * 0.2:  # Écart type < 20% de la moyenne
        print("\n✅ Performance stable")
        return True
    else:
        print("\n⚠️  Performance variable")
        return False

def main():
    if len(sys.argv) < 3:
        print("Usage: python object_detection_benchmark.py <model_path> <image_path> [duration_seconds]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    image_path = sys.argv[2]
    duration = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    
    success = benchmark_object_detection(model_path, image_path, duration)
    
    if success:
        print("\n✅ Benchmark réussi!")
        sys.exit(0)
    else:
        print("\n❌ Benchmark échoué!")
        sys.exit(1)

if __name__ == "__main__":
    main()
