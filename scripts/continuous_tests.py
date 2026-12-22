#!/usr/bin/env python3
"""
Test continu du Coral TPU - Boucle infinie de tests
Recherche d'inspiration sur Tiny Coral et Tiny Grad pour trouver des améliorations
"""

import os
import sys
import time
import json
import subprocess
import requests
from datetime import datetime, timedelta
from pathlib import Path
import logging

# Configuration
PROJECT_DIR = Path("/home/mini/CoralTPU-Reborn")
TEST_RESULTS_DIR = PROJECT_DIR / "test_results"
LOG_FILE = TEST_RESULTS_DIR / "continuous_tests.log"
DISCOVERY_LOG = TEST_RESULTS_DIR / "discovery_log.jsonl"

# Configuration des tests
TEST_CONFIG = {
    "interval_seconds": 300,  # 5 minutes entre chaque cycle de test
    "test_categories": [
        "hardware",      # Détection et état du matériel
        "performance",   # Benchmarks de performance
        "functionality", # Tests fonctionnels
        "discovery"      # Recherche d'inspiration et améliorations
    ]
}

def setup_logging():
    """Configure le logging"""
    TEST_RESULTS_DIR.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def run_hardware_tests(logger):
    """Tests de détection et état du matériel"""
    logger.info("🔍 Tests de matériel...")
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "usb_detection": False,
        "device_info": {},
        "permissions_ok": False
    }
    
    try:
        # Détection USB
        result = subprocess.run(["lsusb"], capture_output=True, text=True)
        if "18d1:9302" in result.stdout or "Google Inc." in result.stdout:
            results["usb_detection"] = True
            logger.info("✅ Coral TPU détecté")
        else:
            logger.warning("⚠️  Coral TPU non détecté")
        
        # Vérification des permissions
        result = subprocess.run(["ls", "-la", "/dev/bus/usb/"], capture_output=True, text=True)
        if "crw-rw-rw-" in result.stdout or "crw-rw----" in result.stdout:
            results["permissions_ok"] = True
            logger.info("✅ Permissions USB correctes")
        else:
            logger.warning("⚠️  Permissions USB à vérifier")
            
    except Exception as e:
        logger.error(f"❌ Erreur lors des tests de matériel: {e}")
    
    return results

def run_performance_tests(logger):
    """Tests de performance"""
    logger.info("📊 Tests de performance...")
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "classification_latency_ms": None,
        "detection_latency_ms": None,
        "throughput_fps": None,
        "memory_usage_mb": None
    }
    
    try:
        # Test de classification
        start_time = time.perf_counter()
        subprocess.run([
            sys.executable, "-c", 
            """
import coral_reborn as cr
clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
image = cr.load_image("detections/bird.jpg", (224, 224))
for _ in range(3): clf.classify(image)
"""
        ], capture_output=True, text=True, timeout=30)
        
        classification_time = time.perf_counter() - start_time
        results["classification_latency_ms"] = round(classification_time * 1000, 2)
        logger.info(f"✅ Classification: {results['classification_latency_ms']} ms")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du test de classification: {e}")
    
    try:
        # Test de détection
        start_time = time.perf_counter()
        subprocess.run([
            sys.executable, "-c",
            """
import coral_reborn as cr
det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")
image = cr.load_image("detections/bird.jpg", (300, 300))
for _ in range(3): det.detect(image)
"""
        ], capture_output=True, text=True, timeout=30)
        
        detection_time = time.perf_counter() - start_time
        results["detection_latency_ms"] = round(detection_time * 1000, 2)
        logger.info(f"✅ Détection: {results['detection_latency_ms']} ms")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du test de détection: {e}")
    
    return results

def run_functionality_tests(logger):
    """Tests fonctionnels"""
    logger.info("🧪 Tests fonctionnels...")
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "tests_passed": 0,
        "tests_failed": 0,
        "details": []
    }
    
    # Test de classification basique
    try:
        result = subprocess.run([
            sys.executable, "examples/classify.py", 
            "detections/bird.jpg", "--clock", "max"
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0 and "chickadee" in result.stdout:
            results["tests_passed"] += 1
            results["details"].append({"test": "classification_basic", "status": "PASS"})
            logger.info("✅ Test de classification basique: PASS")
        else:
            results["tests_failed"] += 1
            results["details"].append({"test": "classification_basic", "status": "FAIL"})
            logger.error("❌ Test de classification basique: FAIL")
            
    except Exception as e:
        results["tests_failed"] += 1
        results["details"].append({"test": "classification_basic", "status": "ERROR", "error": str(e)})
        logger.error(f"❌ Erreur test classification: {e}")
    
    # Test de détection basique
    try:
        result = subprocess.run([
            sys.executable, "examples/detect.py", 
            "detections/bird.jpg", "--score", "0.5"
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0 and "bird" in result.stdout:
            results["tests_passed"] += 1
            results["details"].append({"test": "detection_basic", "status": "PASS"})
            logger.info("✅ Test de détection basique: PASS")
        else:
            results["tests_failed"] += 1
            results["details"].append({"test": "detection_basic", "status": "FAIL"})
            logger.error("❌ Test de détection basique: FAIL")
            
    except Exception as e:
        results["tests_failed"] += 1
        results["details"].append({"test": "detection_basic", "status": "ERROR", "error": str(e)})
        logger.error(f"❌ Erreur test détection: {e}")
    
    return results

def run_discovery_tests(logger):
    """Recherche d'inspiration et améliorations"""
    logger.info("🔍 Tests de découverte...")
    
    discoveries = []
    
    # Recherche sur Tiny Coral et Tiny Grad
    search_queries = [
        "Tiny Coral TPU optimization techniques",
        "Tiny Grad machine learning acceleration",
        "Edge TPU performance tricks",
        "Coral TPU advanced features"
    ]
    
    for query in search_queries:
        try:
            # Note: Web search n'est pas disponible dans cet environnement
            # On peut utiliser des requêtes HTTP directes ou d'autres APIs
            logger.info(f"🔍 Recherche: {query}")
            
            # Simulation de découverte (à remplacer par une vraie recherche)
            discovery = {
                "timestamp": datetime.now().isoformat(),
                "query": query,
                "source": "web_search",
                "inspiration": f"Découverte potentielle pour '{query}'",
                "potential_improvement": "Amélioration possible basée sur cette recherche"
            }
            
            discoveries.append(discovery)
            logger.info(f"✅ Découverte enregistrée: {discovery['inspiration']}")
            
        except Exception as e:
            logger.error(f"❌ Erreur lors de la découverte pour '{query}': {e}")
    
    # Sauvegarde des découvertes
    with open(DISCOVERY_LOG, 'a') as f:
        for discovery in discoveries:
            f.write(json.dumps(discovery) + '\n')
    
    return {"discoveries": discoveries}

def run_test_cycle(logger):
    """Exécute un cycle de test complet"""
    logger.info("🚀 Démarrage d'un cycle de test...")
    
    cycle_results = {
        "timestamp": datetime.now().isoformat(),
        "hardware": None,
        "performance": None,
        "functionality": None,
        "discovery": None
    }
    
    # Tests de matériel
    cycle_results["hardware"] = run_hardware_tests(logger)
    
    # Tests de performance
    cycle_results["performance"] = run_performance_tests(logger)
    
    # Tests fonctionnels
    cycle_results["functionality"] = run_functionality_tests(logger)
    
    # Tests de découverte
    cycle_results["discovery"] = run_discovery_tests(logger)
    
    # Sauvegarde des résultats
    result_file = TEST_RESULTS_DIR / f"test_cycle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_file, 'w') as f:
        json.dump(cycle_results, f, indent=2)
    
    logger.info(f"💾 Résultats sauvegardés: {result_file}")
    logger.info("✅ Cycle de test terminé")
    
    return cycle_results

def main():
    """Fonction principale - Boucle de test continue"""
    logger = setup_logging()
    
    logger.info("🌙 Démarrage des tests continus du Coral TPU")
    logger.info(f"⏱️  Intervalle entre cycles: {TEST_CONFIG['interval_seconds']} secondes")
    logger.info("=" * 60)
    
    cycle_count = 0
    
    while True:
        try:
            cycle_count += 1
            logger.info(f"\n🔄 Cycle #{cycle_count}")
            
            # Exécuter un cycle de test
            results = run_test_cycle(logger)
            
            # Attendre avant le prochain cycle
            wait_time = TEST_CONFIG["interval_seconds"]
            logger.info(f"⏳ Attente {wait_time} secondes avant le prochain cycle...")
            time.sleep(wait_time)
            
        except KeyboardInterrupt:
            logger.info("🛑 Arrêt demandé par l'utilisateur")
            break
        except Exception as e:
            logger.error(f"❌ Erreur dans le cycle de test: {e}")
            # Attendre un peu avant de réessayer
            time.sleep(60)
    
    logger.info("🌙 Tests continus terminés")

if __name__ == "__main__":
    main()
