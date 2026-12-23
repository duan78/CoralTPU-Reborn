#!/usr/bin/env python3
"""
Script de test complet pour CoralTPU-Reborn NLP
"""

import sys
import time
import json
import numpy as np

sys.path.insert(0, '/home/mini/CoralTPU-Reborn')

from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType as EmbeddingModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType
from coral.nlp.search.bm25_search import BM25Search, BM25Config
from coral.nlp.nlp_extension import CoralNLPExtension, NLPConfig
from coral.nlp.memory_optimizer import CoralMemoryOptimizer, MemoryConfig
from coral.nlp.monitoring import CoralTPUMonitor, MonitoringConfig

def main():
    print("=== TEST COMPLET CORALTPU-REBORN NLP ===")
    
    try:
        # 1. Démarrer le monitoring
        print("\n1. Démarrage du monitoring...")
        monitor_config = MonitoringConfig(
            enabled=True,
            check_interval=30,
            memory_threshold_mb=7.0,
            cpu_threshold_percent=80.0,
            response_time_threshold_ms=1000.0,
            error_rate_threshold=0.1
        )
        
        monitor = CoralTPUMonitor(monitor_config)
        monitor.start_monitoring()
        print("✓ Monitoring démarré")
        
        # 2. Test du pipeline complet
        print("\n2. Test du pipeline complet...")
        
        nlp_config = NLPConfig(
            enable_embeddings=True,
            enable_text_classification=True,
            enable_bm25_search=True,
            embedding_dimensions=384,
            batch_size=1,
            clock="high"
        )
        
        nlp_extension = CoralNLPExtension(nlp_config)
        print("✓ Extension NLP initialisée")
        
        test_texts = [
            "Le chat noir dort sur le tapis",
            "Le chien blanc court dans le jardin",
            "La souris grise mange du fromage"
        ]
        
        pipeline_times = []
        for i, text in enumerate(test_texts):
            start_time = time.time()
            
            # Générer un embedding
            embedding = nlp_extension.generate_embedding(text)
            
            # Classifier le texte
            classification = nlp_extension.classify_text(text)
            
            # Ajouter au corpus de recherche
            nlp_extension.add_document(f"doc_{i}", text)
            
            end_time = time.time()
            pipeline_times.append(end_time - start_time)
        
        print(f"Pipeline complet:")
        print(f"  Temps moyen: {np.mean(pipeline_times)*1000:.2f}ms")
        print(f"  Temps minimum: {np.min(pipeline_times)*1000:.2f}ms")
        print(f"  Temps maximum: {np.max(pipeline_times)*1000:.2f}ms")
        
        # 3. Test de recherche
        print("\n3. Test de recherche...")
        
        results = nlp_extension.search("chat noir")
        print(f"✓ Recherche effectuée: {len(results)} résultats")
        
        # 4. Test des statistiques
        print("\n4. Test des statistiques...")
        
        stats = nlp_extension.get_stats()
        print(f"✓ Statistiques: {stats}")
        
        # 5. Attendre pour collecter des données de monitoring
        print("\n5. Attente pour collecter des données de monitoring...")
        time.sleep(30)
        
        # 6. Arrêter le monitoring et récupérer les résultats
        print("\n6. Arrêt du monitoring et récupération des résultats...")
        monitor.stop_monitoring()
        
        summary = monitor.get_metrics_summary()
        report = monitor.get_performance_report()
        
        print(f"\n=== RÉSUMÉ DU MONITORING ===")
        print(f"Métriques collectées: {summary['total_metrics']}")
        print(f"Temps de réponse moyen: {summary['average_response_time_ms']:.2f}ms")
        print(f"Utilisation mémoire moyenne: {summary['average_memory_usage_mb']:.2f}MB")
        print(f"Utilisation CPU moyenne: {summary['average_cpu_usage_percent']:.2f}%")
        print(f"Taux de succès moyen: {summary['average_success_rate']:.3f}")
        print(f"Alertes totales: {summary['total_alerts']}")
        
        # 7. Sauvegarder tous les résultats
        final_results = {
            'pipeline': {
                'times': pipeline_times,
                'mean_time': np.mean(pipeline_times),
                'min_time': np.min(pipeline_times),
                'max_time': np.max(pipeline_times)
            },
            'search': {
                'results_count': len(results)
            },
            'stats': stats,
            'monitoring': {
                'summary': summary,
                'report': report
            }
        }
        
        with open('/home/mini/CoralTPU-Reborn/final_benchmark_results.json', 'w') as f:
            json.dump(final_results, f, indent=2)
        
        print(f"\n✅ TEST COMPLET TERMINÉ !")
        print(f"Résultats sauvegardés dans final_benchmark_results.json")
        
    except Exception as e:
        print(f"✗ Erreur: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
