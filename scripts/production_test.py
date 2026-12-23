"""
Script de test de production pour CoralTPU-Reborn NLP

Ce script teste toutes les fonctionnalités en conditions de production
et vérifie la stabilité du système.
"""

import time
import json
import logging
import numpy as np
from typing import Dict, List, Any
import sys
import os

sys.path.insert(0, os.getcwd())

from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType as EmbeddingModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType
from coral.nlp.search.bm25_search import BM25Search, BM25Config
from coral.nlp.nlp_extension import CoralNLPExtension, NLPConfig
from coral.nlp.memory_optimizer import CoralMemoryOptimizer, MemoryConfig
from coral.nlp.monitoring import CoralTPUMonitor, MonitoringConfig

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_embeddings_production():
    """Test de production des embeddings"""
    logger.info("=== TEST PRODUCTION EMBEDDINGS ===")
    
    embeddings = CoralEmbeddings(
        model_type=EmbeddingModelType.SENTENCE_BERT,
        dimensions=384,
        normalize=True
    )
    
    # Test de génération d'embeddings en conditions réelles
    test_texts = [
        "Le chat noir dort sur le tapis",
        "Le chien blanc court dans le jardin",
        "La souris grise mange du fromage",
        "Le chat noir et le chien jouent",
        "Le soleil brille dans le ciel bleu"
    ]
    
    start_time = time.time()
    embeddings_list = []
    
    for text in test_texts:
        embedding = embeddings.generate(text)
        embeddings_list.append(embedding)
    
    end_time = time.time()
    
    logger.info(f"Génération de {len(test_texts)} embeddings en {end_time - start_time:.2f}s")
    
    # Test de similarité
    similarities = []
    for i in range(len(embeddings_list)):
        for j in range(i + 1, len(embeddings_list)):
            similarity = embeddings.cosine_similarity(embeddings_list[i], embeddings_list[j])
            similarities.append(similarity)
    
    logger.info(f"Similarités calculées: {len(similarities)}")
    logger.info(f"Similarité moyenne: {np.mean(similarities):.3f}")
    
    # Test de recherche
    search_results = []
    for text in test_texts:
        results = embeddings.search(text, test_texts, top_k=3)
        search_results.append(results)
    
    logger.info(f"Recherches effectuées: {len(search_results)}")
    
    return {
        'generation_time': end_time - start_time,
        'similarities': similarities,
        'search_results': search_results
    }


def test_classifier_production():
    """Test de production de la classification"""
    logger.info("=== TEST PRODUCTION CLASSIFICATION ===")
    
    classifier = CoralTextClassifier(
        model_type=ClassifierModelType.DISTILBERT,
        labels=["positif", "négatif", "neutre"]
    )
    
    # Test de classification en conditions réelles
    test_texts = [
        "Ce produit est excellent !",
        "Je suis déçu par ce produit",
        "Le produit arrive demain",
        "C'est une bonne idée",
        "Je n'aime pas du tout"
    ]
    
    start_time = time.time()
    results = []
    
    for text in test_texts:
        result = classifier.classify(text)
        results.append(result)
    
    end_time = time.time()
    
    logger.info(f"Classification de {len(test_texts)} textes en {end_time - start_time:.2f}s")
    
    # Test de classification en batch
    batch_start_time = time.time()
    batch_results = classifier.classify_batch(test_texts)
    batch_end_time = time.time()
    
    logger.info(f"Classification batch de {len(test_texts)} textes en {batch_end_time - batch_start_time:.2f}s")
    
    return {
        'classification_time': end_time - start_time,
        'batch_classification_time': batch_end_time - batch_start_time,
        'results': results,
        'batch_results': batch_results
    }


def test_search_production():
    """Test de production de la recherche"""
    logger.info("=== TEST PRODUCTION RECHERCHE ===")
    
    search = BM25Search(config=BM25Config())
    
    # Test d'indexation en conditions réelles
    documents = [
        ("doc1", "Le chat noir dort sur le tapis"),
        ("doc2", "Le chien blanc court dans le jardin"),
        ("doc3", "Le chat noir et le chien jouent"),
        ("doc4", "La souris grise mange du fromage"),
        ("doc5", "Le chat noir dort encore sur le tapis")
    ]
    
    start_time = time.time()
    for doc_id, text in documents:
        search.add_document(doc_id, text)
    end_time = time.time()
    
    logger.info(f"Indexation de {len(documents)} documents en {end_time - start_time:.2f}s")
    
    # Test de recherche
    queries = ["chat noir", "souris grise", "chien blanc"]
    search_times = []
    results = []
    
    for query in queries:
        query_start = time.time()
        query_results = search.search(query, top_k=3)
        query_end = time.time()
        
        search_times.append(query_end - query_start)
        results.append(query_results)
    
    logger.info(f"Recherches effectuées en {np.mean(search_times)*1000:.2f}ms moyenne")
    
    return {
        'indexing_time': end_time - start_time,
        'search_times': search_times,
        'results': results
    }


def test_memory_optimization_production():
    """Test de production de l'optimisation mémoire"""
    logger.info("=== TEST PRODUCTION OPTIMISATION MEMOIRE ===")
    
    memory_optimizer = CoralMemoryOptimizer()
    
    # Test avec des modèles de différentes tailles
    model_sizes = [
        (100, 100),   # petit modèle
        (500, 500),   # modèle moyen
        (1000, 1000)  # grand modèle
    ]
    
    memory_results = []
    
    for size in model_sizes:
        model = np.random.randn(*size)
        
        # Estimation mémoire
        memory_stats = memory_optimizer.estimate_memory_usage(model)
        
        # Compression
        compressed_model = memory_optimizer.compress_model(model)
        
        memory_results.append({
            'size': size,
            'memory_stats': memory_stats,
            'compression_ratio': model.nbytes / compressed_model.nbytes
        })
    
    logger.info(f"Optimisation mémoire testée sur {len(model_sizes)} tailles de modèles")
    
    return {'memory_results': memory_results}


def test_monitoring_production():
    """Test de production du monitoring"""
    logger.info("=== TEST PRODUCTION MONITORING ===")
    
    config = MonitoringConfig(
        enabled=True,
        check_interval=5,  # Intervalle court pour le test
        memory_threshold_mb=7.0,
        cpu_threshold_percent=80.0,
        response_time_threshold_ms=1000.0,
        error_rate_threshold=0.1
    )
    
    monitor = CoralTPUMonitor(config)
    
    # Démarrer le monitoring
    monitor.start_monitoring()
    
    # Laisser le monitoring tourner un peu
    time.sleep(10)
    
    # Arrêter le monitoring
    monitor.stop_monitoring()
    
    # Récupérer les métriques
    summary = monitor.get_metrics_summary()
    report = monitor.get_performance_report()
    
    logger.info(f"Monitoring testé: {summary['total_metrics']} métriques collectées")
    
    return {
        'summary': summary,
        'report': report
    }


def test_full_pipeline_production():
    """Test de production du pipeline complet"""
    logger.info("=== TEST PRODUCTION PIPELINE COMPLET ===")
    
    nlp_extension = CoralNLPExtension()
    
    # Test de traitement complet en conditions réelles
    test_texts = [
        "Le chat noir dort sur le tapis",
        "Le chien blanc court dans le jardin",
        "La souris grise mange du fromage"
    ]
    
    start_time = time.time()
    results = []
    
    for i, text in enumerate(test_texts):
        # Générer un embedding
        embedding = nlp_extension.generate_embedding(text)
        
        # Classifier le texte
        classification = nlp_extension.classify_text(text)
        
        # Ajouter au corpus de recherche
        nlp_extension.add_document(f"doc_{i}", text)
        
        # Rechercher
        search_results = nlp_extension.search(text)
        
        results.append({
            'text': text,
            'embedding_shape': embedding.shape,
            'classification': classification,
            'search_results': search_results
        })
    
    end_time = time.time()
    
    logger.info(f"Pipeline complet testé en {end_time - start_time:.2f}s")
    
    return {
        'pipeline_time': end_time - start_time,
        'results': results
    }


def run_production_tests():
    """Exécute tous les tests de production"""
    logger.info("=== DÉMARRAGE DES TESTS DE PRODUCTION ===")
    
    test_results = {}
    
    try:
        # Test des embeddings
        test_results['embeddings'] = test_embeddings_production()
        
        # Test de la classification
        test_results['classifier'] = test_classifier_production()
        
        # Test de la recherche
        test_results['search'] = test_search_production()
        
        # Test de l'optimisation mémoire
        test_results['memory_optimization'] = test_memory_optimization_production()
        
        # Test du monitoring
        test_results['monitoring'] = test_monitoring_production()
        
        # Test du pipeline complet
        test_results['full_pipeline'] = test_full_pipeline_production()
        
        logger.info("=== TOUS LES TESTS DE PRODUCTION RÉUSSIS ===")
        
        # Sauvegarder les résultats
        with open('production_test_results.json', 'w') as f:
            json.dump(test_results, f, indent=2)
        
        return test_results
        
    except Exception as e:
        logger.error(f"Erreur dans les tests de production: {e}")
        raise


if __name__ == "__main__":
    run_production_tests()
