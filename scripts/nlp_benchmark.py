"""
Script de benchmark complet pour le CoralTPU-Reborn NLP

Ce script mesure les performances des différentes fonctionnalités
sur le Coral Edge TPU et génère des rapports détaillés.
"""

import time
import json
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
from coral.nlp.benchmarking import CoralBenchmark, BenchmarkConfig


def run_embeddings_benchmark():
    """Benchmark des embeddings"""
    print("=== BENCHMARK EMBEDDINGS ===")
    
    embeddings = CoralEmbeddings(
        model_type=EmbeddingModelType.SENTENCE_BERT,
        dimensions=384,
        normalize=True
    )
    
    # Textes de test
    test_texts = [
        "Le chat noir dort sur le tapis",
        "Le chien blanc court dans le jardin",
        "La souris grise mange du fromage",
        "Le chat noir et le chien jouent",
        "Le soleil brille dans le ciel bleu"
    ]
    
    # Test de génération d'embeddings
    generation_times = []
    for text in test_texts:
        start_time = time.time()
        embedding = embeddings.generate(text)
        end_time = time.time()
        generation_times.append(end_time - start_time)
    
    print(f"Génération d'embeddings:")
    print(f"  Temps moyen: {np.mean(generation_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(generation_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(generation_times)*1000:.2f}ms")
    
    # Test de similarité cosinus
    vec1 = embeddings.generate(test_texts[0])
    vec2 = embeddings.generate(test_texts[1])
    
    similarity_times = []
    for _ in range(100):
        start_time = time.time()
        similarity = embeddings.cosine_similarity(vec1, vec2)
        end_time = time.time()
        similarity_times.append(end_time - start_time)
    
    print(f"Similarité cosinus:")
    print(f"  Temps moyen: {np.mean(similarity_times)*1000:.4f}ms")
    print(f"  Temps minimum: {np.min(similarity_times)*1000:.4f}ms")
    print(f"  Temps maximum: {np.max(similarity_times)*1000:.4f}ms")
    
    # Test de recherche sémantique
    search_times = []
    for _ in range(10):
        start_time = time.time()
        results = embeddings.search(test_texts[0], test_texts[1:], top_k=3)
        end_time = time.time()
        search_times.append(end_time - start_time)
    
    print(f"Recherche sémantique:")
    print(f"  Temps moyen: {np.mean(search_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(search_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(search_times)*1000:.2f}ms")
    
    return {
        'generation_times': generation_times,
        'similarity_times': similarity_times,
        'search_times': search_times
    }


def run_classifier_benchmark():
    """Benchmark de la classification"""
    print("\n=== BENCHMARK CLASSIFICATION ===")
    
    classifier = CoralTextClassifier(
        model_type=ClassifierModelType.DISTILBERT,
        labels=["positif", "négatif", "neutre"]
    )
    
    # Textes de test
    test_texts = [
        "Ce produit est excellent !",
        "Je suis déçu par ce produit",
        "Le produit arrive demain",
        "C'est une bonne idée",
        "Je n'aime pas du tout"
    ]
    
    # Test de classification
    classification_times = []
    for text in test_texts:
        start_time = time.time()
        result = classifier.classify(text)
        end_time = time.time()
        classification_times.append(end_time - start_time)
    
    print(f"Classification simple:")
    print(f"  Temps moyen: {np.mean(classification_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(classification_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(classification_times)*1000:.2f}ms")
    
    # Test de classification en batch
    batch_times = []
    for _ in range(10):
        start_time = time.time()
        results = classifier.classify_batch(test_texts)
        end_time = time.time()
        batch_times.append(end_time - start_time)
    
    print(f"Classification en batch:")
    print(f"  Temps moyen: {np.mean(batch_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(batch_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(batch_times)*1000:.2f}ms")
    
    return {
        'classification_times': classification_times,
        'batch_times': batch_times
    }


def run_search_benchmark():
    """Benchmark de la recherche BM25"""
    print("\n=== BENCHMARK RECHERCHE BM25 ===")
    
    search = BM25Search(config=BM25Config())
    
    # Documents de test
    documents = [
        ("doc1", "Le chat noir dort sur le tapis"),
        ("doc2", "Le chien blanc court dans le jardin"),
        ("doc3", "Le chat noir et le chien jouent"),
        ("doc4", "La souris grise mange du fromage"),
        ("doc5", "Le chat noir dort encore sur le tapis")
    ]
    
    # Test d'indexation
    index_times = []
    for doc_id, text in documents:
        start_time = time.time()
        search.add_document(doc_id, text)
        end_time = time.time()
        index_times.append(end_time - start_time)
    
    print(f"Indexation:")
    print(f"  Temps moyen: {np.mean(index_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(index_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(index_times)*1000:.2f}ms")
    
    # Test de recherche
    queries = ["chat noir", "souris grise", "chien blanc"]
    search_times = []
    
    for query in queries:
        start_time = time.time()
        results = search.search(query, top_k=3)
        end_time = time.time()
        search_times.append(end_time - start_time)
    
    print(f"Recherche:")
    print(f"  Temps moyen: {np.mean(search_times)*1000:.4f}ms")
    print(f"  Temps minimum: {np.min(search_times)*1000:.4f}ms")
    print(f"  Temps maximum: {np.max(search_times)*1000:.4f}ms")
    
    return {
        'index_times': index_times,
        'search_times': search_times
    }


def run_memory_benchmark():
    """Benchmark de l'optimisation mémoire"""
    print("\n=== BENCHMARK OPTIMISATION MEMOIRE ===")
    
    memory_optimizer = CoralMemoryOptimizer()
    
    # Test d'estimation mémoire
    model_sizes = [
        (100, 100),   # petit modèle
        (500, 500),   # modèle moyen
        (1000, 1000)  # grand modèle
    ]
    
    for size in model_sizes:
        model = np.random.randn(*size)
        memory_stats = memory_optimizer.estimate_memory_usage(model)
        
        print(f"Modèle {size}:")
        print(f"  Mémoire utilisée: {memory_stats['model_bytes']} octets")
        print(f"  Rentre en mémoire: {memory_stats['fits_in_memory']}")
    
    # Test de compression
    model = np.random.randn(500, 500)
    compressed_model = memory_optimizer.compress_model(model)
    
    print(f"Compression:")
    print(f"  Taille originale: {model.nbytes} octets")
    print(f"  Taille compressée: {compressed_model.nbytes} octets")
    print(f"  Ratio de compression: {model.nbytes / compressed_model.nbytes:.2f}")
    
    return {
        'memory_stats': memory_stats,
        'compression_ratio': model.nbytes / compressed_model.nbytes
    }


def run_full_pipeline_benchmark():
    """Benchmark du pipeline complet"""
    print("\n=== BENCHMARK PIPELINE COMPLET ===")
    
    nlp_extension = CoralNLPExtension()
    
    # Textes de test
    test_texts = [
        "Le chat noir dort sur le tapis",
        "Le chien blanc court dans le jardin",
        "La souris grise mange du fromage"
    ]
    
    # Test de traitement complet
    pipeline_times = []
    for text in test_texts:
        start_time = time.time()
        
        # Générer un embedding
        embedding = nlp_extension.generate_embedding(text)
        
        # Classifier le texte
        classification = nlp_extension.classify_text(text)
        
        # Ajouter au corpus de recherche
        nlp_extension.add_document(f"doc_{len(pipeline_times)}", text)
        
        end_time = time.time()
        pipeline_times.append(end_time - start_time)
    
    print(f"Pipeline complet:")
    print(f"  Temps moyen: {np.mean(pipeline_times)*1000:.2f}ms")
    print(f"  Temps minimum: {np.min(pipeline_times)*1000:.2f}ms")
    print(f"  Temps maximum: {np.max(pipeline_times)*1000:.2f}ms")
    
    return {
        'pipeline_times': pipeline_times
    }


def main():
    """Fonction principale"""
    print("=== BENCHMARK COMPLET CORALTPU-REBORN NLP ===\n")
    
    # Exécuter tous les benchmarks
    embeddings_results = run_embeddings_benchmark()
    classifier_results = run_classifier_benchmark()
    search_results = run_search_benchmark()
    memory_results = run_memory_benchmark()
    pipeline_results = run_full_pipeline_benchmark()
    
    # Sauvegarder les résultats
    all_results = {
        'embeddings': embeddings_results,
        'classifier': classifier_results,
        'search': search_results,
        'memory': memory_results,
        'pipeline': pipeline_results
    }
    
    with open('benchmark_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n=== BENCHMARK TERMINÉ ===")
    print("Résultats sauvegardés dans benchmark_results.json")


if __name__ == "__main__":
    main()
