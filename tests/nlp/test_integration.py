"""
Tests d'intégration pour le projet CoralTPU-Reborn NLP

Ce module teste l'intégration complète des fonctionnalités NLP
avec le pipeline existant et vérifie la compatibilité avec le Coral TPU.
"""

import unittest
import numpy as np
import sys
import os
from pathlib import Path

# Ajouter le répertoire courant au path
sys.path.insert(0, os.getcwd())

from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType as EmbeddingModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType
from coral.nlp.search.bm25_search import BM25Search, BM25Config
from coral.nlp.nlp_extension import CoralNLPExtension, NLPConfig
from coral.nlp.memory_optimizer import CoralMemoryOptimizer, MemoryConfig
from coral.nlp.benchmarking import CoralBenchmark, BenchmarkConfig
from coral.nlp.quantized_models import CoralQuantizedModels, CoralModelSelector


class TestCoralTPURebornIntegration(unittest.TestCase):
    """Tests d'intégration pour CoralTPU-Reborn NLP"""
    
    def setUp(self):
        """Initialisation des tests"""
        self.embeddings = CoralEmbeddings(
            model_type=EmbeddingModelType.SENTENCE_BERT,
            dimensions=384,
            normalize=True
        )
        
        self.classifier = CoralTextClassifier(
            model_type=ClassifierModelType.DISTILBERT,
            labels=["positif", "négatif", "neutre"]
        )
        
        self.search = BM25Search(config=BM25Config())
        
        self.nlp_extension = CoralNLPExtension()
        
        self.memory_optimizer = CoralMemoryOptimizer()
        
        self.benchmark = CoralBenchmark()
        
        self.quantized_models = CoralQuantizedModels()
        self.model_selector = CoralModelSelector()
    
    def test_embeddings_integration(self):
        """Test d'intégration des embeddings"""
        # Test de génération d'embedding
        text = "Le chat noir dort sur le tapis"
        embedding = self.embeddings.generate(text)
        
        self.assertEqual(embedding.shape, (384,))
        self.assertTrue(np.isfinite(embedding).all())
        
        # Test de similarité cosinus
        vec1 = [1, 0, 0]
        vec2 = [0, 1, 0]
        similarity = self.embeddings.cosine_similarity(vec1, vec2)
        
        self.assertIsInstance(similarity, float)
        self.assertGreaterEqual(similarity, -1.0)
        self.assertLessEqual(similarity, 1.0)
        
        # Test de recherche sémantique
        corpus = ["Texte 1", "Texte 2", "Texte 3"]
        results = self.embeddings.search("Test", corpus, top_k=2)
        
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 2)
    
    def test_classifier_integration(self):
        """Test d'intégration de la classification"""
        # Test de classification
        text = "Ce produit est excellent !"
        result = self.classifier.classify(text)
        
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), set(self.classifier.config.labels))
        self.assertTrue(all(isinstance(v, float) for v in result.values()))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in result.values()))
        self.assertTrue(abs(sum(result.values()) - 1.0) < 0.01)
        
        # Test de top-k
        top_k = self.classifier.get_top_k(text, k=2)
        
        self.assertIsInstance(top_k, list)
        self.assertEqual(len(top_k), 2)
    
    def test_search_integration(self):
        """Test d'intégration de la recherche"""
        # Test d'indexation
        documents = [
            ("doc1", "Le chat noir dort sur le tapis"),
            ("doc2", "Le chien blanc court dans le jardin"),
            ("doc3", "Le chat noir et le chien jouent")
        ]
        
        for doc_id, text in documents:
            self.search.add_document(doc_id, text)
        
        # Test de recherche
        results = self.search.search("chat noir")
        
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        
        # Test de statistiques
        stats = self.search.get_stats()
        
        self.assertIsInstance(stats, dict)
        self.assertEqual(stats["total_documents"], len(documents))
    
    def test_nlp_extension_integration(self):
        """Test d'intégration de l'extension NLP"""
        # Test de génération d'embedding via l'extension
        text = "Le chat noir dort sur le tapis"
        embedding = self.nlp_extension.generate_embedding(text)
        
        self.assertIsInstance(embedding, np.ndarray)
        self.assertEqual(embedding.shape, (384,))
        
        # Test de classification via l'extension
        result = self.nlp_extension.classify_text(text)
        
        self.assertIsInstance(result, dict)
        self.assertGreater(len(result), 0)
        
        # Test de recherche via l'extension
        self.nlp_extension.add_document("doc1", "Le chat noir dort sur le tapis")
        results = self.nlp_extension.search("chat noir")
        
        self.assertIsInstance(results, list)
    
    def test_memory_optimizer_integration(self):
        """Test d'intégration de l'optimiseur mémoire"""
        # Test d'estimation mémoire
        model = np.random.randn(100, 100)
        memory_stats = self.memory_optimizer.estimate_memory_usage(model)
        
        self.assertIsInstance(memory_stats, dict)
        self.assertIn('model_bytes', memory_stats)
        self.assertIn('fits_in_memory', memory_stats)
        
        # Test de compression
        compressed_model = self.memory_optimizer.compress_model(model)
        
        self.assertIsInstance(compressed_model, np.ndarray)
    
    def test_benchmark_integration(self):
        """Test d'intégration du benchmark"""
        # Test de benchmark des embeddings
        text_samples = ["Texte 1", "Texte 2", "Texte 3"]
        results = self.benchmark.benchmark_embeddings(self.embeddings, text_samples)
        
        self.assertIsInstance(results, dict)
        self.assertIn('generation_times', results)
        self.assertIn('similarity_times', results)
    
    def test_quantized_models_integration(self):
        """Test d'intégration des modèles quantifiés"""
        # Test de sélection de modèle
        selected_model = self.model_selector.select_model(max_memory_mb=8.0, min_dimensions=256)
        
        self.assertIsInstance(selected_model, dict)
        self.assertIn('name', selected_model)
        self.assertIn('dimensions', selected_model)
        
        # Test de chargement de modèle
        model_info = self.quantized_models.load_quantized_model("test_model.tflite")
        
        self.assertIsInstance(model_info, dict)
        self.assertIn('path', model_info)
    
    def test_full_pipeline_integration(self):
        """Test d'intégration du pipeline complet"""
        # Test de traitement complet
        text = "Le chat noir dort sur le tapis"
        
        # Générer un embedding
        embedding = self.nlp_extension.generate_embedding(text)
        self.assertIsInstance(embedding, np.ndarray)
        
        # Classifier le texte
        classification = self.nlp_extension.classify_text(text)
        self.assertIsInstance(classification, dict)
        
        # Ajouter au corpus de recherche
        self.nlp_extension.add_document("doc1", text)
        
        # Rechercher
        results = self.nlp_extension.search("chat noir")
        self.assertIsInstance(results, list)
        
        # Vérifier les statistiques
        stats = self.nlp_extension.get_stats()
        self.assertIsInstance(stats, dict)


if __name__ == '__main__':
    unittest.main()
