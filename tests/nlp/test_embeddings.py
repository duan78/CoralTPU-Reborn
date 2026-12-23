"""Tests unitaires pour les fonctionnalités d'embeddings"""

import unittest
import numpy as np
from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType as EmbeddingModelType

class TestCoralEmbeddings(unittest.TestCase):
    """Tests pour CoralEmbeddings"""
    
    def setUp(self):
        """Initialisation des tests"""
        self.embeddings = CoralEmbeddings(
            model_type=EmbeddingModelType.SENTENCE_BERT,
            dimensions=384,
            normalize=True
        )
    
    def test_generate_basic(self):
        """Test de génération d'embedding de base"""
        text = "Bonjour, comment ça va ?"
        embedding = self.embeddings.generate(text)
        
        self.assertEqual(embedding.shape, (384,))
        self.assertTrue(np.isfinite(embedding).all())
        
        if self.embeddings.config.normalize:
            self.assertTrue(np.isclose(np.linalg.norm(embedding), 1.0))
    
    def test_generate_empty_text(self):
        """Test avec un texte vide"""
        with self.assertRaises(ValueError):
            self.embeddings.generate("")
    
    def test_cosine_similarity(self):
        """Test de calcul de similarité cosinus"""
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([0, 1, 0])
        vec3 = np.array([1, 0, 0])
        
        # Test similarité
        sim1 = self.embeddings.cosine_similarity(vec1, vec2)
        sim2 = self.embeddings.cosine_similarity(vec1, vec3)
        
        self.assertTrue(np.isclose(sim1, 0.0))
        self.assertTrue(np.isclose(sim2, 1.0))
    
    def test_cosine_similarity_invalid_dimensions(self):
        """Test de similarité avec des dimensions différentes"""
        vec1 = np.array([1, 0, 0])
        vec2 = np.array([0, 1])
        
        with self.assertRaises(ValueError):
            self.embeddings.cosine_similarity(vec1, vec2)
    
    def test_generate_batch(self):
        """Test de génération d'embeddings en batch"""
        texts = ["Texte 1", "Texte 2", "Texte 3", "Texte 4", "Texte 5"]
        embeddings_batch = self.embeddings.generate_batch(texts)
        
        self.assertEqual(embeddings_batch.shape, (5, 384))
        self.assertTrue(np.isfinite(embeddings_batch).all())
    
    def test_generate_batch_empty(self):
        """Test avec un batch vide"""
        with self.assertRaises(ValueError):
            self.embeddings.generate_batch([])
    
    def test_search(self):
        """Test de recherche sémantique"""
        corpus = ["Texte 1", "Texte 2", "Texte 3", "Texte 4", "Texte 5"]
        results = self.embeddings.search("Texte 1", corpus, top_k=3)
        
        self.assertLessEqual(len(results), 3)
        
        for result in results:
            self.assertIsInstance(result, tuple)
            self.assertIsInstance(result[0], int)
            self.assertIsInstance(result[1], str)
            self.assertIsInstance(result[2], float)
    
    def test_search_empty_corpus(self):
        """Test de recherche avec un corpus vide"""
        with self.assertRaises(ValueError):
            self.embeddings.search("Texte", [], top_k=3)
    
    def test_len(self):
        """Test de la longueur"""
        self.assertEqual(len(self.embeddings), 384)
    
    def test_repr(self):
        """Test de la représentation"""
        repr_str = repr(self.embeddings)
        self.assertIn("CoralEmbeddings", repr_str)
        self.assertIn("384", repr_str)
        self.assertIn("sentence-bert", repr_str)

if __name__ == '__main__':
    unittest.main()
