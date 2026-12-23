"""Tests unitaires pour le moteur de recherche BM25"""

import unittest
import numpy as np
from coral.nlp.search.bm25_search import BM25Search, BM25Config

class TestBM25Search(unittest.TestCase):
    """Tests pour BM25Search"""
    
    def setUp(self):
        """Initialisation des tests"""
        self.search = BM25Search()
        self.documents = [
            ("doc1", "Le chat noir dort sur le tapis"),
            ("doc2", "Le chien blanc court dans le jardin"),
            ("doc3", "Le chat noir et le chien blanc jouent"),
            ("doc4", "La souris grise mange du fromage"),
            ("doc5", "Le chat noir dort encore sur le tapis")
        ]
        
        for doc_id, text in self.documents:
            self.search.add_document(doc_id, text)
    
    def test_add_document(self):
        """Test d'ajout de document"""
        self.assertEqual(self.search.total_documents, len(self.documents))
        self.assertEqual(len(self.search.index), len(self.documents))
    
    def test_add_document_empty_text(self):
        """Test d'ajout avec un texte vide"""
        with self.assertRaises(ValueError):
            self.search.add_document("doc6", "")
    
    def test_search_basic(self):
        """Test de recherche de base"""
        results = self.search.search("chat noir")
        
        self.assertGreater(len(results), 0)
        
        for result in results:
            self.assertIsInstance(result, tuple)
            self.assertIsInstance(result[0], str)
            self.assertIsInstance(result[1], float)
    
    def test_search_empty_query(self):
        """Test avec une requête vide"""
        with self.assertRaises(ValueError):
            self.search.search("")
    
    def test_search_top_k(self):
        """Test de recherche avec top_k"""
        results = self.search.search("chat noir", top_k=2)
        self.assertLessEqual(len(results), 2)
    
    def test_search_threshold(self):
        """Test de recherche avec seuil"""
        results = self.search.search("chat noir", threshold=1.0)
        results_all = self.search.search("chat noir")
        
        self.assertLessEqual(len(results), len(results_all))
        
        for result in results:
            self.assertGreaterEqual(result[1], 1.0)
    
    def test_remove_document(self):
        """Test de suppression de document"""
        removed = self.search.remove_document("doc1")
        self.assertTrue(removed)
        
        results = self.search.search("chat noir")
        self.assertNotIn("doc1", [r[0] for r in results])
        
        # Test de suppression d'un document inexistant
        removed_none = self.search.remove_document("doc999")
        self.assertFalse(removed_none)
    
    def test_get_document(self):
        """Test de récupération de document"""
        doc_stats = self.search.get_document("doc1")
        
        self.assertIsNotNone(doc_stats)
        self.assertIsInstance(doc_stats, dict)
        self.assertIn("chat", doc_stats)
        self.assertEqual(doc_stats["chat"], 1)
        
        # Test de récupération d'un document inexistant
        doc_stats_none = self.search.get_document("doc999")
        self.assertIsNone(doc_stats_none)
    
    def test_get_stats(self):
        """Test des statistiques"""
        stats = self.search.get_stats()
        
        self.assertEqual(stats["total_documents"], len(self.documents))
        self.assertGreater(stats["total_terms"], 0)
        self.assertGreater(stats["unique_terms"], 0)
        self.assertGreater(stats["average_doc_length"], 0)
    
    def test_search_and_highlight(self):
        """Test de recherche avec mise en évidence"""
        results = self.search.search_and_highlight("chat noir", top_k=2)
        
        self.assertEqual(len(results), 2)
        
        for result in results:
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 3)
            self.assertIsInstance(result[0], str)
            self.assertIsInstance(result[1], float)
            self.assertIsInstance(result[2], list)
    
    def test_config_default(self):
        """Test de la configuration par défaut"""
        self.assertEqual(self.search.config.k1, 1.5)
        self.assertEqual(self.search.config.b, 0.75)
        self.assertEqual(self.search.config.eps, 0.25)
    
    def test_config_custom(self):
        """Test de la configuration personnalisée"""
        custom_config = BM25Config(k1=2.0, b=0.5)
        search_custom = BM25Search(config=custom_config)
        
        self.assertEqual(search_custom.config.k1, 2.0)
        self.assertEqual(search_custom.config.b, 0.5)
    
    def test_len(self):
        """Test de la longueur"""
        self.assertEqual(len(self.search), len(self.documents))
    
    def test_repr(self):
        """Test de la représentation"""
        repr_str = repr(self.search)
        self.assertIn("BM25Search", repr_str)

if __name__ == '__main__':
    unittest.main()
