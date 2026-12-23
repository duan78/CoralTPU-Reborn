"""Tests unitaires pour la classification de texte"""

import unittest
import numpy as np
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType

class TestCoralTextClassifier(unittest.TestCase):
    """Tests pour CoralTextClassifier"""
    
    def setUp(self):
        """Initialisation des tests"""
        self.classifier = CoralTextClassifier(
            model_type=ClassifierModelType.DISTILBERT,
            labels=["positif", "négatif", "neutre"]
        )
    
    def test_classify_basic(self):
        """Test de classification de base"""
        text = "Ce produit est excellent !"
        result = self.classifier.classify(text)
        
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), set(self.classifier.config.labels))
        self.assertTrue(all(isinstance(v, float) for v in result.values()))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in result.values()))
        self.assertTrue(abs(sum(result.values()) - 1.0) < 0.01)
    
    def test_classify_empty_text(self):
        """Test avec un texte vide"""
        with self.assertRaises(ValueError):
            self.classifier.classify("")
    
    def test_classify_batch(self):
        """Test de classification en batch"""
        texts = ["Texte 1", "Texte 2", "Texte 3"]
        results = self.classifier.classify_batch(texts)
        
        self.assertEqual(len(results), len(texts))
        
        for result in results:
            self.assertIsInstance(result, dict)
            self.assertEqual(set(result.keys()), set(self.classifier.config.labels))
    
    def test_classify_batch_empty(self):
        """Test avec un batch vide"""
        with self.assertRaises(ValueError):
            self.classifier.classify_batch([])
    
    def test_get_top_k(self):
        """Test de récupération des top-k classes"""
        text = "Ce produit est excellent !"
        top_k_result = self.classifier.get_top_k(text, k=2)
        
        self.assertEqual(len(top_k_result), 2)
        
        for item in top_k_result:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)
            self.assertIsInstance(item[0], str)
            self.assertIsInstance(item[1], float)
    
    def test_call(self):
        """Test de l'appel direct"""
        text = "Ce produit est excellent !"
        result = self.classifier(text)
        
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), set(self.classifier.config.labels))
    
    def test_repr(self):
        """Test de la représentation"""
        repr_str = repr(self.classifier)
        self.assertIn("CoralTextClassifier", repr_str)
        self.assertIn("positif", repr_str)
        self.assertIn("distilbert", repr_str)

if __name__ == '__main__':
    unittest.main()
