"""Tests de régression pour les correctifs d'audit (BM25, mémoire, déterminisme NLP, persistance)."""

import math
import tempfile
import unittest
from pathlib import Path
import numpy as np

from coral.nlp.search.bm25_search import BM25Search
from coral.nlp.memory_optimizer import CoralMemoryOptimizer
from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings
from coral.nlp.classifiers.text_classifier import CoralTextClassifier
from coral.nlp.nlp_extension import CoralNLPExtension


class TestAuditRegressions(unittest.TestCase):
    def test_bm25_overwrite_cleans_old_terms(self):
        s = BM25Search()
        s.add_document("d1", "chat noir")
        s.add_document("d1", "chien blanc")
        stats = s.get_stats()
        self.assertEqual(stats["total_documents"], 1)
        self.assertEqual(stats["total_terms"], 2)
        self.assertEqual(stats["unique_terms"], 2)
        self.assertEqual(s.search("chat"), [])
        self.assertEqual(s.search("chien")[0][0], "d1")

    def test_bm25_remove_updates_total_terms_and_avg_length(self):
        s = BM25Search()
        s.add_document("d1", "alpha beta gamma delta")
        s.add_document("d2", "alpha epsilon")
        self.assertTrue(s.remove_document("d1"))
        stats = s.get_stats()
        self.assertEqual(stats["total_documents"], 1)
        self.assertEqual(stats["total_terms"], 2)
        self.assertAlmostEqual(stats["average_doc_length"], 2.0)

    def test_bm25_formula_matches_standard(self):
        s = BM25Search()
        s.add_document("d1", "chat chat noir")
        s.add_document("d2", "chien blanc")
        results = dict(s.search("chat"))
        # N=2, df=1, idf = log((2-1+0.5)/(1+0.5) + 1) = log(2)
        idf = math.log((2 - 1 + 0.5) / (1 + 0.5) + 1)
        tf, dl, avgdl = 2, 3, 2.5
        k1, b = s.config.k1, s.config.b
        expected = idf * ((k1 + 1) * tf / (tf + k1 * (1 - b + b * dl / avgdl)))
        self.assertAlmostEqual(results["d1"], expected, places=6)

    def test_bm25_save_load_roundtrip(self):
        s = BM25Search()
        s.add_document("d1", "coral edge tpu rapide")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bm25.json"
            s.save(p)
            loaded = BM25Search().load(p)
            self.assertEqual(loaded.get_stats(), s.get_stats())
            self.assertEqual(loaded.search("coral"), s.search("coral"))

    def test_memory_optimizer_allocate_from_pool_shape(self):
        o = CoralMemoryOptimizer()
        o.create_memory_pool(1024)
        arr = o.allocate_from_pool((4, 4))
        self.assertEqual(arr.shape, (4, 4))
        self.assertEqual(arr.dtype, np.float32)

    def test_memory_optimizer_compress_reduces_bytes(self):
        o = CoralMemoryOptimizer()
        model = np.linspace(-2.0, 2.0, 1000, dtype=np.float32)
        compressed = o.compress_model(model, compression_level=5)
        self.assertEqual(compressed.dtype, np.int8)
        self.assertEqual(compressed.nbytes, model.nbytes // 4)
        compressed_f16 = o.compress_model(model, compression_level=2)
        self.assertEqual(compressed_f16.dtype, np.float16)
        self.assertEqual(compressed_f16.nbytes, model.nbytes // 2)

    def test_embeddings_are_deterministic(self):
        e = CoralEmbeddings(dimensions=64)
        v1 = e.generate("bonjour le monde")
        v2 = e.generate("bonjour le monde")
        self.assertTrue(np.array_equal(v1, v2))
        self.assertAlmostEqual(float(e.cosine_similarity(v1, v2)), 1.0, places=5)

    def test_classifier_is_deterministic_and_normalized(self):
        c = CoralTextClassifier(labels=["positif", "négatif", "neutre"])
        r1 = c.classify("ce produit est génial")
        r2 = c.classify("ce produit est génial")
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(sum(r1.values()), 1.0, places=5)

    def test_nlp_extension_save_load_roundtrip(self):
        ext = CoralNLPExtension()
        ext.add_document("doc1", "le coral tpu fonctionne en usb-c")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nlp_state"
            ext.save(p)
            ext2 = CoralNLPExtension().load(p)
            self.assertEqual(ext2.search("coral")[0][0], "doc1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
