"""
Extension NLP pour le pipeline CoralTPU-Reborn

Cette extension permet d'intégrer les fonctionnalités d'embeddings,
de classification de texte et de recherche BM25 dans le pipeline existant.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import logging
import time
from dataclasses import dataclass
from enum import Enum

from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType as EmbeddingModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType
from coral.nlp.search.bm25_search import BM25Search, BM25Config

logger = logging.getLogger(__name__)


@dataclass
class NLPConfig:
    """Configuration pour les fonctionnalités NLP"""
    enable_embeddings: bool = True
    enable_text_classification: bool = True
    enable_bm25_search: bool = True
    embedding_dimensions: int = 384
    batch_size: int = 1
    clock: str = "high"


class CoralNLPExtension:
    """Extension NLP pour le pipeline CoralTPU-Reborn
    
    Cette classe fournit une interface unifiée pour les fonctionnalités
    d'embeddings, de classification de texte et de recherche BM25.
    """
    
    def __init__(self, config: Optional[NLPConfig] = None, tpu: Optional[Any] = None, monitor: Any = None):
        self.config = config or NLPConfig()
        self.tpu = tpu
        # Moniteur optionnel (coral.nlp.monitoring.CoralTPUMonitor) : chaque opération
        # mesurée est enregistrée dedans au lieu d'être inventée plus tard.
        self.monitor = monitor
        
        # Initialiser les composants
        self.embeddings = None
        self.classifier = None
        self.search_engine = None
        
        if self.config.enable_embeddings:
            self.embeddings = CoralEmbeddings(
                model_type=EmbeddingModelType.SENTENCE_BERT,
                dimensions=self.config.embedding_dimensions,
                normalize=True,
                batch_size=self.config.batch_size,
                clock=self.config.clock,
                tpu=self.tpu
            )
            logger.info("CoralEmbeddings initialisé")
        
        if self.config.enable_text_classification:
            self.classifier = CoralTextClassifier(
                model_type=ClassifierModelType.DISTILBERT,
                batch_size=self.config.batch_size,
                clock=self.config.clock,
                tpu=self.tpu
            )
            logger.info("CoralTextClassifier initialisé")
        
        if self.config.enable_bm25_search:
            self.search_engine = BM25Search()
            logger.info("BM25Search initialisé")
        
        # Vérifier que toutes les fonctionnalités sont bien initialisées
        if self.config.enable_embeddings and self.embeddings is None:
            raise ValueError("Embeddings non initialisés malgré la configuration")
        if self.config.enable_text_classification and self.classifier is None:
            raise ValueError("Classification non initialisée malgré la configuration")
        if self.config.enable_bm25_search and self.search_engine is None:
            raise ValueError("Recherche non initialisée malgré la configuration")
        
        logger.info(f"Extension NLP initialisée: embeddings={self.embeddings is not None}, classifier={self.classifier is not None}, search={self.search_engine is not None}")
    
    def _record(self, name: str, start: float, success: bool = True) -> None:
        if self.monitor is not None:
            self.monitor.record_operation((time.perf_counter() - start) * 1000.0, success, name)

    def generate_embedding(self, text: str) -> np.ndarray:
        """Génère un embedding pour un texte
        
        Args:
            text: Texte à vectoriser
            
        Returns:
            Vecteur d'embedding
        """
        if self.embeddings is None:
            raise ValueError("Embeddings non initialisés")
        start = time.perf_counter()
        try:
            result = self.embeddings.generate(text)
        except Exception:
            self._record("generate_embedding", start, success=False)
            raise
        self._record("generate_embedding", start)
        return result
    
    def classify_text(self, text: str) -> Dict[str, float]:
        """Classifie un texte
        
        Args:
            text: Texte à classer
            
        Returns:
            Dictionnaire de probabilités par classe
        """
        if self.classifier is None:
            raise ValueError("Classification non initialisée")
        start = time.perf_counter()
        try:
            result = self.classifier.classify(text)
        except Exception:
            self._record("classify_text", start, success=False)
            raise
        self._record("classify_text", start)
        return result
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Recherche dans le corpus
        
        Args:
            query: Texte de recherche
            top_k: Nombre de résultats maximum
            
        Returns:
            Liste de tuples (doc_id, score)
        """
        if self.search_engine is None:
            raise ValueError("Recherche non initialisée")
        start = time.perf_counter()
        try:
            result = self.search_engine.search(query, top_k)
        except Exception:
            self._record("search", start, success=False)
            raise
        self._record("search", start)
        return result
    
    def add_document(self, doc_id: str, text: str) -> None:
        """Ajoute un document au corpus
        
        Args:
            doc_id: Identifiant du document
            text: Texte du document
        """
        if self.search_engine is None:
            raise ValueError("Recherche non initialisée")
        
        self.search_engine.add_document(doc_id, text)
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, int]]:
        """Récupère les statistiques d'un document
        
        Args:
            doc_id: Identifiant du document
            
        Returns:
            Dictionnaire des termes et fréquences, ou None
        """
        if self.search_engine is None:
            return None
        
        return self.search_engine.get_document(doc_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques du système NLP"""
        stats = {
            "embeddings_enabled": self.config.enable_embeddings,
            "classification_enabled": self.config.enable_text_classification,
            "search_enabled": self.config.enable_bm25_search,
            "embedding_dimensions": self.config.embedding_dimensions,
        }
        
        if self.search_engine:
            stats.update(self.search_engine.get_stats())
        
        return stats
    
    def process_text(self, text: str) -> Dict[str, Any]:
        """Traite un texte avec toutes les fonctionnalités NLP
        
        Args:
            text: Texte à traiter
            
        Returns:
            Dictionnaire avec embeddings, classification et recherche
        """
        result = {}
        
        if self.embeddings:
            result["embedding"] = self.generate_embedding(text)
        
        if self.classifier:
            result["classification"] = self.classify_text(text)
        
        if self.search_engine:
            result["search_results"] = self.search(text)
        
        return result
    
    def save(self, path: Path) -> None:
        """Sauvegarde la configuration de l'extension NLP et son index BM25 dans un dossier."""
        import json
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        cfg = {
            "enable_embeddings": self.config.enable_embeddings,
            "enable_text_classification": self.config.enable_text_classification,
            "enable_bm25_search": self.config.enable_bm25_search,
            "embedding_dimensions": self.config.embedding_dimensions,
            "batch_size": self.config.batch_size,
            "clock": self.config.clock,
        }
        (target / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if self.search_engine is not None:
            self.search_engine.save(target / "bm25_index.json")
    
    def load(self, path: Path) -> 'CoralNLPExtension':
        """Charge une configuration d'extension NLP et son index BM25 depuis un dossier."""
        import json
        target = Path(path)
        cfg_file = target / "config.json"
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.config = NLPConfig(**cfg)
        index_file = target / "bm25_index.json"
        if self.search_engine is not None and index_file.exists():
            self.search_engine.load(index_file)
        return self
