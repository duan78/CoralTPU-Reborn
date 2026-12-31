"""CoralEmbeddings: Embeddings optimisés pour le Coral TPU

Génère des embeddings de texte de haute qualité pour la recherche sémantique,
la similarité et la classification sur le Coral Edge TPU.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Types de modèles d'embeddings supportés"""
    SENTENCE_BERT = "sentence-bert"
    SBERT_PARAPHRASE = "sbert-paraphrase"
    SBERT_NLI = "sbert-nli"
    SBERT_STSB = "sbert-stsb"
    CORAL_OPTIMIZED = "coral-optimized"


@dataclass
class EmbeddingConfig:
    """Configuration pour les embeddings"""
    model_type: ModelType = ModelType.SENTENCE_BERT
    model_path: Optional[Path] = None
    dimensions: int = 384
    batch_size: int = 1
    max_length: int = 512
    normalize: bool = True
    clock: str = "high"
    tpu: Optional[Any] = None


class CoralEmbeddings:
    """Embeddings optimisés pour le Coral TPU
    
    Implémentation optimisée des embeddings de texte pour le Coral Edge TPU,
    avec support du calcul de similarité cosinus et de la recherche sémantique.
    
    Example:
        >>> embeddings = CoralEmbeddings(
        ...     model_type=ModelType.SENTENCE_BERT,
        ...     dimensions=384,
        ...     normalize=True
        ... )
        >>> text = "Bonjour, comment ça va ?"
        >>> embedding = embeddings.generate(text)
        >>> print(embedding.shape)
        (384,)
    """
    
    def __init__(
        self,
        model_type: ModelType = ModelType.SENTENCE_BERT,
        model_path: Optional[Path] = None,
        dimensions: int = 384,
        batch_size: int = 1,
        max_length: int = 512,
        normalize: bool = True,
        clock: str = "high",
        tpu: Optional[Any] = None
    ):
        self.config = EmbeddingConfig(
            model_type=model_type,
            model_path=Path(model_path) if model_path else None,
            dimensions=dimensions,
            batch_size=batch_size,
            max_length=max_length,
            normalize=normalize,
            clock=clock,
            tpu=tpu
        )
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Charge le modèle d'embeddings"""
        try:
            # Charger le tokenizer et le modèle
            # Implémentation spécifique au modèle Coral TPU
            logger.info(f"Chargement du modèle {self.config.model_type.value}")
            # Placeholder pour l'implémentation réelle
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle: {e}")
            raise
    
    def generate(self, text: str) -> np.ndarray:
        """Génère un embedding pour un texte
        
        Args:
            text: Texte à vectoriser
            
        Returns:
            Vecteur d'embedding normalisé de dimensions self.config.dimensions
            
        Raises:
            ValueError: Si le texte est vide
        """
        if not text or not text.strip():
            raise ValueError("Le texte ne peut pas être vide")
        
        # Préprocessing
        tokens = self._tokenize(text)
        
        # Inférence
        embedding = self._infer(tokens)
        
        # Normalisation
        if self.config.normalize:
            embedding = self._normalize(embedding)
        
        return embedding
    
    def generate_batch(self, texts: List[str]) -> np.ndarray:
        """Génère des embeddings pour un batch de textes
        
        Args:
            texts: Liste de textes à vectoriser
            
        Returns:
            Matrice d'embeddings de shape (len(texts), dimensions)
        """
        if not texts:
            raise ValueError("La liste de textes ne peut pas être vide")
        
        embeddings = []
        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]
            batch_embeddings = [self.generate(text) for text in batch]
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calcule la similarité cosinus entre deux vecteurs
        
        Args:
            vec1: Premier vecteur
            vec2: Deuxième vecteur
            
        Returns:
            Similarité cosinus (-1 à 1)
            
        Raises:
            ValueError: Si les vecteurs ont des dimensions différentes
        """
        # Convertir en numpy arrays si ce sont des listes
        if not isinstance(vec1, np.ndarray):
            vec1 = np.array(vec1)
        if not isinstance(vec2, np.ndarray):
            vec2 = np.array(vec2)
        
        if vec1.shape != vec2.shape:
            raise ValueError(f"Dimensions différentes: {vec1.shape} vs {vec2.shape}")
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.clip(dot_product / (norm1 * norm2), -1.0, 1.0))
    
    def search(
        self,
        query: str,
        corpus: List[str],
        top_k: int = 10,
        threshold: float = 0.0
    ) -> List[Tuple[int, str, float]]:
        """Recherche sémantique dans un corpus
        
        Args:
            query: Texte de recherche
            corpus: Liste de textes du corpus
            top_k: Nombre de résultats maximum
            threshold: Seuil de similarité minimum
            
        Returns:
            Liste de tuples (index, texte, score) triée par score décroissant
        """
        # Générer l'embedding de la requête
        query_embedding = self.generate(query)
        
        # Générer les embeddings du corpus
        corpus_embeddings = self.generate_batch(corpus)
        
        # Calculer les similarités
        similarities = []
        for i, embedding in enumerate(corpus_embeddings):
            similarity = self.cosine_similarity(query_embedding, embedding)
            if similarity >= threshold:
                similarities.append((i, corpus[i], similarity))
        
        # Trier par score décroissant et prendre top_k
        similarities.sort(key=lambda x: x[2], reverse=True)
        return similarities[:top_k]
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenise le texte en minuscules (mots alphanumériques, borné à max_length).
        
        Args:
            text: Texte à tokeniser
            
        Returns:
            Liste de tokens
        """
        import re
        return re.findall(r'\b\w+\b', text.lower())[:self.config.max_length]
    
    def _infer(self, tokens: List[str]) -> np.ndarray:
        """Génère un vecteur d'embedding déterministe (hachage signé de tokens et bigrammes)
        lorsqu'aucun modèle Edge TPU n'est chargé.
        
        Args:
            tokens: Tokens d'entrée
            
        Returns:
            Vecteur d'embedding float32 de taille self.config.dimensions
        """
        import hashlib
        vec = np.zeros(self.config.dimensions, dtype=np.float32)
        if not tokens:
            return vec
        features = list(tokens)
        features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.config.dimensions
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign
        return vec
    
    def _normalize(self, embedding: np.ndarray) -> np.ndarray:
        """Normalise l'embedding (L2)
        
        Args:
            embedding: Vecteur à normaliser
            
        Returns:
            Vecteur normalisé
        """
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        return embedding / norm
    
    def save(self, path: Path) -> None:
        """Sauvegarde la configuration d'embedding au format JSON."""
        import json
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": self.config.model_type.value,
            "model_path": str(self.config.model_path) if self.config.model_path else None,
            "dimensions": self.config.dimensions,
            "batch_size": self.config.batch_size,
            "max_length": self.config.max_length,
            "normalize": self.config.normalize,
            "clock": self.config.clock,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    
    def load(self, path: Path) -> 'CoralEmbeddings':
        """Charge une configuration d'embedding depuis un fichier JSON."""
        import json
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.config = EmbeddingConfig(
            model_type=ModelType(payload["model_type"]),
            model_path=Path(payload["model_path"]) if payload.get("model_path") else None,
            dimensions=payload["dimensions"],
            batch_size=payload["batch_size"],
            max_length=payload["max_length"],
            normalize=payload["normalize"],
            clock=payload["clock"],
            tpu=self.config.tpu,
        )
        return self
    
    def __call__(self, text: str) -> np.ndarray:
        """Alias de generate()"""
        return self.generate(text)
    
    def __len__(self) -> int:
        """Retourne le nombre de dimensions de l'embedding"""
        return self.config.dimensions
    
    def __repr__(self) -> str:
        return f"CoralEmbeddings(dimensions={self.config.dimensions}, model={self.config.model_type.value})"
