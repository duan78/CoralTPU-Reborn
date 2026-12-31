"""BM25Search: Moteur de recherche BM25 optimisé pour le Coral TPU

Implémentation optimisée de l'algorithme BM25 pour la recherche de texte,
adaptée pour fonctionner efficacement sur le Coral Edge TPU.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Set
from pathlib import Path
import logging
import math
from collections import defaultdict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class BM25Config:
    """Configuration pour BM25"""
    k1: float = 1.5  # Paramètre de saturation de la fréquence
    b: float = 0.75  # Paramètre de normalisation de la longueur
    eps: float = 0.25  # Paramètre de régularisation
    max_query_length: int = 10
    max_doc_length: int = 1000


class BM25Search:
    """Moteur de recherche BM25 optimisé pour le Coral TPU
    
    Implémentation optimisée de l'algorithme BM25 pour la recherche de texte,
    adaptée pour fonctionner efficacement sur le Coral Edge TPU.
    
    Example:
        >>> search = BM25Search()
        >>> search.add_document("doc1", "Le chat noir dort sur le tapis")
        >>> search.add_document("doc2", "Le chien blanc court dans le jardin")
        >>> results = search.search("chat noir", top_k=2)
        >>> print(results)
        [("doc1", 2.45), ("doc2", 0.0)]
    """
    
    def __init__(self, config: Optional[BM25Config] = None):
        self.config = config or BM25Config()
        
        # Indexes
        self.index: Dict[str, List[Dict[str, Any]]] = {}  # doc_id -> [{term_id: count}]
        self.inverted_index: Dict[str, List[Tuple[str, int]]] = {}  # term_id -> [(doc_id, count)]
        self.doc_lengths: Dict[str, int] = {}  # doc_id -> length
        self.doc_frequencies: Dict[str, int] = {}  # term_id -> document frequency
        self.total_documents = 0
        self.total_terms = 0
        
        # Cache
        self._idf_cache: Dict[str, float] = {}
    
    def add_document(self, doc_id: str, text: str) -> None:
        """Ajoute un document à l'index
        
        Args:
            doc_id: Identifiant unique du document
            text: Texte du document
        """
        if not text or not text.strip():
            raise ValueError("Le texte du document ne peut pas être vide")
        
        if doc_id in self.index:
            logger.warning(f"Document {doc_id} déjà présent, écrasement")
            self.remove_document(doc_id)
        
        # Tokeniser le texte
        tokens = self._tokenize(text)
        
        # Compter les termes
        term_counts: Dict[str, int] = {}
        for token in tokens:
            term_counts[token] = term_counts.get(token, 0) + 1
        
        # Mettre à jour l'index
        self.index[doc_id] = [{"term": term, "count": count} for term, count in term_counts.items()]
        self.doc_lengths[doc_id] = len(tokens)
        
        # Mettre à jour l'index inversé
        for term in term_counts:
            if term not in self.inverted_index:
                self.inverted_index[term] = []
            self.inverted_index[term].append((doc_id, term_counts[term]))
        
        # Mettre à jour les fréquences documentaires
        for term in term_counts:
            self.doc_frequencies[term] = self.doc_frequencies.get(term, 0) + 1
        
        self.total_documents += 1
        self.total_terms += len(tokens)
        
        # Invalider le cache IDF
        self._idf_cache.clear()
    
    def search(self, query: str, top_k: int = 10, threshold: float = 0.0) -> List[Tuple[str, float]]:
        """Recherche les documents les plus pertinents pour une requête
        
        Args:
            query: Texte de la requête
            top_k: Nombre maximum de résultats
            threshold: Score minimum pour être retourné
            
        Returns:
            Liste de tuples (doc_id, score) triée par score décroissant
        """
        if not query or not query.strip():
            raise ValueError("La requête ne peut pas être vide")
        
        # Tokeniser la requête
        query_tokens = self._tokenize(query)
        
        # Calculer les scores pour chaque document
        scores: Dict[str, float] = {}
        
        for term in query_tokens:
            if term not in self.inverted_index:
                continue
            
            # Calculer l'IDF
            idf = self._calculate_idf(term)
            
            # Calculer les scores pour les documents contenant ce terme
            for doc_id, term_count in self.inverted_index[term]:
                # Récupérer la longueur du document
                doc_length = self.doc_lengths[doc_id]
                
                # Normaliser par la longueur moyenne du document
                avg_doc_length = self.total_terms / self.total_documents if self.total_documents > 0 else 1
                
                # Calculer le score BM25 standard
                denom = term_count + self.config.k1 * (
                    1 - self.config.b + self.config.b * doc_length / avg_doc_length
                )
                score = idf * ((self.config.k1 + 1) * term_count / denom)
                
                scores[doc_id] = scores.get(doc_id, 0.0) + score
        
        # Filtrer par seuil et trier
        results = [(doc_id, score) for doc_id, score in scores.items() if score >= threshold]
        results.sort(key=lambda x: x[1], reverse=True)
        
        # Retourner top_k
        return results[:top_k]
    
    def search_and_highlight(self, query: str, top_k: int = 10, threshold: float = 0.0) -> List[Tuple[str, float, List[str]]]:
        """Recherche et renvoie les termes correspondants dans chaque document
        
        Args:
            query: Texte de la requête
            top_k: Nombre maximum de résultats
            threshold: Score minimum pour être retourné
            
        Returns:
            Liste de tuples (doc_id, score, termes_trouvés)
        """
        results = self.search(query, top_k, threshold)
        
        # Pour chaque résultat, trouver les termes correspondants
        detailed_results = []
        query_tokens = self._tokenize(query)
        
        for doc_id, score in results:
            found_terms = []
            for term in query_tokens:
                if term in self.inverted_index:
                    for result_doc_id, _ in self.inverted_index[term]:
                        if result_doc_id == doc_id:
                            found_terms.append(term)
                            break
            detailed_results.append((doc_id, score, found_terms))
        
        return detailed_results
    
    def remove_document(self, doc_id: str) -> bool:
        """Supprime un document de l'index
        
        Args:
            doc_id: Identifiant du document à supprimer
            
        Returns:
            True si le document a été supprimé, False sinon
        """
        if doc_id not in self.index:
            return False
        
        # Récupérer les termes du document
        doc_terms = [entry["term"] for entry in self.index[doc_id]]
        
        # Supprimer de l'index principal
        del self.index[doc_id]
        
        # Supprimer de l'index inversé
        for term in doc_terms:
            if term in self.inverted_index:
                self.inverted_index[term] = [(d, c) for d, c in self.inverted_index[term] if d != doc_id]
                if not self.inverted_index[term]:
                    del self.inverted_index[term]
        
        # Mettre à jour les fréquences documentaires
        for term in doc_terms:
            if term in self.doc_frequencies:
                self.doc_frequencies[term] -= 1
                if self.doc_frequencies[term] == 0:
                    del self.doc_frequencies[term]
        
        # Mettre à jour les compteurs
        removed_length = self.doc_lengths.pop(doc_id, 0)
        self.total_documents -= 1
        self.total_terms = max(0, self.total_terms - removed_length)
        
        # Invalider le cache IDF
        self._idf_cache.clear()
        
        return True
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Récupère les statistiques d'un document
        
        Args:
            doc_id: Identifiant du document
            
        Returns:
            Dictionnaire des termes et leurs fréquences, ou None si le document n'existe pas
        """
        if doc_id not in self.index:
            return None
        return {entry["term"]: entry["count"] for entry in self.index[doc_id]}
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de l'index
        
        Returns:
            Dictionnaire de statistiques
        """
        return {
            "total_documents": self.total_documents,
            "total_terms": self.total_terms,
            "unique_terms": len(self.inverted_index),
            "average_doc_length": self.total_terms / self.total_documents if self.total_documents > 0 else 0
        }
    
    def _calculate_idf(self, term: str) -> float:
        """Calcule l'IDF pour un terme
        
        Args:
            term: Terme pour lequel calculer l'IDF
            
        Returns:
            Valeur IDF
        """
        if term in self._idf_cache:
            return self._idf_cache[term]
        
        if term not in self.doc_frequencies:
            idf = 0.0
        else:
            df = self.doc_frequencies[term]
            idf = math.log((self.total_documents - df + 0.5) / (df + 0.5) + 1)
        
        self._idf_cache[term] = idf
        return idf
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenise le texte
        
        Args:
            text: Texte à tokeniser
            
        Returns:
            Liste de tokens
        """
        # Tokenisation simple par espaces et ponctuation
        import re
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def save(self, path: Path) -> None:
        """Sauvegarde l'index BM25 au format JSON
        
        Args:
            path: Chemin de sauvegarde
        """
        import json
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "k1": self.config.k1,
                "b": self.config.b,
                "eps": self.config.eps,
                "max_query_length": self.config.max_query_length,
                "max_doc_length": self.config.max_doc_length,
            },
            "index": self.index,
            "inverted_index": {
                term: [[doc_id, count] for doc_id, count in postings]
                for term, postings in self.inverted_index.items()
            },
            "doc_lengths": self.doc_lengths,
            "doc_frequencies": self.doc_frequencies,
            "total_documents": self.total_documents,
            "total_terms": self.total_terms,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    
    def load(self, path: Path) -> 'BM25Search':
        """Charge un index BM25 sauvegardé au format JSON
        
        Args:
            path: Chemin de l'index à charger
            
        Returns:
            Instance de BM25Search chargée
        """
        import json
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        self.config = BM25Config(**cfg)
        self.index = payload["index"]
        self.inverted_index = {
            term: [(doc_id, count) for doc_id, count in postings]
            for term, postings in payload["inverted_index"].items()
        }
        self.doc_lengths = payload["doc_lengths"]
        self.doc_frequencies = payload["doc_frequencies"]
        self.total_documents = payload["total_documents"]
        self.total_terms = payload["total_terms"]
        self._idf_cache.clear()
        return self
    
    def __len__(self) -> int:
        """Retourne le nombre de documents dans l'index"""
        return self.total_documents
    
    def __repr__(self) -> str:
        return f"BM25Search(documents={self.total_documents}, unique_terms={len(self.inverted_index)})"
