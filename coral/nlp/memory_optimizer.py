"""
Module d'optimisation mémoire pour le Coral TPU

Ce module fournit des utilitaires pour optimiser l'utilisation de la mémoire
sur le Coral Edge TPU (8MB max).
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


@dataclass
class MemoryConfig:
    """Configuration mémoire pour le Coral TPU"""
    max_memory_mb: int = 8
    enable_compression: bool = True
    enable_batch_optimization: bool = True
    memory_pool_size: int = 50 * 1024 * 1024  # 50MB pool
    enable_streaming: bool = False


class CoralMemoryOptimizer:
    """Optimiseur mémoire pour le Coral TPU
    
    Ce module optimise l'utilisation de la mémoire sur le Coral Edge TPU
    en fournissant des stratégies de compression, de pooling et de streaming.
    """
    
    def __init__(self, config: Optional[MemoryConfig] = None):
        self.config = config or MemoryConfig()
        self.memory_pool = {}
        self.compression_stats = {}
        self.optimization_stats = {}
    
    def compress_model(self, model: np.ndarray, compression_level: int = 5) -> np.ndarray:
        """Compresse un modèle par quantification symétrique (int16/int8) selon le niveau.
        
        Args:
            model: Modèle à compresser
            compression_level: Niveau de compression (1-10 : 1-3 -> float16, 4-7 -> int8, 8-10 -> int8 avec pruning)
            
        Returns:
            Modèle compressé (tableau NumPy de taille mémoire réduite)
        """
        if model.size == 0 or model.dtype == np.int8:
            return model
        arr = model.astype(np.float32, copy=False)
        if compression_level <= 3:
            return arr.astype(np.float16)
        if compression_level >= 8:
            # Pruning léger des valeurs proches de zéro proportionnel au niveau
            percentile = min(50, (compression_level - 7) * 15)
            thresh = float(np.percentile(np.abs(arr), percentile))
            arr = np.where(np.abs(arr) < thresh, 0.0, arr)
        max_abs = float(np.max(np.abs(arr)))
        if max_abs == 0.0:
            return np.zeros(arr.shape, dtype=np.int8)
        scale = 127.0 / max_abs
        return np.clip(np.round(arr * scale), -127, 127).astype(np.int8)
    
    def optimize_batch(self, batch: np.ndarray) -> np.ndarray:
        """Optimise un batch pour une meilleure utilisation de la mémoire
        
        Args:
            batch: Batch à optimiser
            
        Returns:
            Copie contiguë du batch (C-order, dtype préservé) : l'accès séquentiel
            sur le TPU évite les strides du tableau d'origine.
        """
        if not isinstance(batch, np.ndarray):
            batch = np.asarray(batch)
        return np.ascontiguousarray(batch, dtype=batch.dtype)
    
    def create_memory_pool(self, size: int) -> np.ndarray:
        """Crée un pool mémoire pré-alloué
        
        Args:
            size: Taille du pool en octets
            
        Returns:
            Tableau de mémoire pré-alloué
        """
        pool = np.zeros(size // 4, dtype=np.float32)  # Assume 4 bytes per float32
        self.memory_pool['main'] = pool
        logger.info(f"Pool mémoire créé: {size} octets")
        return pool
    
    def allocate_from_pool(self, shape: Tuple[int, ...]) -> np.ndarray:
        """Alloue un tableau depuis le pool mémoire
        
        Args:
            shape: Forme du tableau à allouer
            
        Returns:
            Tableau alloué depuis le pool
        """
        required_elements = int(np.prod(shape))
        required_bytes = required_elements * 4  # float32 = 4 octets par élément
        
        if 'main' not in self.memory_pool:
            logger.warning("Pool mémoire non créé, allocation classique")
            return np.zeros(shape, dtype=np.float32)
        
        pool = self.memory_pool['main']
        
        if required_elements <= len(pool):
            # Allouer depuis le pool en nombre d'éléments (pas en octets)
            view = pool[:required_elements].reshape(shape)
            logger.info(f"Allocation depuis le pool: {shape} ({required_bytes} octets)")
            return view
        else:
            logger.warning(f"Taille requise trop grande pour le pool: {shape} ({required_bytes} octets)")
            return np.zeros(shape, dtype=np.float32)
    
    def optimize_model_for_coral(self, model: np.ndarray, max_memory_mb: int = 8) -> np.ndarray:
        """Optimise un modèle pour tenir dans la mémoire du Coral TPU
        
        Args:
            model: Modèle à optimiser
            max_memory_mb: Mémoire maximale disponible en MB
            
        Returns:
            Modèle optimisé
        """
        max_bytes = max_memory_mb * 1024 * 1024
        current_bytes = model.nbytes
        
        if current_bytes <= max_bytes:
            logger.info(f"Modèle déjà optimisé: {current_bytes} octets")
            return model
        
        # Essayer la compression
        if self.config.enable_compression:
            logger.info(f"Compression du modèle: {current_bytes} octets -> max {max_bytes} octets")
            
            # Essayer différents niveaux de compression
            for compression_level in range(1, 11):
                compressed_model = self.compress_model(model, compression_level)
                if compressed_model.nbytes <= max_bytes:
                    logger.info(f"Compression réussie au niveau {compression_level}: {compressed_model.nbytes} octets")
                    self.compression_stats[model.shape] = {
                        'original_bytes': current_bytes,
                        'compressed_bytes': compressed_model.nbytes,
                        'compression_level': compression_level,
                        'compression_ratio': current_bytes / compressed_model.nbytes
                    }
                    return compressed_model
        
        logger.error(f"Impossible d'optimiser le modèle pour {max_memory_mb}MB")
        return model
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de mémoire"""
        return {
            'pool_size': len(self.memory_pool.get('main', np.array([]))),
            'compression_stats': self.compression_stats,
            'optimization_stats': self.optimization_stats,
            'memory_usage': len(self.memory_pool)
        }
    
    def estimate_memory_usage(self, model: np.ndarray) -> Dict[str, int]:
        """Estime l'utilisation mémoire d'un modèle
        
        Args:
            model: Modèle à analyser
            
        Returns:
            Dictionnaire avec les estimations
        """
        model_bytes = model.nbytes
        model_elements = model.size
        
        return {
            'model_bytes': model_bytes,
            'model_elements': model_elements,
            'bytes_per_element': model_bytes / model_elements if model_elements > 0 else 0,
            'max_memory_mb': self.config.max_memory_mb,
            'fits_in_memory': model_bytes <= self.config.max_memory_mb * 1024 * 1024
        }
    
    def optimize_streaming(self, data_stream: List[np.ndarray]) -> List[np.ndarray]:
        """Optimise un flux de données pour une meilleure utilisation de la mémoire
        
        Args:
            data_stream: Flux de données à optimiser
            
        Returns:
            Flux de données optimisé
        """
        if not self.config.enable_streaming:
            return data_stream

        # Quantiser (int8) les éléments volumineux d'un flux float32 : la mémoire
        # de pointe reste bornée, le déquant est laissé à l'appelant via compress_model.
        optimized = []
        for item in data_stream:
            if isinstance(item, np.ndarray) and item.dtype == np.float32 and item.nbytes > 64 * 1024:
                optimized.append(self.compress_model(item, compression_level=5))
            elif isinstance(item, np.ndarray):
                optimized.append(np.ascontiguousarray(item))
            else:
                optimized.append(item)
        return optimized
