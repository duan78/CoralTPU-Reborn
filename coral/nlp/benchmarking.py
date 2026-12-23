"""
Module de benchmarking pour le Coral TPU

Ce module fournit des utilitaires pour mesurer les performances
des différentes fonctionnalités sur le Coral Edge TPU.
"""

import numpy as np
import time
import json
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration pour les benchmarks"""
    iterations: int = 100
    warmup_iterations: int = 10
    timeout_seconds: int = 30
    memory_limit_mb: int = 8


class CoralBenchmark:
    """Classe de benchmarking pour le Coral TPU"""
    
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or BenchmarkConfig()
        self.results = {}
        self.benchmark_data = {}
    
    def benchmark_embeddings(self, embeddings_obj, text_samples: List[str]) -> Dict[str, Any]:
        """Benchmark des embeddings
        
        Args:
            embeddings_obj: Objet embeddings à tester
            text_samples: Échantillons de texte à utiliser
            
        Returns:
            Dictionnaire avec les résultats du benchmark
        """
        start_time = time.time()
        results = {
            'generation_times': [],
            'similarity_times': [],
            'search_times': []
        }
        
        # Warm-up
        for _ in range(self.config.warmup_iterations):
            embeddings_obj.generate(text_samples[0])
        
        # Test de génération d'embeddings
        for text in text_samples:
            text_start = time.time()
            embeddings_obj.generate(text)
            text_end = time.time()
            results['generation_times'].append(text_end - text_start)
        
        # Test de similarité
        vec1 = embeddings_obj.generate(text_samples[0])
        vec2 = embeddings_obj.generate(text_samples[1])
        
        sim_start = time.time()
        for _ in range(self.config.iterations):
            embeddings_obj.cosine_similarity(vec1, vec2)
        sim_end = time.time()
        results['similarity_times'].append(sim_end - sim_start)
        
        # Test de recherche
        if len(text_samples) > 2:
            search_start = time.time()
            for _ in range(self.config.iterations):
                embeddings_obj.search(text_samples[0], text_samples[2:], top_k=5)
            search_end = time.time()
            results['search_times'].append(search_end - search_start)
        
        # Calcul des statistiques
        results['generation_stats'] = self._calculate_stats(results['generation_times'])
        results['similarity_stats'] = self._calculate_stats(results['similarity_times'])
        results['search_stats'] = self._calculate_stats(results['search_times'])
        
        results['total_time'] = time.time() - start_time
        
        return results
    
    def benchmark_classifier(self, classifier_obj, text_samples: List[str]) -> Dict[str, Any]:
        """Benchmark de la classification de texte
        
        Args:
            classifier_obj: Objet classifieur à tester
            text_samples: Échantillons de texte à utiliser
            
        Returns:
            Dictionnaire avec les résultats du benchmark
        """
        start_time = time.time()
        results = {
            'classification_times': [],
            'batch_times': []
        }
        
        # Warm-up
        for _ in range(self.config.warmup_iterations):
            classifier_obj.classify(text_samples[0])
        
        # Test de classification
        for text in text_samples:
            text_start = time.time()
            classifier_obj.classify(text)
            text_end = time.time()
            results['classification_times'].append(text_end - text_start)
        
        # Test de batch classification
        if len(text_samples) > 2:
            batch_start = time.time()
            classifier_obj.classify_batch(text_samples[:5])
            batch_end = time.time()
            results['batch_times'].append(batch_end - batch_start)
        
        # Calcul des statistiques
        results['classification_stats'] = self._calculate_stats(results['classification_times'])
        results['batch_stats'] = self._calculate_stats(results['batch_times'])
        
        results['total_time'] = time.time() - start_time
        
        return results
    
    def benchmark_search(self, search_obj, documents: List[Tuple[str, str]], queries: List[str]) -> Dict[str, Any]:
        """Benchmark du moteur de recherche BM25
        
        Args:
            search_obj: Objet de recherche à tester
            documents: Documents à indexer
            queries: Requêtes de test
            
        Returns:
            Dictionnaire avec les résultats du benchmark
        """
        start_time = time.time()
        results = {
            'index_times': [],
            'search_times': []
        }
        
        # Test d'indexation
        index_start = time.time()
        for doc_id, text in documents:
            search_obj.add_document(doc_id, text)
        index_end = time.time()
        results['index_times'].append(index_end - index_start)
        
        # Test de recherche
        for query in queries:
            query_start = time.time()
            for _ in range(self.config.iterations):
                search_obj.search(query, top_k=5)
            query_end = time.time()
            results['search_times'].append(query_end - query_start)
        
        # Calcul des statistiques
        results['index_stats'] = self._calculate_stats(results['index_times'])
        results['search_stats'] = self._calculate_stats(results['search_times'])
        
        results['total_time'] = time.time() - start_time
        
        return results
    
    def _calculate_stats(self, times: List[float]) -> Dict[str, float]:
        """Calcule les statistiques d'une liste de temps"""
        if not times:
            return {'count': 0, 'mean': 0, 'std': 0, 'min': 0, 'max': 0}
        
        times_array = np.array(times)
        return {
            'count': len(times),
            'mean': float(np.mean(times_array)),
            'std': float(np.std(times_array)),
            'min': float(np.min(times_array)),
            'max': float(np.max(times_array))
        }
    
    def save_results(self, filename: str) -> None:
        """Sauvegarde les résultats dans un fichier JSON"""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"Résultats sauvegardés: {filename}")
    
    def load_results(self, filename: str) -> Dict[str, Any]:
        """Charge les résultats depuis un fichier JSON"""
        with open(filename, 'r') as f:
            return json.load(f)


class CoralPerformanceMonitor:
    """Moniteur de performance pour le Coral TPU"""
    
    def __init__(self):
        self.metrics = {}
        self.start_time = time.time()
    
    def start_measurement(self, metric_name: str) -> None:
        """Démarre une mesure"""
        self.metrics[metric_name] = {
            'start_time': time.time(),
            'values': []
        }
    
    def record_value(self, metric_name: str, value: float) -> None:
        """Enregistre une valeur"""
        if metric_name in self.metrics:
            self.metrics[metric_name]['values'].append(value)
    
    def end_measurement(self, metric_name: str) -> Dict[str, Any]:
        """Termine une mesure et retourne les statistiques"""
        if metric_name not in self.metrics:
            return {}
        
        measurement = self.metrics[metric_name]
        end_time = time.time()
        
        duration = end_time - measurement['start_time']
        values = measurement['values']
        
        if values:
            values_array = np.array(values)
            return {
                'duration': duration,
                'count': len(values),
                'mean': float(np.mean(values_array)),
                'std': float(np.std(values_array)),
                'min': float(np.min(values_array)),
                'max': float(np.max(values_array)),
                'total': float(np.sum(values_array))
            }
        else:
            return {
                'duration': duration,
                'count': 0,
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0,
                'total': 0
            }
    
    def get_all_metrics(self) -> Dict[str, Any]:
        """Retourne toutes les métriques"""
        all_metrics = {}
        for metric_name in self.metrics:
            all_metrics[metric_name] = self.end_measurement(metric_name)
        
        all_metrics['total_time'] = time.time() - self.start_time
        return all_metrics
    
    def export_to_csv(self, filename: str) -> None:
        """Exporte les métriques en CSV"""
        import csv
        
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['metric', 'duration', 'count', 'mean', 'std', 'min', 'max', 'total'])
            
            for metric_name, metrics in self.get_all_metrics().items():
                if isinstance(metrics, dict) and 'count' in metrics:
                    writer.writerow([
                        metric_name,
                        metrics.get('duration', 0),
                        metrics.get('count', 0),
                        metrics.get('mean', 0),
                        metrics.get('std', 0),
                        metrics.get('min', 0),
                        metrics.get('max', 0),
                        metrics.get('total', 0)
                    ])
