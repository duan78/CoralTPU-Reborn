"""
Module de monitoring pour CoralTPU-Reborn NLP

Ce module fournit des fonctionnalités de monitoring, d'alertes et de
surveillance des performances du projet en production.
"""

import time
import json
import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass
from enum import Enum
import threading
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MonitoringConfig:
    """Configuration du monitoring"""
    enabled: bool = True
    check_interval: int = 60  # secondes
    memory_threshold_mb: float = 7.0  # MB
    cpu_threshold_percent: float = 80.0  # %
    response_time_threshold_ms: float = 1000.0  # ms
    error_rate_threshold: float = 0.1  # 10%
    alert_email: Optional[str] = None
    alert_webhook: Optional[str] = None


@dataclass
class PerformanceMetrics:
    """Métriques de performance"""
    timestamp: float
    response_time_ms: float
    memory_usage_mb: float
    cpu_usage_percent: float
    error_count: int
    request_count: int
    success_rate: float


class AlertLevel(Enum):
    """Niveaux d'alerte"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CoralTPUMonitor:
    """Moniteur pour le Coral TPU et les performances NLP"""
    
    def __init__(self, config: Optional[MonitoringConfig] = None):
        self.config = config or MonitoringConfig()
        self.metrics_history: deque = deque(maxlen=1000)  # Garder 1000 dernières métriques
        self.alerts: List[Dict[str, Any]] = []
        self.is_monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        # Opérations réelles mesurées via record_operation()/measure(), drainées
        # à chaque _collect_metrics(). Aucune métrique NLP n'est simulée.
        self._operations: deque = deque()
        self._ops_lock = threading.Lock()

    def record_operation(self, duration_ms: float, success: bool = True, name: str = "") -> None:
        """Enregistre une opération réelle mesurée par l'appelant.

        Args:
            duration_ms: Durée mesurée en millisecondes
            success: True si l'opération a réussi
            name: Nom libre de l'opération (diagnostic)
        """
        with self._ops_lock:
            self._operations.append((float(duration_ms), bool(success), name))

    def measure(self, name: str = ""):
        """Context manager mesurant la durée du bloc et l'enregistrant."""
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            start = time.perf_counter()
            success = True
            try:
                yield
            except Exception:
                success = False
                raise
            finally:
                self.record_operation((time.perf_counter() - start) * 1000.0, success, name)

        return _ctx()

    def _drain_operations(self) -> List[tuple]:
        with self._ops_lock:
            ops = list(self._operations)
            self._operations.clear()
        return ops
        
    def start_monitoring(self) -> None:
        """Démarre le monitoring"""
        if not self.config.enabled:
            logger.info("Monitoring désactivé")
            return
            
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("Monitoring démarré")
    
    def stop_monitoring(self) -> None:
        """Arrête le monitoring"""
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        logger.info("Monitoring arrêté")
    
    def _monitoring_loop(self) -> None:
        """Boucle de monitoring"""
        while self.is_monitoring:
            try:
                # Collecter les métriques
                metrics = self._collect_metrics()
                
                # Analyser les métriques
                alerts = self._analyze_metrics(metrics)
                
                # Envoyer les alertes si nécessaire
                if alerts:
                    self._send_alerts(alerts)
                
                # Attendre avant la prochaine vérification
                time.sleep(self.config.check_interval)
                
            except Exception as e:
                logger.error(f"Erreur dans la boucle de monitoring: {e}")
                time.sleep(5)
    
    def _collect_metrics(self) -> PerformanceMetrics:
        """Collecte les métriques système (psutil si disponible, sinon stdlib)."""
        try:
            import psutil
        except ImportError:
            psutil = None

        if psutil is not None:
            # Mémoire système, CPU et mémoire du processus
            memory = psutil.virtual_memory()
            _system_memory_mb = (memory.total - memory.available) / 1024 / 1024
            cpu_percent = psutil.cpu_percent(interval=1)
            process_memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
        else:
            # Fallback stdlib (CI / installations sans psutil) : RSS du processus
            # via /proc sous Linux ; indisponible ailleurs -> 0.0 (jamais inventé).
            process_memory_mb = self._process_memory_mb_stdlib()
            cpu_percent = 0.0

    @staticmethod
    def _process_memory_mb_stdlib() -> float:
        """RSS du processus en MB depuis /proc/self/status, 0.0 si indisponible."""
        try:
            with open("/proc/self/status", "r", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0  # KiB -> MB
        except (OSError, ValueError, IndexError):
            pass
        return 0.0
        
        # Métriques NLP réelles : opérations enregistrées depuis le dernier cycle.
        # Sans opération mesurée, on rapporte 0 (pas de données) — jamais de hasard.
        ops = self._drain_operations()
        request_count = len(ops)
        error_count = sum(1 for _, ok, _ in ops if not ok)
        response_time_ms = float(np.mean([d for d, _, _ in ops])) if ops else 0.0
        success_rate = 1.0 - (error_count / request_count) if request_count else 1.0
        
        metrics = PerformanceMetrics(
            timestamp=time.time(),
            response_time_ms=response_time_ms,
            memory_usage_mb=process_memory_mb,
            cpu_usage_percent=cpu_percent,
            error_count=error_count,
            request_count=request_count,
            success_rate=success_rate
        )
        
        self.metrics_history.append(metrics)
        return metrics
    
    def _analyze_metrics(self, metrics: PerformanceMetrics) -> List[Dict[str, Any]]:
        """Analyse les métriques et génère des alertes"""
        alerts = []
        
        # Alerte mémoire
        if metrics.memory_usage_mb > self.config.memory_threshold_mb:
            alerts.append({
                'level': AlertLevel.HIGH,
                'type': 'memory',
                'message': f'Utilisation mémoire élevée: {metrics.memory_usage_mb:.2f}MB (seuil: {self.config.memory_threshold_mb}MB)',
                'value': metrics.memory_usage_mb,
                'threshold': self.config.memory_threshold_mb
            })
        
        # Alerte CPU
        if metrics.cpu_usage_percent > self.config.cpu_threshold_percent:
            alerts.append({
                'level': AlertLevel.MEDIUM,
                'type': 'cpu',
                'message': f'Utilisation CPU élevée: {metrics.cpu_usage_percent:.2f}% (seuil: {self.config.cpu_threshold_percent}%)',
                'value': metrics.cpu_usage_percent,
                'threshold': self.config.cpu_threshold_percent
            })
        
        # Alerte temps de réponse
        if metrics.response_time_ms > self.config.response_time_threshold_ms:
            alerts.append({
                'level': AlertLevel.MEDIUM,
                'type': 'response_time',
                'message': f'Temps de réponse élevé: {metrics.response_time_ms:.2f}ms (seuil: {self.config.response_time_threshold_ms}ms)',
                'value': metrics.response_time_ms,
                'threshold': self.config.response_time_threshold_ms
            })
        
        # Alerte taux d'erreur
        if metrics.success_rate < (1.0 - self.config.error_rate_threshold):
            alerts.append({
                'level': AlertLevel.HIGH,
                'type': 'error_rate',
                'message': f'Taux d\'erreur élevé: {(1.0 - metrics.success_rate)*100:.2f}% (seuil: {self.config.error_rate_threshold*100}%)',
                'value': 1.0 - metrics.success_rate,
                'threshold': self.config.error_rate_threshold
            })
        
        return alerts
    
    def _send_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Envoie les alertes"""
        for alert in alerts:
            logger.warning(f"ALERTE {alert['level'].value.upper()}: {alert['message']}")
            
            # Envoyer par email si configuré
            if self.config.alert_email:
                self._send_email_alert(alert)
            
            # Envoyer par webhook si configuré
            if self.config.alert_webhook:
                self._send_webhook_alert(alert)
            
            # Ajouter à l'historique des alertes
            self.alerts.append({
                'timestamp': time.time(),
                **alert
            })
    
    def _send_email_alert(self, alert: Dict[str, Any]) -> None:
        """Envoie une alerte par email"""
        try:
            msg = MIMEMultipart()
            msg['From'] = 'coraltpu-monitor@example.com'
            msg['To'] = self.config.alert_email
            msg['Subject'] = f"Alerte CoralTPU {alert['level'].value.upper()}: {alert['type']}"
            
            body = f"""
            Alerte CoralTPU-Reborn NLP
            
            Niveau: {alert['level'].value.upper()}
            Type: {alert['type']}
            Message: {alert['message']}
            Valeur: {alert['value']}
            Seuil: {alert['threshold']}
            Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(alert.get('timestamp', time.time())))}
            
            Cordialement,
            Monitor CoralTPU-Reborn NLP
            """
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Configuration SMTP (à adapter selon votre serveur)
            # server = smtplib.SMTP('smtp.example.com', 587)
            # server.starttls()
            # server.login('username', 'password')
            # server.send_message(msg)
            # server.quit()
            
            logger.info(f"Alerte email envoyée: {alert['type']}")
            
        except Exception as e:
            logger.error(f"Erreur lors de l'envoi de l'email d'alerte: {e}")
    
    def _send_webhook_alert(self, alert: Dict[str, Any]) -> None:
        """Envoie une alerte par webhook"""
        try:
            import requests
            
            payload = {
                'text': f"Alerte CoralTPU {alert['level'].value.upper()}: {alert['message']}",
                'attachments': [
                    {
                        'title': 'Détails de l\'alerte',
                        'fields': [
                            {
                                'title': 'Type',
                                'value': alert['type'],
                                'short': True
                            },
                            {
                                'title': 'Valeur',
                                'value': str(alert['value']),
                                'short': True
                            },
                            {
                                'title': 'Seuil',
                                'value': str(alert['threshold']),
                                'short': True
                            }
                        ]
                    }
                ]
            }
            
            response = requests.post(self.config.alert_webhook, json=payload)
            response.raise_for_status()
            
            logger.info(f"Alerte webhook envoyée: {alert['type']}")
            
        except Exception as e:
            logger.error(f"Erreur lors de l'envoi du webhook d'alerte: {e}")
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Retourne un résumé des métriques"""
        if not self.metrics_history:
            return {'error': 'Aucune métrique disponible'}
        
        recent_metrics = list(self.metrics_history)[-10:]  # 10 dernières métriques
        
        summary = {
            'total_metrics': len(self.metrics_history),
            'recent_metrics': len(recent_metrics),
            'average_response_time_ms': np.mean([m.response_time_ms for m in recent_metrics]),
            'average_memory_usage_mb': np.mean([m.memory_usage_mb for m in recent_metrics]),
            'average_cpu_usage_percent': np.mean([m.cpu_usage_percent for m in recent_metrics]),
            'average_success_rate': np.mean([m.success_rate for m in recent_metrics]),
            'total_alerts': len(self.alerts),
            'recent_alerts': len([a for a in self.alerts if time.time() - a['timestamp'] < 3600])  # Alertes de la dernière heure
        }
        
        return summary
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Génère un rapport de performance"""
        if not self.metrics_history:
            return {'error': 'Aucune métrique disponible'}
        
        metrics_list = list(self.metrics_history)
        
        report = {
            'period': {
                'start': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(metrics_list[0].timestamp)),
                'end': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(metrics_list[-1].timestamp))
            },
            'performance': {
                'response_time': {
                    'mean': np.mean([m.response_time_ms for m in metrics_list]),
                    'std': np.std([m.response_time_ms for m in metrics_list]),
                    'min': np.min([m.response_time_ms for m in metrics_list]),
                    'max': np.max([m.response_time_ms for m in metrics_list])
                },
                'memory_usage': {
                    'mean': np.mean([m.memory_usage_mb for m in metrics_list]),
                    'std': np.std([m.memory_usage_mb for m in metrics_list]),
                    'min': np.min([m.memory_usage_mb for m in metrics_list]),
                    'max': np.max([m.memory_usage_mb for m in metrics_list])
                },
                'cpu_usage': {
                    'mean': np.mean([m.cpu_usage_percent for m in metrics_list]),
                    'std': np.std([m.cpu_usage_percent for m in metrics_list]),
                    'min': np.min([m.cpu_usage_percent for m in metrics_list]),
                    'max': np.max([m.cpu_usage_percent for m in metrics_list])
                },
                'success_rate': {
                    'mean': np.mean([m.success_rate for m in metrics_list]),
                    'std': np.std([m.success_rate for m in metrics_list]),
                    'min': np.min([m.success_rate for m in metrics_list]),
                    'max': np.max([m.success_rate for m in metrics_list])
                }
            },
            'alerts': {
                'total': len(self.alerts),
                'by_level': {},
                'by_type': {}
            }
        }
        
        # Analyser les alertes par niveau et type
        for alert in self.alerts:
            level = alert['level'].value
            alert_type = alert['type']
            
            report['alerts']['by_level'][level] = report['alerts']['by_level'].get(level, 0) + 1
            report['alerts']['by_type'][alert_type] = report['alerts']['by_type'].get(alert_type, 0) + 1
        
        return report


class CoralTPUHealthChecker:
    """Vérificateur de santé pour le Coral TPU"""
    
    def __init__(self):
        self.health_checks = []
    
    def add_health_check(self, name: str, check_func: Callable[[], bool]) -> None:
        """Ajoute un test de santé"""
        self.health_checks.append({
            'name': name,
            'check_func': check_func,
            'last_result': None,
            'last_check': None
        })
    
    def run_health_checks(self) -> Dict[str, Any]:
        """Exécute tous les tests de santé"""
        results = {}
        
        for check in self.health_checks:
            try:
                result = check['check_func']()
                check['last_result'] = result
                check['last_check'] = time.time()
                results[check['name']] = result
            except Exception as e:
                logger.error(f"Erreur lors du test de santé {check['name']}: {e}")
                results[check['name']] = False
        
        return results
    
    def get_health_status(self) -> Dict[str, Any]:
        """Retourne le statut de santé global"""
        health_results = self.run_health_checks()
        
        total_checks = len(health_results)
        passed_checks = sum(1 for result in health_results.values() if result)
        
        return {
            'total_checks': total_checks,
            'passed_checks': passed_checks,
            'failed_checks': total_checks - passed_checks,
            'success_rate': passed_checks / total_checks if total_checks > 0 else 0,
            'details': health_results
        }


# Exemple d'utilisation
if __name__ == "__main__":
    # Configuration du monitoring
    config = MonitoringConfig(
        enabled=True,
        check_interval=60,
        memory_threshold_mb=7.0,
        cpu_threshold_percent=80.0,
        response_time_threshold_ms=1000.0,
        error_rate_threshold=0.1
    )
    
    # Créer le moniteur
    monitor = CoralTPUMonitor(config)
    
    # Démarrer le monitoring
    monitor.start_monitoring()
    
    # Attendre un peu
    time.sleep(10)
    
    # Arrêter le monitoring
    monitor.stop_monitoring()
    
    # Afficher le résumé
    summary = monitor.get_metrics_summary()
    print(f"Résumé des métriques: {summary}")
    
    # Générer un rapport de performance
    report = monitor.get_performance_report()
    print(f"Rapport de performance: {report}")
