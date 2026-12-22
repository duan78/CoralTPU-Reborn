# Guide des Tests Continus Coral TPU

## Vue d'ensemble

Ce guide décrit le système de tests continus mis en place pour le projet CoralTPU-Reborn. Ce système permet de tester en permanence le Coral TPU, de détecter les régressions et de trouver des améliorations inspirées de Tiny Coral et Tiny Grad.

## Architecture du système

### Composants principaux

1. **Script principal** (`scripts/continuous_tests.py`)
   - Boucle infinie de tests
   - Configuration flexible
   - Logging complet
   - Sauvegarde des résultats

2. **Configuration des tests**
   - Tests de matériel (détection USB, permissions)
   - Tests de performance (latence, throughput)
   - Tests fonctionnels (classification, détection)
   - Tests de découverte (recherche d'inspiration)

3. **Système de logging**
   - Logs en temps réel
   - Sauvegarde des résultats JSON
   - Journal des découvertes

## Types de tests

### 1. Tests de matériel

```python
# Détection USB
- Vérification présence Coral TPU (ID: 18d1:9302)
- Vérification permissions USB
- État du périphérique
```

### 2. Tests de performance

```python
# Latence et throughput
- Classification: temps d'inférence
- Détection: temps d'inférence
- Throughput: images/seconde
- Mémoire: utilisation RAM
```

### 3. Tests fonctionnels

```python
# Fonctionnalités de base
- Classification d'images (MobileNet V2)
- Détection d'objets (SSD MobileNet V2)
- Inférence LLM (fr-base-16k)
- Interface web
```

### 4. Tests de découverte

```python
# Recherche d'inspiration
- Tiny Coral techniques
- Tiny Grad optimizations
- Edge TPU tricks
- Améliorations potentielles
```

## Configuration

### Paramètres modifiables

```python
TEST_CONFIG = {
    "interval_seconds": 300,  # Intervalle entre cycles (5 min)
    "test_categories": [
        "hardware",      # Tests de matériel
        "performance",   # Tests de performance
        "functionality", # Tests fonctionnels
        "discovery"      # Tests de découverte
    ]
}
```

### Personnalisation

Vous pouvez modifier la configuration dans `scripts/continuous_tests.py` :

- **Intervalle** : Changez `interval_seconds` pour ajuster la fréquence des tests
- **Catégories** : Activez/désactivez des catégories de tests
- **Timeouts** : Ajustez les timeouts selon vos besoins

## Exécution

### Démarrage manuel

```bash
# Activer l'environnement virtuel
source .venv/bin/activate

# Lancer les tests continus
python scripts/continuous_tests.py
```

### Arrêt

```bash
# Appuyez sur Ctrl+C pour arrêter proprement
```

### En arrière-plan

```bash
# Lancer en arrière-plan avec nohup
nohup python scripts/continuous_tests.py > continuous_tests.log 2>&1 &

# Ou utiliser screen/tmux
screen -S coral_tests
python scripts/continuous_tests.py
# Ctrl+A, D pour détacher
```

## Résultats et rapports

### Structure des fichiers

```
test_results/
├── continuous_tests.log          # Log principal
├── discovery_log.jsonl           # Journal des découvertes
├── test_cycle_YYYYMMDD_HHMMSS.json  # Résultats par cycle
└── daily_report_YYYY-MM-DD.md    # Rapports quotidiens
```

### Format des résultats JSON

```json
{
  "timestamp": "2026-12-22T20:30:00.123456",
  "hardware": {
    "usb_detection": true,
    "permissions_ok": true,
    "device_info": {}
  },
  "performance": {
    "classification_latency_ms": 2.32,
    "detection_latency_ms": 24.8,
    "throughput_fps": 435,
    "memory_usage_mb": 150
  },
  "functionality": {
    "tests_passed": 2,
    "tests_failed": 0,
    "details": [...]
  },
  "discovery": {
    "discoveries": [...]
  }
}
```

## Intégration avec le monitorage existant

Le système de tests continus complète le système de monitorage quotidien :

- **Monitorage quotidien** : Vérifications quotidiennes (9h)
- **Tests continus** : Tests en continu (5 min d'intervalle)
- **Rapports** : Génération automatique de rapports

## Extensions futures

### 1. Recherche web intégrée

```python
# Intégrer des APIs de recherche
def search_web(query):
    # Utiliser DuckDuckGo, Google Custom Search, etc.
    pass
```

### 2. Détection d'anomalies

```python
# Détecter les régressions automatiquement
def detect_anomalies(results):
    # Comparer avec l'historique
    # Alerter si dégradation détectée
    pass
```

### 3. Intégration CI/CD

```yaml
# GitHub Actions pour tests continus
name: Continuous Tests
on:
  schedule:
    - cron: '*/5 * * * *'  # Toutes les 5 minutes
jobs:
  continuous-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run continuous tests
        run: python scripts/continuous_tests.py
```

### 4. Alertes automatiques

```python
# Envoyer des alertes en cas de problème
def send_alert(message):
    # Email, Slack, Discord, etc.
    pass
```

## Bonnes pratiques

### Pour les développeurs

1. **Surveillez les logs** : Vérifiez régulièrement `continuous_tests.log`
2. **Analysez les résultats** : Examinez les fichiers JSON pour identifier les tendances
3. **Documentez les découvertes** : Notez les inspirations trouvées dans `discovery_log.jsonl`

### Pour la maintenance

1. **Mettez à jour les modèles** : Assurez-vous que les modèles sont à jour
2. **Vérifiez les dépendances** : Maintenez les dépendances Python à jour
3. **Testez les modifications** : Validez vos changements avec les tests continus

## Dépannage

### Problèmes courants

1. **Tests qui échouent**
   - Vérifiez que le Coral TPU est branché
   - Vérifiez les permissions USB
   - Relancez les tests

2. **Performance dégradée**
   - Vérifiez la température du système
   - Vérifiez les autres processus en cours
   - Redémarrez le Coral TPU si nécessaire

3. **Logs vides**
   - Vérifiez les permissions d'écriture
   - Vérifiez que le script s'exécute correctement

### Commandes de diagnostic

```bash
# Vérifier l'état du Coral TPU
lsusb | grep -i coral

# Vérifier les logs
tail -f test_results/continuous_tests.log

# Vérifier les résultats récents
ls -la test_results/

# Vérifier les processus en cours
ps aux | grep continuous_tests
```

## Contribution

Pour contribuer au système de tests continus :

1. **Ajoutez de nouveaux tests** dans `scripts/continuous_tests.py`
2. **Améliorez la recherche d'inspiration** avec des APIs de recherche
3. **Optimisez les performances** des tests
4. **Documentez vos ajouts** dans ce guide

---

*Ce système de tests continus garantit que le Coral TPU reste optimal et continue d'évoluer, inspiré par les réussites de Tiny Coral et Tiny Grad.*
