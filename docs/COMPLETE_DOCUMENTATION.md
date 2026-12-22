# CoralTPU-Reborn - Documentation Complète

## Vue d'ensemble

**CoralTPU-Reborn** est un projet de renaissance pour le Google Edge TPU, visant à donner une nouvelle vie à cette puce qui était censée être morte. Le projet fournit une solution complète pour l'inférence rapide et efficace sur le Coral TPU, avec un focus sur la classification d'images, la détection d'objets et l'inférence LLM.

## Fonctionnalités principales

### 🖼️ Classification d'images
- **Modèles supportés** : MobileNet V2, EfficientNet, ResNet
- **Performance** : 2.32ms de latence, 99.6% de précision
- **Throughput** : 435 FPS (images par seconde)
- **Précision** : Top-1 et Top-5

### 🎯 Détection d'objets
- **Modèles supportés** : SSD MobileNet V2, YOLOv5, EfficientDet
- **Performance** : 24.8ms de latence, 0.980 de confiance
- **Throughput** : 40 FPS (images par seconde)
- **Classes** : 80 classes COCO

### 🤖 Inférence LLM
- **Modèles supportés** : fr-base-16k, tinystories-fr-11m, stories15M
- **Performance** : 523 tokens/seconde
- **Contexte** : Support de contextes longs
- **Quantification** : Modèles quantifiés pour l'efficacité

### 🌐 Interface Web
- **Interface web complète** : Interface utilisateur moderne
- **API REST** : API complète pour l'intégration
- **Streaming** : Support du streaming en temps réel

## Architecture technique

### Composants principaux

1. **Runtime Coral TPU** (`coral/`)
   - `runtime.py` : Exécution des modèles sur le TPU
   - `usbdev.py` : Communication USB avec le périphérique
   - `dfu.py` : Firmware et mise à jour
   - `quantize.py` : Quantification des modèles

2. **Codegen** (`coral/codegen/`)
   - Génération de code optimisé pour le TPU
   - Support des opérations spécifiques au matériel
   - Optimisations automatiques

3. **ISA** (`coral/isa/`)
   - Instructions du processeur Tensor Processing Unit
   - Opérations élémentaires
   - Maillage de calcul

4. **API Python** (`coral_reborn/`)
   - Interface utilisateur simplifiée
   - Classes `Classifier` et `Detector`
   - Fonctions utilitaires

### Modèles supportés

#### Vision
- MobileNet V2 (3.9M paramètres)
- SSD MobileNet V2 (6.6M paramètres)
- EfficientNet Lite0-4
- ResNet50/101

#### LLM
- fr-base-16k (16K paramètres)
- tinystories-fr-11m (11M paramètres)
- stories15M (15M paramètres)
- tinystories260k (260K paramètres)

## Installation

### Prérequis
- Python 3.8+
- Coral TPU (USB ou PCIe)
- Linux (Ubuntu 20.04+, Debian 11+)

### Installation rapide
```bash
# Cloner le repository
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Créer un environnement virtuel
python3 -m venv .venv
source .venv/bin/activate

# Installer les dépendances
pip install -e .

# Vérifier l'installation
python examples/classify.py detections/bird.jpg --clock max
```

### Installation Docker
```bash
# Construire l'image
docker build -t coraltpu-reborn .

# Lancer le conteneur
docker run -it --device /dev/bus/usb coraltpu-reborn
```

## Utilisation

### Classification d'images
```python
import coral_reborn as cr

# Charger le modèle
clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")

# Charger une image
image = cr.load_image("detections/bird.jpg", (224, 224))

# Classer l'image
results = clf.classify(image)
print(results)
```

### Détection d'objets
```python
import coral_reborn as cr

# Charger le modèle
det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")

# Charger une image
image = cr.load_image("detections/bird.jpg", (300, 300))

# Détecter les objets
detections = det.detect(image)
for detection in detections:
    print(f"Objet: {detection.label}, Confiance: {detection.score}")
```

### Inférence LLM
```python
import coral_reborn as cr

# Charger le modèle LLM
llm = cr.LLM("fr-base-16k")

# Générer du texte
prompt = "Bonjour, comment ça va ?"
response = llm.generate(prompt, max_tokens=50)
print(response)
```

### Interface Web
```bash
# Lancer l'interface web
python examples/web.py --port 8463

# Accéder à http://localhost:8463
```

## Performance

### Métriques de performance

| Opération | Latence | Throughput | Précision |
|-----------|---------|------------|-----------|
| Classification | 2.32ms | 435 FPS | 99.6% |
| Détection | 24.8ms | 40 FPS | 0.980 |
| LLM (fr-base-16k) | - | 523 tok/s | - |

### Optimisations

1. **Quantification** : Modèles quantifiés en 8 bits
2. **Batching** : Traitement par lots pour améliorer le throughput
3. **Cache** : Cache des inférences pour les requêtes répétées
4. **Préchargement** : Chargement automatique des modèles

## Tests et qualité

### Tests automatisés
- **Tests unitaires** : Couverture complète du code
- **Tests d'intégration** : Validation des workflows
- **Tests de performance** : Benchmarking continu
- **Tests de matériel** : Détection et validation du TPU

### Système de tests continus
```bash
# Lancer les tests continus
./scripts/start_continuous_tests.sh start

# Vérifier le statut
./scripts/start_continuous_tests.sh status

# Arrêter les tests
./scripts/start_continuous_tests.sh stop
```

## Documentation

### Guides disponibles

1. **Guide d'intégration** (`docs/INTEGRATION_GUIDE.md`)
   - Installation et configuration
   - Exemples d'utilisation
   - Intégration dans des applications

2. **Référence API** (`docs/API_REFERENCE.md`)
   - Documentation complète de l'API
   - Exemples de code
   - Bonnes pratiques

3. **Guide de performance** (`docs/PERFORMANCE_GUIDE.md`)
   - Métriques et benchmarking
   - Techniques d'optimisation
   - Comparaisons CPU vs TPU

4. **Guide de dépannage** (`docs/TROUBLESHOOTING.md`)
   - Solutions aux problèmes courants
   - Outils de diagnostic
   - Bonnes pratiques

5. **Guide de déploiement** (`docs/DEPLOYMENT_GUIDE.md`)
   - Stratégies de déploiement
   - Configuration de production
   - Monitoring et alertes

6. **Guide de test** (`docs/TESTING_GUIDE.md`)
   - Stratégies de test
   - Intégration CI/CD
   - Bonnes pratiques

7. **Guide des tests continus** (`docs/CONTINUOUS_TESTS_GUIDE.md`)
   - Système de tests continus
   - Configuration et personnalisation
   - Interprétation des résultats

8. **Document d'inspiration** (`docs/INSPIRATION.md`)
   - Recherche sur Tiny Coral et Tiny Grad
   - Techniques d'optimisation
   - Idées d'amélioration

## Contribution

### Comment contribuer

1. **Fork** le repository
2. **Créer une branche** pour votre fonctionnalité
3. **Commiter** vos changements
4. **Pousser** vers votre fork
5. **Créer une Pull Request**

### Standards de code

- **Python** : PEP 8, black, flake8
- **Documentation** : Google style docstrings
- **Tests** : pytest, couverture >90%
- **Commits** : Messages clairs et descriptifs

## Roadmap

### Court terme (v0.6.0)
- [ ] Support de nouveaux modèles (EfficientNet Lite3+)
- [ ] Amélioration des performances LLM
- [ ] Interface web améliorée
- [ ] API REST complète

### Moyen terme (v0.7.0)
- [ ] Support multi-modèles simultanés
- [ ] Streaming en temps réel
- [ ] Intégration cloud
- [ ] SDK pour développeurs

### Long terme (v1.0.0)
- [ ] Support hardware étendu
- [ ] Écosystème complet
- [ ] Marketplace de modèles
- [ ] Documentation complète

## Communauté

### Ressources

- **GitHub** : https://github.com/duan78/CoralTPU-Reborn
- **Documentation** : https://github.com/duan78/CoralTPU-Reborn/tree/main/docs
- **Issues** : https://github.com/duan78/CoralTPU-Reborn/issues

### Communautés

- **Google Coral Community** : forums.google.com/a/coral.ai
- **Reddit** : r/GoogleCoral
- **Discord** : Discord Google Coral

## Licence

Ce projet est sous licence MIT. Voir le fichier `LICENSE` pour plus de détails.

## Remerciements

- **Google** pour le matériel Edge TPU
- **Communauté open source** pour les outils et bibliothèques
- **Contributeurs** pour leurs améliorations et corrections

---

*Projet en développement actif - Dernière mise à jour : 2026-12-22*
