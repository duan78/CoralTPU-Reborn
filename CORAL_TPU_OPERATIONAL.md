# Coral TPU - État Opérationnel

**Date:** 2026-12-20  
**Statut:** ✅ Opérationnel

## Configuration

### Matériel
- **Périphérique:** Google Coral USB Accelerator
- **ID USB:** 18d1:9302 (application mode)
- **Statut:** Connecté et opérationnel

### Logiciel
- **Python:** 3.14.9
- **TensorFlow:** 2.22.0
- **TFLite:** 2.18.0
- **Tinygrad:** 0.14.0
- **CoralTPU-Reborn:** 0.5.0

## Fonctionnalités Testées

### 1. Classification d'Images
- **Modèle:** MobileNet V2 1.0 224 quantified Edge TPU
- **Image de test:** bird.jpg
- **Résultat:** chickadee (99.6% de confiance)
- **Latence:** 2.32 ms

### 2. Détection d'Objets
- **Modèle:** SSD MobileNet V2 COCO quantified Edge TPU
- **Image de test:** bird.jpg
- **Résultat:** bird détecté (98.0% de confiance)
- **Latence:** 24.8 ms

### 3. Serveur LLM
- **Modèle:** fr-base-16k (TinyStories-15M)
- **Port:** 8462
- **Statut:** ✅ En fonctionnement
- **API:** OpenAI-compatible

### 4. Interface Web
- **Port:** 8463
- **Statut:** ✅ En fonctionnement
- **Interface:** Chat avec modèle de langue

## Exemples d'Utilisation

### Classification
```bash
cd ~/CoralTPU-Reborn
source .venv/bin/activate
python examples/classify.py detections/bird.jpg --clock max
```

### Détection d'Objets
```bash
python examples/detect.py detections/bird.jpg --score 0.5 --out detections/
```

### Serveur LLM
```bash
python examples/llm_server.py --port 8462 --model fr-base-16k
```

### Interface Web
```bash
python examples/web.py --port 8463
```

## Notes

- Le Coral TPU est entièrement opérationnel avec le projet CoralTPU-Reborn
- Les performances sont excellentes avec des latences inférieures à 25 ms
- Le modèle fr-base-16k offre une génération de texte rapide (523 tok/s)
- L'interface web permet une interaction facile avec le modèle de langue

## Prochaines Étapes

1. Optimiser les performances avec le délégué Edge TPU
2. Tester avec d'autres modèles Edge TPU
3. Intégrer dans les projets existants (Ferret, Hermes)
4. Déployer en production

---

*Document généré automatiquement le 2026-12-20*
