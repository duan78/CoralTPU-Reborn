# CoralTextClassifier - Documentation Utilisateur

## Vue d'ensemble

`CoralTextClassifier` fournit une classification de texte optimisée pour le Coral Edge TPU. Il permet de classer des textes dans différentes catégories avec des probabilités.

## Installation

```python
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType
```

## Utilisation de base

```python
# Créer une instance
classifier = CoralTextClassifier(
    model_type=ModelType.DISTILBERT,
    labels=["positif", "négatif", "neutre"]
)

# Classer un texte
text = "Ce produit est excellent !"
result = classifier.classify(text)
```

## Fonctionnalités principales

### 1. Classification de texte

```python
# Un seul texte
text = "Ce produit est excellent !"
result = classifier.classify(text)
# {'positif': 0.95, 'négatif': 0.02, 'neutre': 0.03}

# Batch de textes
texts = ["Texte 1", "Texte 2", "Texte 3"]
results = classifier.classify_batch(texts)
```

### 2. Top-k classes

```python
# Obtenir les top-k classes
top_k = classifier.get_top_k("Texte à classifier", k=3)
```

### 3. Configuration des labels

```python
# Définir les labels
classifier = CoralTextClassifier(
    labels=["positif", "négatif", "neutre", "mitigé"]
)
```

## Configuration

### Paramètres disponibles

- `model_type`: Type de modèle (BERT, DISTILBERT, ROBERTA, etc.)
- `labels`: Liste des labels de classification
- `max_length`: Longueur maximale du texte
- `batch_size`: Taille du batch pour la classification
- `clock`: Horloge du TPU ("high", "medium", "low")

### Exemple de configuration

```python
classifier = CoralTextClassifier(
    model_type=ModelType.DISTILBERT,
    labels=["positif", "négatif", "neutre"],
    max_length=512,
    batch_size=16,
    clock="high"
)
```

## Performance

- **Classification simple**: ~50ms par texte
- **Batch classification**: ~20ms par texte
- **Top-k**: ~5ms

## Exemples d'utilisation

### Classification simple

```python
text = "Ce produit est excellent !"
result = classifier.classify(text)
print(f"Résultat: {result}")
```

### Classification en batch

```python
texts = [
    "Ce produit est excellent !",
    "Je suis déçu par ce produit",
    "Le produit arrive demain"
]

results = classifier.classify_batch(texts)
for i, result in enumerate(results):
    print(f"Texte {i+1}: {result}")
```

### Top-k classes

```python
text = "Ce produit est excellent !"
top_k = classifier.get_top_k(text, k=3)
print(f"Top-3: {top_k}")
```

## Bonnes pratiques

1. **Définir des labels clairs**: Éviter les catégories trop générales
2. **Utiliser le batch**: Accélère la classification pour de grands volumes de texte
3. **Optimiser le max_length**: Réduire pour améliorer la vitesse
4. **Optimiser le clock**: "high" pour la performance, "low" pour l'économie d'énergie

## Dépannage

### Problèmes courants

1. **Mémoire insuffisante**: Réduire les dimensions ou le batch_size
2. **Performances lentes**: Vérifier le clock et les dimensions
3. **Précision faible**: Vérifier les labels et les données d'entraînement

### Solutions

```python
# Réduire le max_length
classifier = CoralTextClassifier(max_length=256)

# Réduire le batch
classifier = CoralTextClassifier(batch_size=1)

# Vérifier les labels
classifier = CoralTextClassifier(labels=["positif", "négatif"])
```
