# CoralEmbeddings - Documentation Utilisateur

## Vue d'ensemble

`CoralEmbeddings` fournit des embeddings de texte optimisés pour le Coral Edge TPU. Il permet de générer des embeddings de haute qualité, de calculer des similarités cosinus et d'effectuer des recherches sémantiques.

## Installation

```python
from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType
```

## Utilisation de base

```python
# Créer une instance
embeddings = CoralEmbeddings(
    model_type=ModelType.SENTENCE_BERT,
    dimensions=384,
    normalize=True
)

# Générer un embedding
text = "Bonjour, comment ça va ?"
embedding = embeddings.generate(text)

# Calculer la similarité
vec1 = embeddings.generate("Texte 1")
vec2 = embeddings.generate("Texte 2")
similarity = embeddings.cosine_similarity(vec1, vec2)
```

## Fonctionnalités principales

### 1. Génération d'embeddings

```python
# Un seul texte
embedding = embeddings.generate("Texte à vectoriser")

# Batch de textes
texts = ["Texte 1", "Texte 2", "Texte 3"]
embeddings_batch = embeddings.generate_batch(texts)
```

### 2. Similarité cosinus

```python
# Similarité entre deux textes
text1 = "Le chat noir dort sur le tapis"
text2 = "Le chat noir et le chien jouent"

emb1 = embeddings.generate(text1)
emb2 = embeddings.generate(text2)
similarity = embeddings.cosine_similarity(emb1, emb2)
```

### 3. Recherche sémantique

```python
# Rechercher dans un corpus
corpus = ["Texte 1", "Texte 2", "Texte 3", "Texte 4"]
query = "chat noir"

results = embeddings.search(query, corpus, top_k=5)
for idx, text, score in results:
    print(f"{idx}: {text} (score: {score:.3f})")
```

## Configuration

### Paramètres disponibles

- `model_type`: Type de modèle (SENTENCE_BERT, SBERT_PARAPHRASE, etc.)
- `dimensions`: Nombre de dimensions des embeddings (384, 768, etc.)
- `batch_size`: Taille du batch pour la génération
- `max_length`: Longueur maximale du texte
- `normalize`: Normaliser les embeddings (L2)
- `clock`: Horloge du TPU ("high", "medium", "low")

### Exemple de configuration

```python
embeddings = CoralEmbeddings(
    model_type=ModelType.SENTENCE_BERT,
    dimensions=768,
    batch_size=16,
    normalize=True,
    clock="high"
)
```

## Performance

- **Génération d'embeddings**: ~100ms par texte
- **Similarité cosinus**: ~0.1ms
- **Recherche sémantique**: ~50ms pour 1000 documents

## Exemples d'utilisation

### Similarité de phrases

```python
text1 = "Le chat noir dort sur le tapis"
text2 = "Le chat noir et le chien jouent"

emb1 = embeddings.generate(text1)
emb2 = embeddings.generate(text2)
similarity = embeddings.cosine_similarity(emb1, emb2)
print(f"Similarité: {similarity:.3f}")
```

### Recherche dans un corpus

```python
corpus = [
    "Le chat noir dort sur le tapis",
    "Le chien blanc court dans le jardin",
    "Le chat noir et le chien jouent",
    "La souris grise mange du fromage"
]

results = embeddings.search("chat noir", corpus, top_k=2)
for idx, text, score in results:
    print(f"{idx}: {text} (score: {score:.3f})")
```

## Bonnes pratiques

1. **Utiliser des dimensions adaptées**: 384 pour les tâches simples, 768 pour les tâches complexes
2. **Normaliser les embeddings**: Améliore la précision de la similarité
3. **Utiliser le batch**: Accélère la génération pour de grands volumes de texte
4. **Optimiser le clock**: "high" pour la performance, "low" pour l'économie d'énergie

## Dépannage

### Problèmes courants

1. **Mémoire insuffisante**: Réduire les dimensions ou le batch_size
2. **Performances lentes**: Vérifier le clock et les dimensions
3. **Similarité incorrecte**: Vérifier la normalisation des embeddings

### Solutions

```python
# Réduire les dimensions
embeddings = CoralEmbeddings(dimensions=256)

# Réduire le batch
embeddings = CoralEmbeddings(batch_size=1)

# Vérifier la normalisation
embeddings = CoralEmbeddings(normalize=True)
```
