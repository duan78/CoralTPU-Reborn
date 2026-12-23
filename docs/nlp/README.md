# CoralTPU-Reborn NLP - Documentation Principale

## Vue d'ensemble

Le module NLP de CoralTPU-Reborn fournit des fonctionnalités d'embeddings, de classification de texte et de recherche BM25 optimisées pour le Coral Edge TPU.

## Modules disponibles

### 1. CoralEmbeddings
- **Fichier**: `coral/nlp/embeddings/coral_embeddings.py`
- **Fonctionnalités**: Génération d'embeddings, similarité cosinus, recherche sémantique
- **Documentation**: `docs/nlp/coral_embeddings.md`

### 2. CoralTextClassifier
- **Fichier**: `coral/nlp/classifiers/text_classifier.py`
- **Fonctionnalités**: Classification de texte, batch classification, top-k
- **Documentation**: `docs/nlp/coral_text_classifier.md`

### 3. BM25Search
- **Fichier**: `coral/nlp/search/bm25_search.py`
- **Fonctionnalités**: Indexation de documents, recherche, mise en évidence
- **Documentation**: `docs/nlp/bm25_search.md`

## Installation

```bash
# Installation depuis le dépôt
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Installation des dépendances
pip install -r requirements.txt
```

## Exemples d'utilisation

### Pipeline complet

```python
from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType
from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType as ClassifierModelType
from coral.nlp.search.bm25_search import BM25Search

# Générer des embeddings
embeddings = CoralEmbeddings(model_type=ModelType.SENTENCE_BERT)
embedding = embeddings.generate("Le chat noir dort sur le tapis")

# Classer un texte
classifier = CoralTextClassifier(model_type=ClassifierModelType.DISTILBERT)
result = classifier.classify("Ce produit est excellent !")

# Rechercher dans un corpus
search = BM25Search()
search.add_document("doc1", "Le chat noir dort sur le tapis")
results = search.search("chat noir")
```

## Performance

### Benchmarks

- **Embeddings**: ~100ms par texte
- **Classification**: ~50ms par texte
- **Recherche BM25**: ~0.1ms pour 1000 documents

### Optimisations

- **Memory pooling**: Réduit l'allocations mémoire
- **Batch processing**: Accélère la génération et la classification
- **Compression**: Réduit la taille des modèles

## Dépannage

### Problèmes courants

1. **Mémoire insuffisante**: Réduire les dimensions ou le batch_size
2. **Performances lentes**: Vérifier le clock et les dimensions
3. **Précision faible**: Vérifier les labels et les données d'entraînement

### Solutions

```python
# Réduire les dimensions
embeddings = CoralEmbeddings(dimensions=256)

# Réduire le batch
embeddings = CoralEmbeddings(batch_size=1)

# Vérifier les labels
classifier = CoralTextClassifier(labels=["positif", "négatif"])
```

## Contributions

Les contributions sont les bienvenues. Pour contribuer :

1. Fork le projet
2. Créer une branche pour votre feature
3. Commiter vos changements
4. Créer une Pull Request

## Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
