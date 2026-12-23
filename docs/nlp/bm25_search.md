# BM25Search - Documentation Utilisateur

## Vue d'ensemble

`BM25Search` fournit un moteur de recherche BM25 optimisé pour le Coral Edge TPU. Il permet d'indexer des documents et d'effectuer des recherches de texte rapide.

## Installation

```python
from coral.nlp.search.bm25_search import BM25Search, BM25Config
```

## Utilisation de base

```python
# Créer une instance
search = BM25Search()

# Ajouter des documents
search.add_document("doc1", "Le chat noir dort sur le tapis")
search.add_document("doc2", "Le chien blanc court dans le jardin")

# Rechercher
results = search.search("chat noir")
```

## Fonctionnalités principales

### 1. Indexation de documents

```python
# Ajouter un document
search.add_document("doc1", "Le chat noir dort sur le tapis")

# Ajouter plusieurs documents
documents = [
    ("doc1", "Le chat noir dort sur le tapis"),
    ("doc2", "Le chien blanc court dans le jardin"),
    ("doc3", "Le chat noir et le chien jouent")
]

for doc_id, text in documents:
    search.add_document(doc_id, text)
```

### 2. Recherche

```python
# Recherche simple
results = search.search("chat noir")

# Recherche avec top_k
results = search.search("chat noir", top_k=5)

# Recherche avec seuil
results = search.search("chat noir", threshold=0.5)
```

### 3. Mise en évidence des termes

```python
# Recherche avec mise en évidence
results = search.search_and_highlight("chat noir", top_k=3)
for doc_id, score, terms in results:
    print(f"{doc_id}: {score:.3f} (termes: {terms})")
```

### 4. Gestion des documents

```python
# Récupérer un document
doc_stats = search.get_document("doc1")

# Supprimer un document
search.remove_document("doc1")
```

## Configuration

### Paramètres disponibles

- `k1`: Paramètre de saturation de la fréquence (défaut: 1.5)
- `b`: Paramètre de normalisation de la longueur (défaut: 0.75)
- `eps`: Paramètre de régularisation (défaut: 0.25)
- `max_query_length`: Longueur maximale de la requête (défaut: 10)
- `max_doc_length`: Longueur maximale du document (défaut: 1000)

### Exemple de configuration

```python
config = BM25Config(
    k1=2.0,
    b=0.5,
    eps=0.25,
    max_query_length=5,
    max_doc_length=500
)

search = BM25Search(config=config)
```

## Performance

- **Indexation**: ~1ms par document
- **Recherche**: ~0.1ms pour 1000 documents
- **Mise en évidence**: ~0.2ms pour 1000 documents

## Exemples d'utilisation

### Recherche simple

```python
results = search.search("chat noir")
for doc_id, score in results:
    print(f"{doc_id}: {score:.3f}")
```

### Recherche avec mise en évidence

```python
results = search.search_and_highlight("chat noir", top_k=3)
for doc_id, score, terms in results:
    print(f"{doc_id}: {score:.3f} (termes: {terms})")
```

### Statistiques

```python
stats = search.get_stats()
print(f"Documents: {stats['total_documents']}")
print(f"Termes uniques: {stats['unique_terms']}")
```

## Bonnes pratiques

1. **Utiliser des documents cohérents**: Éviter les documents trop courts ou trop longs
2. **Optimiser les paramètres**: Ajuster k1 et b selon le corpus
3. **Indexer par batch**: Accélère l'indexation pour de grands volumes
4. **Supprimer les documents obsolètes**: Réduit la mémoire et améliore la précision

## Dépannage

### Problèmes courants

1. **Recherche trop lente**: Réduire le nombre de documents
2. **Précision faible**: Vérifier les paramètres k1 et b
3. **Mémoire insuffisante**: Réduire max_doc_length

### Solutions

```python
# Réduire la taille des documents
config = BM25Config(max_doc_length=500)

# Ajuster les paramètres
config = BM25Config(k1=1.2, b=0.6)

# Réduire le nombre de documents
search.remove_document("doc1")
```
