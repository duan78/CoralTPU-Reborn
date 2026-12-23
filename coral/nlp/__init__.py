"""
Module NLP pour CoralTPU-Reborn

Fournit des fonctionnalités d'embeddings, de classification de texte
et de recherche pour le Coral Edge TPU.
"""

from . import embeddings
from . import classifiers
from . import search

__all__ = ['embeddings', 'classifiers', 'search']
