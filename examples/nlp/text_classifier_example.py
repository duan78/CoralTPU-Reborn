"""Exemple d'utilisation de la classification de texte"""

from coral.nlp.classifiers.text_classifier import CoralTextClassifier, ModelType

def main():
    """Exemple d'utilisation de la classification de texte"""
    
    # Créer le classifieur
    classifier = CoralTextClassifier(
        model_type=ModelType.DISTILBERT,
        labels=["positif", "négatif", "neutre"]
    )
    
    # Classer des textes
    texts = [
        "Ce produit est excellent !",
        "Je suis déçu par ce produit",
        "Le produit arrive demain",
        "C'est une bonne idée",
        "Je n'aime pas du tout"
    ]
    
    print("Classification de textes...")
    for text in texts:
        result = classifier.classify(text)
        print(f"\nTexte: {text}")
        print(f"  Résultat: {result}")
        
        # Top-3
        top_k = classifier.get_top_k(text, k=3)
        print(f"  Top-3: {top_k}")
    
    # Classification en batch
    print("\nClassification en batch:")
    results = classifier.classify_batch(texts)
    for i, result in enumerate(results):
        print(f"  Texte {i+1}: {result}")

if __name__ == "__main__":
    main()
