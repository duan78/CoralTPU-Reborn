"""Exemple d'utilisation des embeddings"""

from coral.nlp.embeddings.coral_embeddings import CoralEmbeddings, ModelType

def main():
    """Exemple d'utilisation des embeddings"""
    
    # Créer l'embeddings
    embeddings = CoralEmbeddings(
        model_type=ModelType.SENTENCE_BERT,
        dimensions=384,
        normalize=True
    )
    
    # Générer des embeddings
    texts = [
        "Bonjour, comment ça va ?",
        "Le chat noir dort sur le tapis",
        "Le chien blanc court dans le jardin",
        "La souris grise mange du fromage"
    ]
    
    print("Génération des embeddings...")
    embeddings_batch = embeddings.generate_batch(texts)
    
    print(f"Shape du batch d'embeddings: {embeddings_batch.shape}")
    print(f"Premier embedding: {embeddings_batch[0][:5]}...")
    
    # Recherche sémantique
    query = "chat noir"
    print(f"\nRecherche pour '{query}':")
    
    results = embeddings.search(query, texts, top_k=3)
    for i, (idx, text, score) in enumerate(results, 1):
        print(f"  {i}. {text} (score: {score:.3f})")
    
    # Similarité
    text1 = "Bonjour, comment ça va ?"
    text2 = "Le chat noir dort sur le tapis"
    
    emb1 = embeddings.generate(text1)
    emb2 = embeddings.generate(text2)
    
    similarity = embeddings.cosine_similarity(emb1, emb2)
    print(f"\nSimilarité cosinus entre '{text1}' et '{text2}': {similarity:.3f}")

if __name__ == "__main__":
    main()
