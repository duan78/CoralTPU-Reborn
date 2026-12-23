"""Exemple d'utilisation du moteur de recherche BM25"""

from coral.nlp.search.bm25_search import BM25Search, BM25Config

def main():
    """Exemple d'utilisation du moteur de recherche BM25"""
    
    # Créer le moteur de recherche
    search = BM25Search(config=BM25Config(k1=1.5, b=0.75))
    
    # Ajouter des documents
    documents = [
        ("doc1", "Le chat noir dort sur le tapis"),
        ("doc2", "Le chien blanc court dans le jardin"),
        ("doc3", "Le chat noir et le chien blanc jouent"),
        ("doc4", "La souris grise mange du fromage"),
        ("doc5", "Le chat noir dort encore sur le tapis"),
        ("doc6", "Le chien et le chat sont amis"),
        ("doc7", "La souris et le chat se cachent"),
        ("doc8", "Le chat noir est un animal domestique")
    ]
    
    print("Ajout des documents...")
    for doc_id, text in documents:
        search.add_document(doc_id, text)
        print(f"  Document {doc_id}: {text}")
    
    # Rechercher
    queries = [
        "chat noir",
        "souris grise",
        "chien blanc",
        "animal domestique"
    ]
    
    print("\nRecherches:")
    for query in queries:
        print(f"\nRequête: '{query}'")
        
        # Recherche simple
        results = search.search(query, top_k=3)
        print("  Résultats:")
        for i, (doc_id, score) in enumerate(results, 1):
            print(f"    {i}. {doc_id} (score: {score:.3f})")
        
        # Recherche avec mise en évidence
        results_highlight = search.search_and_highlight(query, top_k=3)
        print("  Avec mise en évidence:")
        for i, (doc_id, score, terms) in enumerate(results_highlight, 1):
            print(f"    {i}. {doc_id} (score: {score:.3f}, termes: {terms})")
    
    # Statistiques
    print("\nStatistiques de l'index:")
    stats = search.get_stats()
    print(f"  Documents: {stats['total_documents']}")
    print(f"  Termes: {stats['total_terms']}")
    print(f"  Termes uniques: {stats['unique_terms']}")
    print(f"  Longueur moyenne: {stats['average_doc_length']:.1f}")
    
    # Récupération de document
    print("\nDétails du document doc1:")
    doc_stats = search.get_document("doc1")
    if doc_stats:
        for term, count in doc_stats.items():
            print(f"  {term}: {count}")

if __name__ == "__main__":
    main()
