
from sentence_transformers import CrossEncoder

# =====================================================
# 1. CONFIGURATION
# =====================================================

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Nombre de passages conservés après le re-ranking
TOP_N = 5


# =====================================================
# 2. CHARGEMENT DU CROSS-ENCODER
# =====================================================

def load_reranker():

    print("Chargement du Cross-Encoder...")

    reranker = CrossEncoder(RERANKER_NAME)

    print("Cross-Encoder chargé avec succès.")

    return reranker


# =====================================================
# 3. RE-RANKING DES PASSAGES
# =====================================================

def rerank_passages(question, results, reranker, top_n=TOP_N):

    if not results:
        return []

    # Construire les paires question / passage
    pairs = [
        (question, result["text"])
        for result in results
    ]

    print("\nCalcul des scores du Cross-Encoder...")

    # Calculer la pertinence de chaque passage
    scores = reranker.predict(
        pairs,
        show_progress_bar=True
    )

    # Associer chaque score au passage correspondant
    reranked_results = []

    for result, score in zip(results, scores):

        # Copier le résultat pour conserver les scores FAISS
        updated_result = result.copy()

        # Ajouter le score du Cross-Encoder
        updated_result["rerank_score"] = float(score)

        reranked_results.append(updated_result)

    # Trier les passages selon le score du Cross-Encoder
    reranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    # Conserver les meilleurs passages
    return reranked_results[:top_n]


# =====================================================
# 4. AFFICHAGE DES RESULTATS
# =====================================================

def display_reranked_results(question, results):

    print("\n========== QUESTION ==========")
    print(question)

    print("\n========== RESULTATS APRES RE-RANKING ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\n--- Nouveau classement : {rank} ---")

        print("Chunk ID :", result["chunk_id"])

        print("Score FAISS :", round(result["score"], 4))

        print(
            "Score Cross-Encoder :",
            round(result["rerank_score"], 4)
        )

        print("Titre :", result["title"])
        print("Catégorie :", result["category"])
        print("Source :", result["source"])

        print("\nContenu :")
        print(result["text"][:700])

        print("\n" + "-" * 60)
