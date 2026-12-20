
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer
import json


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

INDEX_PATH = PROJECT_PATH / "vectorstore/python_faiss.index"

CHUNKS_PATH = PROJECT_PATH / "data/processed/chunks.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Nombre de passages candidats à récupérer
TOP_K = 10


# =====================================================
# 2. CHARGEMENT DES RESSOURCES
# =====================================================

def load_retrieval_resources():

    print("Chargement du modèle d'embedding...")

    model = SentenceTransformer(MODEL_NAME)

    print("Chargement de l'index FAISS...")

    index = faiss.read_index(str(INDEX_PATH))

    print("Chargement des chunks...")

    chunks = []

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    # Vérifier la correspondance entre les vecteurs et les chunks
    if index.ntotal != len(chunks):
        raise ValueError(
            "Erreur : l'index FAISS et les chunks ne correspondent pas."
        )

    print("\nRessources chargées avec succès.")
    print("Nombre de vecteurs :", index.ntotal)

    return model, index, chunks


# =====================================================
# 3. RECHERCHE MULTI-PASSAGE
# =====================================================

def retrieve_passages(question, model, index, chunks, top_k=TOP_K):

    # Transformer la question en vecteur
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    # Limiter le nombre de résultats disponibles
    top_k = min(top_k, index.ntotal)

    # Rechercher les passages les plus similaires
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        # Les métadonnées sont stockées dans le dictionnaire "metadata"
        metadata = chunk.get("metadata", {})

        result = {
            "chunk_id": chunk.get("chunk_id", str(idx)),
            "score": float(score),
            "text": chunk.get("text", ""),
            "title": metadata.get("title", "Titre inconnu"),
            "source": metadata.get("source", ""),
            "category": metadata.get("category", ""),
            "path": metadata.get("path", ""),
            "chunk_index": metadata.get("chunk_index", -1)
        }

        results.append(result)

    return results


# =====================================================
# 4. AFFICHAGE DES RESULTATS
# =====================================================

def display_results(question, results):

    print("\n========== QUESTION ==========")
    print(question)

    print("\n========== PASSAGES RETROUVES ==========")

    for rank, result in enumerate(results, start=1):

        print(f"\n--- Passage {rank} ---")

        print("Chunk ID :", result["chunk_id"])
        print("Score :", round(result["score"], 4))
        print("Titre :", result["title"])
        print("Catégorie :", result["category"])
        print("Source :", result["source"])
        print("Index du chunk :", result["chunk_index"])

        print("\nContenu :")
        print(result["text"][:700])

        print("\n" + "-" * 60)


# =====================================================
# 5. EXECUTION
# =====================================================

if __name__ == "__main__":

    model, index, chunks = load_retrieval_resources()

    question = "How do I handle exceptions in Python?"

    results = retrieve_passages(
        question,
        model,
        index,
        chunks,
        top_k=TOP_K
    )

    display_results(question, results)
