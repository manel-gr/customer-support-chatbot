
import json
import numpy as np
import faiss

from pathlib import Path


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

# Fichier des embeddings
EMBEDDINGS_PATH = (
    PROJECT_PATH / "data/processed/embeddings.npy"
)

# Fichier des chunks
CHUNKS_PATH = (
    PROJECT_PATH / "data/processed/chunks.jsonl"
)

# Dossier de sauvegarde de l'index FAISS
VECTORSTORE_PATH = PROJECT_PATH / "vectorstore"

# Fichier final de l'index
INDEX_PATH = VECTORSTORE_PATH / "python_faiss.index"


# =====================================================
# 2. CHARGEMENT DES DONNEES
# =====================================================

def load_data():

    print("Chargement des embeddings...")

    embeddings = np.load(EMBEDDINGS_PATH)

    print("Forme des embeddings :", embeddings.shape)

    print("\nChargement des chunks...")

    chunks = []

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    print("Nombre de chunks :", len(chunks))

    # Vérifier que chaque chunk possède son embedding
    if len(chunks) != len(embeddings):
        raise ValueError(
            "Erreur : le nombre de chunks ne correspond pas "
            "au nombre d'embeddings."
        )

    return embeddings, chunks


# =====================================================
# 3. CREATION DE L'INDEX FAISS
# =====================================================

def create_faiss_index():

    embeddings, chunks = load_data()

    # Nombre de dimensions de chaque vecteur
    dimension = embeddings.shape[1]

    print("\nCréation de l'index FAISS...")

    # IndexFlatIP utilise le produit scalaire.
    # Avec des vecteurs normalisés, il correspond
    # à la similarité cosinus.
    index = faiss.IndexFlatIP(dimension)

    # Ajouter tous les embeddings à l'index
    index.add(embeddings)

    # Créer le dossier de sauvegarde s'il n'existe pas
    VECTORSTORE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Sauvegarder l'index sur Google Drive
    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    print("\n========== FAISS SUMMARY ==========")

    print("Nombre de vecteurs :", index.ntotal)
    print("Dimensions :", index.d)
    print("Type d'index :", type(index).__name__)

    print("\nIndex sauvegardé :", INDEX_PATH)

    return index, chunks


# =====================================================
# 4. EXECUTION
# =====================================================

if __name__ == "__main__":

    create_faiss_index()
