
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

# Fichier contenant les chunks générés précédemment
CHUNKS_PATH = PROJECT_PATH / "data/processed/chunks.jsonl"

# Dossier de sauvegarde des embeddings
OUTPUT_PATH = PROJECT_PATH / "data/processed/embeddings.npy"

# Modèle utilisé pour transformer les textes en vecteurs
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Nombre de chunks traités simultanément
BATCH_SIZE = 32


# =====================================================
# 2. CHARGEMENT DES CHUNKS
# =====================================================

def load_chunks():

    chunks = []

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

        for line in file:

            # Chaque ligne contient un chunk au format JSON
            chunk = json.loads(line)

            chunks.append(chunk)

    print("Nombre de chunks chargés :", len(chunks))

    return chunks


# =====================================================
# 3. GENERATION DES EMBEDDINGS
# =====================================================

def generate_embeddings():

    print("Chargement du modèle...")

    model = SentenceTransformer(MODEL_NAME)

    # Vérification de la limite effective du modèle
    print("Limite du modèle :", model.max_seq_length)

    # Chargement des chunks
    chunks = load_chunks()

    # Extraction des textes
    texts = [chunk["text"] for chunk in chunks]

    print("\nDébut de la génération des embeddings...")

    # Transformation des textes en vecteurs numériques
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Conversion en float32 pour limiter l'espace mémoire
    embeddings = embeddings.astype(np.float32)

    # Sauvegarde des vecteurs dans Google Drive
    np.save(OUTPUT_PATH, embeddings)

    # Affichage des informations principales
    print("\n========== EMBEDDINGS SUMMARY ==========")

    print("Nombre de chunks :", len(texts))
    print("Forme des embeddings :", embeddings.shape)
    print("Type des données :", embeddings.dtype)
    print("Norme du premier vecteur :",
          round(float(np.linalg.norm(embeddings[0])), 4))

    print("\nFichier sauvegardé :", OUTPUT_PATH)

    return embeddings


# =====================================================
# 4. EXECUTION
# =====================================================

if __name__ == "__main__":

    generate_embeddings()
