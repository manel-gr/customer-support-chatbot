
import json
from pathlib import Path
from transformers import AutoTokenizer


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Définir le chemin principal du projet
PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

# Définir le fichier des documents nettoyés
INPUT_PATH = (
    PROJECT_PATH / "data" / "processed"
    / "cleaned_documents.jsonl"
)

# Définir le fichier de sortie des chunks
OUTPUT_PATH = (
    PROJECT_PATH / "data" / "processed"
    / "chunks.jsonl"
)

# Définir le modèle d'embeddings choisi
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Définir les paramètres de découpage
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30

# Vérifier la cohérence des paramètres
assert CHUNK_OVERLAP < CHUNK_SIZE


# ============================================================
# 2. CHARGEMENT DU TOKENIZER
# ============================================================

# Charger le tokenizer du modèle
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Récupérer la limite de séquence du modèle
print("Longueur maximale du modèle :",
      tokenizer.model_max_length)


# ============================================================
# 3. FONCTION DE DECOUPAGE
# ============================================================

def split_into_chunks(text):
    """
    Découper un texte en passages de 200 tokens
    avec un chevauchement de 30 tokens.
    """

    # Tokeniser le document complet sans le tronquer
    # verbose=False évite les avertissements de longueur
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    # Récupérer les identifiants des tokens
    tokens = encoded["input_ids"]

    # Initialiser la liste des passages
    chunks = []

    # Calculer le déplacement entre deux passages
    step = CHUNK_SIZE - CHUNK_OVERLAP

    # Parcourir les tokens par fenêtres successives
    for start in range(0, len(tokens), step):

        # Définir la fin du passage
        end = start + CHUNK_SIZE

        # Extraire les tokens du passage
        chunk_tokens = tokens[start:end]

        # Arrêter si le passage est vide
        if not chunk_tokens:
            break

        # Convertir les tokens en texte
        chunk_text = tokenizer.decode(
            chunk_tokens,
            skip_special_tokens=True
        )

        # Ajouter le passage à la liste
        chunks.append(chunk_text)

        # Arrêter lorsque tous les tokens sont traités
        if end >= len(tokens):
            break

    return chunks


# ============================================================
# 4. GENERATION DES CHUNKS
# ============================================================

def create_chunks():

    # Vérifier l'existence du fichier source
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}"
        )

    # Créer le dossier de sortie
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialiser les compteurs
    total_documents = 0
    total_chunks = 0
    oversized_chunks = 0

    # Ouvrir les fichiers source et destination
    with open(INPUT_PATH, "r", encoding="utf-8") as input_file, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:

        # Traiter les documents un par un
        for line in input_file:

            # Charger le document JSON
            document = json.loads(line)

            total_documents += 1

            # Récupérer le texte et les métadonnées
            text = document["text"]
            metadata = document["metadata"]

            # Découper le document
            chunks = split_into_chunks(text)

            # Enregistrer chaque chunk
            for chunk_index, chunk_text in enumerate(chunks):

                # Calculer le nombre réel de tokens
                chunk_token_count = len(
                    tokenizer(
                        chunk_text,
                        add_special_tokens=False,
                        verbose=False
                    )["input_ids"]
                )

                # Vérifier la taille du passage
                if chunk_token_count > CHUNK_SIZE:
                    oversized_chunks += 1

                # Construire le dictionnaire du chunk
                chunk_data = {
                    "chunk_id": f"{total_documents}_{chunk_index}",
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                        "chunk_size": chunk_token_count
                    }
                }

                # Écrire le passage dans le fichier JSONL
                output_file.write(
                    json.dumps(
                        chunk_data,
                        ensure_ascii=False
                    ) + "\n"
                )

                # Sauvegarder progressivement
                output_file.flush()

                total_chunks += 1

    # Afficher le bilan final
    print("\n========== CHUNKING SUMMARY ==========")
    print("Documents traités :", total_documents)
    print("Chunks générés :", total_chunks)
    print("Taille cible :", CHUNK_SIZE, "tokens")
    print("Overlap :", CHUNK_OVERLAP, "tokens")
    print("Chunks dépassant la taille cible :", oversized_chunks)
    print("Fichier sauvegardé :", OUTPUT_PATH)


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":
    create_chunks()
