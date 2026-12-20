
import re
import json
from pathlib import Path


# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

# Chemin principal du projet
PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

# Fichier contenant les documents HTML extraits
INPUT_PATH = (
    PROJECT_PATH / "data" / "processed" / "documents.jsonl"
)

# Fichier contenant les documents nettoyés
OUTPUT_PATH = (
    PROJECT_PATH / "data" / "processed" / "cleaned_documents.jsonl"
)


# ============================================================
# 2. FONCTION DE NETTOYAGE DU TEXTE
# ============================================================

def clean_text(text):
    """
    Nettoyer le texte extrait des documents Python.

    Le nettoyage conserve les symboles et les exemples de code
    importants pour la compréhension technique.
    """

    # Normaliser les caractères Unicode
    text = text.replace("\u00a0", " ")

    # Supprimer les espaces inutiles autour des lignes
    lines = [
        line.strip()
        for line in text.splitlines()
    ]

    # Supprimer les lignes vides consécutives
    cleaned_lines = []

    for line in lines:

        # Conserver uniquement les lignes non vides
        if line:
            cleaned_lines.append(line)

    # Reconstituer le texte avec des séparations
    text = "\n".join(cleaned_lines)

    # Réduire les espaces multiples sans supprimer les retours
    text = re.sub(r"[ \t]+", " ", text)

    # Supprimer les caractères isolés de navigation
    text = re.sub(r"(?m)^[¶]+$", "", text)

    # Nettoyer les lignes vides restantes
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 3. TRAITEMENT PROGRESSIF DES DOCUMENTS
# ============================================================

def preprocess_documents():

    # Vérifier que le fichier source existe
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}"
        )

    # Créer le dossier de destination
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialiser les compteurs
    total_documents = 0
    processed_documents = 0

    # Lire et traiter les documents progressivement
    with open(INPUT_PATH, "r", encoding="utf-8") as input_file, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:

        for line in input_file:

            # Charger un document JSON
            document = json.loads(line)

            total_documents += 1

            # Nettoyer le contenu textuel
            cleaned_text = clean_text(document["text"])

            # Ignorer les documents vides
            if not cleaned_text:
                continue

            # Mettre à jour le texte nettoyé
            document["text"] = cleaned_text

            # Sauvegarder le document avec ses métadonnées
            output_file.write(
                json.dumps(
                    document,
                    ensure_ascii=False
                ) + "\n"
            )

            # Écrire progressivement sur le disque
            output_file.flush()

            processed_documents += 1

    # Afficher le bilan du preprocessing
    print("========== PREPROCESSING SUMMARY ==========")
    print("Documents lus :", total_documents)
    print("Documents nettoyés :", processed_documents)
    print("Documents ignorés :", total_documents - processed_documents)
    print("Fichier sauvegardé :", OUTPUT_PATH)


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":
    preprocess_documents()
