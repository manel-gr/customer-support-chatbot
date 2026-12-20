
import json
from pathlib import Path
from bs4 import BeautifulSoup


# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

# Chemin principal du projet dans Google Drive
PROJECT_PATH = Path(
    "/content/drive/MyDrive/customer-support-chatbot"
)

# Chemin de la documentation Python téléchargée
DOCUMENTS_PATH = (
    PROJECT_PATH
    / "data"
    / "documents"
    / "python_docs"
    / "python-3.13-docs-html"
    / "python-3.13-docs-html"
)

# Fichier de sortie contenant les documents extraits
OUTPUT_PATH = PROJECT_PATH / "data" / "processed" / "documents.jsonl"


# ============================================================
# 2. EXTRACTION DU CONTENU HTML
# ============================================================

def extract_html_document(html_path, category):
    """
    Extraire le contenu technique d'une page HTML Python.

    Args:
        html_path: Chemin du fichier HTML.
        category: Catégorie du document.

    Returns:
        Dictionnaire contenant le texte et les métadonnées.
    """

    # Ouvrir le fichier HTML en lecture
    with open(html_path, "r", encoding="utf-8") as file:
        soup = BeautifulSoup(file, "html.parser")

    # Extraire le titre de la page
    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else html_path.stem
    )

    # Identifier le conteneur principal de documentation Sphinx
    content = soup.select_one("div.document")

    # Ignorer les pages sans contenu principal
    if content is None:
        return None

    # Supprimer les éléments de navigation inutiles
    unwanted_elements = [
        ".related",
        ".sphinxsidebar",
        ".footer",
        ".clearer",
        ".mobile-nav",
        ".menu-wrapper",
        ".language_switcher_placeholder",
        ".version_switcher_placeholder",
        ".inline-search"
    ]

    for selector in unwanted_elements:
        for element in content.select(selector):
            element.decompose()

    # Extraire le texte en conservant les séparations entre éléments
    text = content.get_text(separator="\n", strip=True)

    # Nettoyer les lignes vides et les espaces inutiles
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    cleaned_text = "\n".join(lines)

    # Ignorer les documents vides ou trop courts
    if len(cleaned_text) < 100:
        return None

    # Construire le document avec ses métadonnées
    return {
        "text": cleaned_text,
        "metadata": {
            "source": html_path.name,
            "title": title,
            "category": category,
            "format": "html",
            "path": str(html_path)
        }
    }


# ============================================================
# 3. CHARGEMENT PROGRESSIF DES DOCUMENTS
# ============================================================

def load_documents(categories=None):
    """
    Parcourir les catégories et enregistrer les documents
    progressivement dans un fichier JSONL.

    Cette méthode évite de conserver tous les textes en RAM.
    """

    # Définir les catégories à traiter
    if categories is None:
        categories = [
            "tutorial",
            "library",
            "reference",
            "faq"
        ]

    # Créer le dossier de sortie si nécessaire
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Compteurs pour le suivi de l'extraction
    total_files = 0
    extracted_files = 0
    skipped_files = 0

    # Ouvrir le fichier JSONL en mode écriture
    with open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:

        # Traiter chaque catégorie séparément
        for category in categories:

            category_path = DOCUMENTS_PATH / category

            # Vérifier l'existence du dossier
            if not category_path.exists():
                print(f"[WARNING] Dossier absent : {category}")
                continue

            # Récupérer les fichiers HTML de la catégorie
            html_files = sorted(
                category_path.rglob("*.html")
            )

            print(
                f"\nTraitement de {category} : "
                f"{len(html_files)} fichiers"
            )

            # Traiter chaque fichier individuellement
            for html_path in html_files:

                total_files += 1

                try:
                    document = extract_html_document(
                        html_path,
                        category
                    )

                    # Vérifier que le document contient du texte utile
                    if document is None:
                        skipped_files += 1
                        continue

                    # Écrire immédiatement le document dans JSONL
                    output_file.write(
                        json.dumps(
                            document,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    # Sauvegarder progressivement sur le disque
                    output_file.flush()

                    extracted_files += 1

                except Exception as error:
                    skipped_files += 1
                    print(
                        f"[ERROR] {html_path.name} : {error}"
                    )

            # Afficher le bilan de la catégorie
            print(
                f"[OK] {category} : "
                f"traitement terminé"
            )

    # Afficher le bilan final
    print("\n========== BILAN DE L'EXTRACTION ==========")
    print(f"Fichiers HTML parcourus : {total_files}")
    print(f"Documents extraits : {extracted_files}")
    print(f"Documents ignorés : {skipped_files}")
    print(f"Fichier de sortie : {OUTPUT_PATH}")


# ============================================================
# 4. EXECUTION DU PROGRAMME
# ============================================================

if __name__ == "__main__":

    # Lancer l'extraction des quatre catégories
    load_documents()
