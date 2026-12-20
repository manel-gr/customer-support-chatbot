
import os
import sys
import json
import uuid
import streamlit as st

from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_PATH = "/content/drive/MyDrive/customer-support-chatbot"
SRC_PATH = os.path.join(BASE_PATH, "src")

if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from retrieval import retrieve_passages
from reranking import rerank_passages

GROQ_MODEL = "openai/gpt-oss-20b"

st.set_page_config(
    page_title="Python Technical Support",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DESIGN CSS
# ============================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F5F7FB;
    color: #20232B;
}

[data-testid="stMain"] {
    background-color: #F5F7FB;
}

/* Main content */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
    max-width: 1150px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #20232B;
}

[data-testid="stSidebar"] * {
    color: #F1F3F5;
}

/* Sidebar buttons */
[data-testid="stSidebar"] .stButton > button {
    background-color: #2B2F38;
    color: #FFFFFF !important;
    border: 1px solid #414651;
    border-radius: 9px;
    text-align: left;
    min-height: 42px;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #383E49;
    border-color: #667085;
}

/* Main title */
.main-title {
    font-size: 32px;
    font-weight: 750;
    color: #20232B !important;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 15px;
    color: #667085 !important;
}

/* Status card */
.status-card {
    background-color: #FFFFFF;
    border: 1px solid #E5E9F0;
    border-radius: 12px;
    padding: 15px 18px;
    margin: 20px 0;
    color: #167B58 !important;
    font-weight: 600;
}

/* Welcome section */
.welcome-title {
    color: #20232B !important;
    font-size: 24px;
    font-weight: 700;
    margin-top: 30px;
}

.welcome-text {
    color: #667085 !important;
    font-size: 15px;
    line-height: 1.7;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: #FFFFFF;
    border: 1px solid #E7EAF0;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 15px;
}

/* Main text */
[data-testid="stMain"] p,
[data-testid="stMain"] li {
    color: #000000;
}

/* Chat input */
[data-testid="stChatInput"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE1E8;
    border-radius: 12px;
}

[data-testid="stChatInput"] textarea {
    color: #20232B !important;
    background-color: #FFFFFF !important;
}

/* Sources */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E5E9F0;
    border-radius: 10px;
}

/* Buttons */
.stButton > button {
    border-radius: 9px;
    font-weight: 500;
}

/* Divider */
hr {
    border-color: #E1E5EB;
}

/* Links */
a {
    color: #167B58 !important;
}


/* FORCE READABLE TEXT IN CHAT MESSAGES */
[data-testid="stChatMessage"],
[data-testid="stChatMessage"] *,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span {
    color: #20232B !important;
    -webkit-text-fill-color: #20232B !important;
}

/* FORCE READABLE SOURCES */
[data-testid="stExpander"],
[data-testid="stExpander"] *,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] p,
[data-testid="stExpander"] li,
[data-testid="stExpander"] span {
    color: #20232B !important;
    -webkit-text-fill-color: #20232B !important;
}

/* SOURCE EXPANDER BACKGROUND */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
}

/* CHAT INPUT */
[data-testid="stChatInput"] textarea {
    color: #20232B !important;
    -webkit-text-fill-color: #20232B !important;
    background-color: #FFFFFF !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #667085 !important;
    -webkit-text-fill-color: #667085 !important;
    opacity: 1 !important;
}

/* KEEP CODE BLOCKS READABLE */
[data-testid="stChatMessage"] pre,
[data-testid="stExpander"] pre {
    background-color: #F1F3F5 !important;
}

[data-testid="stChatMessage"] pre code,
[data-testid="stExpander"] pre code {
    color: #20232B !important;
    -webkit-text-fill-color: #20232B !important;
}


/* CODE BLOCKS */
[data-testid="stChatMessage"] pre {
    background-color: #F1F3F5 !important;
    border: 1px solid #D0D5DD !important;
}

[data-testid="stChatMessage"] pre code {
    color: #20232B !important;
    -webkit-text-fill-color: #20232B !important;
}

/* INLINE CODE */
[data-testid="stChatMessage"] code {
    color: #20232B !important;
    background-color: #E9EDF2 !important;
    -webkit-text-fill-color: #20232B !important;
}

/* STATUS BLOCK */
[data-testid="stChatMessage"] [data-testid="stAlert"] {
    background-color: #E8F5EE !important;
    color: #14532D !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CHARGEMENT DES MODELES ET DONNEES
# ============================================================

@st.cache_resource
def load_resources():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    cross_encoder = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    index_path = os.path.join(
        BASE_PATH,
        "vectorstore",
        "python_faiss.index"
    )

    index = faiss.read_index(index_path)

    chunks_path = os.path.join(
        BASE_PATH,
        "data",
        "processed",
        "chunks.jsonl"
    )

    chunks = []

    with open(chunks_path, "r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    return embedding_model, cross_encoder, index, chunks


# ============================================================
# 4. INITIALISATION GROQ
# ============================================================

@st.cache_resource
def load_groq_client():

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        try:
            from google.colab import userdata
            api_key = userdata.get("GROQ_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError("GROQ_API_KEY was not found.")

    return Groq(api_key=api_key)


# ============================================================
# 5. EVALUATION DES PREUVES ET GENERATION
# ============================================================

def evaluate_and_generate(question, passages, history, client):

    # Préparer le contexte documentaire
    context_parts = []

    for i, passage in enumerate(passages, start=1):

        context_parts.append(
            f"""
[S{i}]
Titre : {passage.get('title', 'Titre inconnu')}

Contenu :
{passage.get('text', '')}
"""
        )

    context = "\n\n".join(context_parts)

    # Préparer l'historique
    history_text = ""

    for message in history[-6:]:

        history_text += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )

    # Prompt
    prompt = f"""
You are a technical support chatbot specialized in Python 3.13.

Your task is to evaluate the documentation evidence
and answer the user's question.

DECISION RULES:

CONFIDENT:
The documentation contains enough relevant information
to answer the question accurately.

UNCERTAIN:
The passages are relevant but important information is missing.

ESCALATE:
The question is outside Python documentation scope
or the passages contain no useful information.

STRICT RULES:

1. Use ONLY the supplied documentation passages.
2. Never invent technical information.
3. Never use external knowledge.
4. Evaluate all passages together.
5. Cite important technical statements using [S1], [S2], etc.
6. Never invent citations.
7. Only cite passages that support the statement.
8. If UNCERTAIN or ESCALATE, leave answer empty.
9. Confidence must be between 0 and 1.
10. Be conservative.
11. Answer in the same language as the user's question.
12. Keep answers clear and educational.

Return ONLY a valid JSON object with exactly these fields:

{{
    "decision": "CONFIDENT, UNCERTAIN or ESCALATE",
    "confidence": 0.0,
    "reason": "Explanation",
    "missing_information": "Missing information",
    "answer": "Technical answer with citations or empty string"
}}

CONVERSATION HISTORY:
{history_text}

DOCUMENTATION PASSAGES:
{context}

CURRENT QUESTION:
{question}
"""

    # Un seul appel API
    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise technical assistant. "
                    "Return only a valid JSON object."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0,
        max_tokens=1200,
        response_format={"type": "json_object"}
    )

    result_text = response.choices[0].message.content

    if not result_text:
        raise ValueError("Réponse vide du service Groq.")

    result = json.loads(result_text)

    required_fields = [
        "decision",
        "confidence",
        "reason",
        "missing_information",
        "answer"
    ]

    if not all(field in result for field in required_fields):
        raise ValueError("Champs JSON manquants.")

    if result["decision"] not in [
        "CONFIDENT",
        "UNCERTAIN",
        "ESCALATE"
    ]:
        raise ValueError("Décision invalide.")

    result["confidence"] = float(result["confidence"])

    if not 0 <= result["confidence"] <= 1:
        raise ValueError("Score de confiance invalide.")

    return result


# ============================================================
# 6. PIPELINE RAG
# ============================================================

def chatbot_response(question, history, resources, client):

    embedding_model, cross_encoder, index, chunks = resources

    # Recherche FAISS
    retrieved = retrieve_passages(
        question,
        embedding_model,
        index,
        chunks,
        top_k=10
    )

    # Re-ranking Cross-Encoder
    reranked = rerank_passages(
        question,
        retrieved,
        cross_encoder,
        top_n=5
    )

    if not reranked:

        return {
            "decision": "ESCALATE",
            "confidence": 0.0,
            "reason": "Aucun passage pertinent trouvé.",
            "missing_information": "Documentation indisponible.",
            "answer": ""
        }, []

    # Evaluation et génération
    result = evaluate_and_generate(
        question,
        reranked,
        history,
        client
    )

    # Préparer les sources
    sources = []

    for i, passage in enumerate(reranked, start=1):

        sources.append({
            "id": f"S{i}",
            "title": passage.get("title", "Titre inconnu"),
            "source": passage.get("source", ""),
            "text": passage.get("text", ""),
            "faiss_score": passage.get("score", 0),
            "rerank_score": passage.get("rerank_score", 0)
        })

    return result, sources


# ============================================================
# 7. GESTION DE L'HISTORIQUE DES CONVERSATIONS
# ============================================================

if "conversations" not in st.session_state:

    first_id = str(uuid.uuid4())

    st.session_state.conversations = {

        first_id: {
            "title": "New conversation",
            "messages": []
        }
    }

    st.session_state.active_id = first_id


if "active_id" not in st.session_state:

    st.session_state.active_id = next(
        iter(st.session_state.conversations)
    )


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="font-size:22px;font-weight:750;">
            🤖 Python Support
        </div>
        <div style="color:#AEB5C2;font-size:13px;">
            Technical Documentation Assistant
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # New conversation
    if st.button(
        "＋  New conversation",
        use_container_width=True
    ):

        new_id = str(uuid.uuid4())

        st.session_state.conversations[new_id] = {
            "title": "New conversation",
            "messages": []
        }

        st.session_state.active_id = new_id

        st.rerun()

    st.markdown("### Conversation history")

    # Liste des conversations
    for conv_id, conversation in reversed(
        list(st.session_state.conversations.items())
    ):

        title = conversation["title"]

        if st.button(
            "💬  " + title[:35],
            key=f"conversation_{conv_id}",
            use_container_width=True
        ):

            st.session_state.active_id = conv_id
            st.rerun()

    st.divider()

    st.markdown("**DOCUMENTATION**")

    st.markdown("🐍 Python 3.13")

    st.caption("RAG · FAISS · Cross-Encoder")

    st.divider()

    st.caption("Python Technical Support Chatbot")


# ============================================================
# 9. INTERFACE PRINCIPALE
# ============================================================

active_conversation = st.session_state.conversations[
    st.session_state.active_id
]

messages = active_conversation["messages"]


# Header
st.markdown(
    """
    <div class="main-title">
        Python Technical Support
    </div>

    <div class="subtitle">
        Your intelligent assistant for Python 3.13 documentation
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 10. CHARGEMENT DES RESSOURCES
# ============================================================

try:

    with st.spinner("Loading resources..."):

        resources = load_resources()

        client = load_groq_client()

    st.markdown(
        """
        <div class="status-card">
            🟢 Chatbot is ready
        </div>
        """,
        unsafe_allow_html=True
    )

except Exception as e:

    st.error(f"Loading error: {str(e)}")
    st.stop()


# ============================================================
# 11. AFFICHAGE DU CHAT
# ============================================================

if not messages:

    st.markdown(
        """
        <div class="welcome-title">
            👋 Welcome!
        </div>

        <div class="welcome-text">
            Ask a question about Python 3.13.
            I will search the documentation
            and provide the relevant sources.
            <br><br>
            Your Python documentation assistant is ready.
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    for message in messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("decision"):

                decision = message["decision"]
                confidence = message["confidence"]

                if decision == "CONFIDENT":

                    st.success(
                        f"CONFIDENT · Confidence: {confidence:.0%}"
                    )

                elif decision == "UNCERTAIN":

                    st.warning(
                        f"UNCERTAIN · Confidence: {confidence:.0%}"
                    )

                elif decision == "ESCALATE":

                    st.error(
                        f"ESCALATE · Confidence: {confidence:.0%}"
                    )

                elif decision == "EVALUATION_ERROR":

                    st.error("Service indisponible.")

                # Sources documentaires
                if message.get("sources"):

                    with st.expander(
                        "📚 Retrieved documentation sources"
                    ):

                        for source in message["sources"]:

                            st.markdown(
                                f"**[{source['id']}] "
                                f"{source['title']}**"
                            )

                            st.caption(
                                f"FAISS : {source['faiss_score']:.4f} | "
                                f"Cross-Encoder : "
                                f"{source['rerank_score']:.4f}"
                            )

                            st.write(source["text"])

                            st.divider()


# ============================================================
# 12. ZONE DE SAISIE ET TRAITEMENT
# ============================================================

question = st.chat_input(
    "Ask your question about Python..."
)

if question:

    # Enregistrer la question
    messages.append({
        "role": "user",
        "content": question
    })

    # Générer le titre de conversation
    if active_conversation["title"] == "New conversation":

        active_conversation["title"] = question[:35]

    with st.chat_message("user"):
        st.markdown(question)

    # Conversation history précédent
    history = messages[:-1]

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the documentation and analyzing..."
        ):

            try:

                result, sources = chatbot_response(
                    question,
                    history,
                    resources,
                    client
                )

                decision = result["decision"]

                confidence = result["confidence"]

                # Réponse CONFIDENT
                if decision == "CONFIDENT":

                    answer = result["answer"]

                    st.markdown(answer)

                    st.success(
                        f"CONFIDENT · Confidence: {confidence:.0%}"
                    )

                # Réponse UNCERTAIN
                elif decision == "UNCERTAIN":

                    answer = (
                        "Je dispose de quelques informations pertinentes, "
                        "mais elles ne suffisent pas pour fournir une réponse fiable.\n\n"
                        f"**Raison :** {result['reason']}\n\n"
                        f"**Informations manquantes :** "
                        f"{result['missing_information']}"
                    )

                    st.markdown(answer)

                    st.warning(
                        f"UNCERTAIN · Confidence: {confidence:.0%}"
                    )

                # ESCALATE
                else:

                    answer = (
                        "Je ne dispose pas de la documentation nécessaire "
                        "pour répondre à cette question.\n\n"
                        "Veuillez contacter un membre de l'équipe support."
                    )

                    st.markdown(answer)

                    st.error(
                        f"ESCALATE · Confidence: {confidence:.0%}"
                    )

                # Enregistrer la réponse et les sources
                messages.append({
                    "role": "assistant",
                    "content": answer,
                    "decision": decision,
                    "confidence": confidence,
                    "sources": sources
                })

            except Exception as e:

                answer = (
                    "Le service est temporairement indisponible. "
                    "Veuillez réessayer plus tard."
                )

                st.error(answer)

                st.caption(f"Détail technique : {str(e)}")

                messages.append({
                    "role": "assistant",
                    "content": answer,
                    "decision": "EVALUATION_ERROR",
                    "confidence": 0.0,
                    "sources": []
                })

    st.rerun()
