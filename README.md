# Customer Support Chatbot

## Project Overview

This project implements an intelligent customer support chatbot
using Retrieval-Augmented Generation (RAG).

The chatbot uses Python documentation as its knowledge base.
It retrieves relevant passages, reranks them and generates
answers using a Large Language Model.

## Main Features

- Document loading and preprocessing
- Text chunking
- Semantic embeddings
- FAISS vector search
- Cross-encoder reranking
- LLM-based answer generation
- Confidence and uncertainty handling
- Streamlit user interface
- Evaluation of retrieval and answer status

## Architecture

1. Document loading
2. Text preprocessing
3. Chunking
4. Embedding generation
5. FAISS vector indexing
6. Passage retrieval
7. Cross-encoder reranking
8. Answer generation with Groq
9. Confidence and status evaluation

## Technologies

- Python
- Streamlit
- Sentence Transformers
- FAISS
- Cross-Encoder
- Groq API
- NumPy
- Pandas

## Project Structure

```text
customer-support-chatbot/
├── app.py
├── customer_support_chatbot.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── documents/
│   └── processed/
├── vectorstore/
├── src/
└── evaluation/
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd customer-support-chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

The chatbot requires a Groq API key.

Set the environment variable:

```bash
export GROQ_API_KEY="your_api_key"
```

On Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_api_key"
```

Never publish your real API key in the repository.

## Run the Application

```bash
streamlit run app.py
```

## Evaluation

The project includes evaluation files covering:

- Retrieval and reranking performance
- Confidence classification
- Uncertain answers
- Escalation decisions
- Final status evaluation

## Notebook

The notebook `customer_support_chatbot.ipynb` contains the
project development and experimentation workflow.

## Author

Manel Garmachi

Ranim Cherif

Academic Year: 2026–2027
