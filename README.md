# Document RAG Chatbot

A Streamlit chatbot that answers questions from uploaded PDF or TXT documents using embeddings and a local language model.

## Features

- PDF and TXT document upload
- Recursive text chunking
- Hugging Face embeddings
- FAISS vector search
- Retrieval-based question answering
- Related YouTube video recommendations
- Source chunk previews

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the required embedding and language models, so an internet connection may be required.
