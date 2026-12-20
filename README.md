# Document RAG Chatbot

A Streamlit application that answers questions from uploaded PDF or TXT documents using retrieval-augmented generation (RAG).

The app extracts document text, splits it into chunks, creates embeddings with Hugging Face, stores the embeddings in FAISS, retrieves relevant context, and generates an answer with a local text-generation model.

## Features

- Upload PDF or TXT documents
- Extract and preview document text
- Split documents into overlapping chunks
- Generate embeddings with Hugging Face
- Search relevant context with FAISS
- Answer questions using a local language model
- Display source document chunks
- Recommend related YouTube videos

## Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- Hugging Face Embeddings
- FAISS
- PyPDF
- YouTube Search Python

## Project Structure

```text
rag-chatbot/
├── app.py                  # Streamlit application
├── requirements.txt        # Python dependencies
└── rag-chatbot (2).zip     # Archived project source
```

## Prerequisites

- Python 3.9 or newer
- Internet access for downloading the embedding and language models on the first run
- At least 4 GB of RAM recommended

## Installation

Clone the repository:

```bash
git clone https://github.com/manikantavinay/rag-chatbot.git
cd rag-chatbot
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit, typically:

```text
http://localhost:8501
```

## Usage

1. Upload a PDF or TXT document.
2. Review the extracted text preview if needed.
3. Wait for chunking, embeddings, and model initialization to finish.
4. Enter a question in the text field.
5. View the generated answer, source chunks, and related YouTube recommendations.

## How It Works

1. The uploaded document is read and converted to plain text.
2. Text is divided into 500-character chunks with 100-character overlap.
3. Hugging Face generates embeddings for each chunk.
4. FAISS stores and searches the embeddings.
5. Relevant chunks are retrieved for the user's question.
6. `distilgpt2` generates a response using the retrieved context.

## Model Notes

The app uses `distilgpt2` as a local demonstration model. It is a general text-generation model rather than a retrieval-optimized instruction model, so answers may not always be accurate or directly grounded in the document.

For more reliable answers, consider replacing DistilGPT-2 with an instruction-tuned model or using a hosted generation API.

## Limitations

- Scanned PDFs are not supported unless they contain extractable text
- Large documents may require significant memory and processing time
- Answer quality depends on retrieval quality and the selected language model
- The YouTube recommendation step requires external network access
- Uploaded document embeddings are rebuilt for each session

## Possible Improvements

- Add persistent vector indexes
- Support PDF page and source citations
- Use an instruction-tuned language model
- Cache embeddings and loaded models
- Add configurable chunk size and retrieval settings
- Add chat history and multi-file support
- Add automated tests and model evaluation
- Restrict YouTube recommendations and make them optional

## License

No license is currently specified. Add a license before using this project for public distribution or reuse.
