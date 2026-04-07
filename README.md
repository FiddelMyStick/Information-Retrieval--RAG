# RAG (Retrieval Augmented Generation) System

A complete implementation of a RAG system for document-based question answering using LangChain, OpenAI, and ChromaDB.

## Features

- **Document Loading**: Support for PDF files (single or directory)
- **Intelligent Chunking**: Uses tiktoken for accurate token-based splitting
- **Vector Embeddings**: OpenAI Ada-002 embeddings for semantic search
- **Persistent Storage**: ChromaDB vector database with disk persistence
- **Web Interface**: Streamlit app for easy document upload and Q&A
- **Evaluation**: LLM-as-a-judge evaluation system

## Project Structure

```
├── RAGMe.ipynb          # Clean implementation with explanations
├── rag.py              # Streamlit web application
├── pyproject.toml      # Project dependencies
├── .env                # Environment variables (API keys)
├── store/              # ChromaDB vector database
└── pdfs/               # Directory for PDF documents
```

## Setup

### Prerequisites
- Python 3.11+
- Conda environment (recommended)
- Or you can adjust and use UV if you want

### Installation

1. **Clone or download the project**

2. **Install dependencies:**
   ```bash
   # Using UV (recommended)
   pip install uv
   uv venv
   uv pip install -e .

   # Or using pip
   While going over scripts & cells, install dependencies accordingly
   ```
   # OR

   ```bash
   # Using miniconda (this is more stable)
   activate/create env
   pip install -r requirements.txt.
   ```
   # Or using pip
   pip 


3. **Set up environment variables:**
   Create a `.env` file with your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-proj-your-key-here
   ```

## Usage

### Option 1: Jupyter Notebook (Development/Testing)

Run the notebook to test RAG components:

```bash
jupyter notebook RAGMe.ipynb
```

The notebook covers:
- Document loading and chunking
- Vector database creation
- Retrieval testing
- Answer generation
- System evaluation

### Option 2: Streamlit Web App (Production)

Launch the web interface:

```bash
streamlit run rag.py
```

Features:
- Upload PDF documents via sidebar
- Ask questions in natural language
- Get answers based on document content
- Automatic vector database creation

## How RAG Works

1. **Indexing**: Documents are loaded, chunked, and converted to vector embeddings
2. **Retrieval**: User queries are embedded and matched against document chunks
3. **Generation**: Relevant chunks + query are fed to LLM to generate answers
4. **Evaluation**: System quality is assessed using LLM-as-a-judge

## Configuration

### Chunking Parameters
- `chunk_size`: 300 tokens (adjust based on document type)
- `chunk_overlap`: 20 tokens (maintains context continuity)

### Retrieval Settings
- `k`: 5 (number of chunks to retrieve)
- `search_type`: 'similarity' (cosine similarity search)

### Model Settings
- Embeddings: `text-embedding-ada-002`
- LLM: `gpt-4o` with temperature 0

## Evaluation

The system includes automated evaluation using:
- **Groundedness**: Ensures answers come from context only
- **Relevance**: Checks if retrieved chunks are pertinent
- **Accuracy**: Validates factual correctness

## Troubleshooting

### Common Issues

1. **"Runtime hasn't been created" in Streamlit**
   - Run with `streamlit run rag.py`, not `python rag.py`

2. **Missing API key**
   - Ensure `.env` file exists with `OPENAI_API_KEY=sk-...` Or diff embedder if you have a local one

3. **No retriever error**
   - Upload PDFs and click "Submit" BEFORE asking questions

4. **Poor retrieval quality**
   - Adjust chunk size or try different embedding models

## Dependencies

- `langchain`: RAG framework
- `langchain-openai`: OpenAI integrations
- `chromadb`: Vector database
- `streamlit`: Web interface
- `pypdf`: PDF processing
- `python-dotenv`: Environment management

## Streamlit App (`rag.py`) - Web Interface Deep Dive

The `rag.py` file contains a sleek Streamlit web application that brings our RAG system to life with a user-friendly interface. Here's how it works:

### Key Components:

**Setup & Imports**
```python
import os
import streamlit as st
from PyPDF2 import PdfReader
# ... other imports
```

**UI Design**
- Clean, wide layout with sidebar for document management
- Optional logo display (place `rag.png` in project root)
- File uploader supporting multiple PDFs
- Real-time question input

**Document Processing**
- Reads PDF content page by page
- Splits into chunks using tiktoken encoder
- Creates embeddings and vector database on-the-fly

**Q&A Engine**
- Retrieves relevant context for each question
- Generates answers using GPT-4 with custom prompts
- Handles edge cases (no retriever ready, unrelated questions)

### User Flow:
1. **Upload PDFs** → Click "Submit" → Vector DB created
2. **Ask Questions** → Context retrieved → Answer generated
3. **Repeat** for different queries

### Error Handling:
- Graceful handling of missing logo image
- Warning when retriever isn't ready yet
- Prevents crashes from invalid inputs

### Screenshots Section:
*See image 'Capture_streamlit.PNG' to have an idea of what the streamlit rag.py output is like*

---

## Performance Tips

- **Chunk Size**: 300 tokens balances context and precision
- **Overlap**: 20 tokens prevents information loss at boundaries
- **Top-K**: 5 chunks provide sufficient context without noise
- **Model**: GPT-4o offers best accuracy for complex queries

## Future Enhancements

- Add conversation memory
- Support for different document types
- Batch processing for large document sets
- Advanced evaluation metrics
- Multi-language support
