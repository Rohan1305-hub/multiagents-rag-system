<<<<<<< HEAD
# Multiagent-RAG

Minimal multi-agent retrieval-augmented generation (RAG) pipeline for querying PDF/URL sources.

## Features
- Source ingestion from PDF or URL
- Chunking + embeddings + FAISS retrieval
- Generation + summarization + verification stages
- Retry path for low-confidence responses

## Project Structure
- `app.py` - CLI entrypoint
- `agents/` - retrieval, generation, summarization, verification, orchestration
- `utils/` - loading, chunking, embeddings, llm placeholder
- `vectorstore/` - vector index creation and cache handling

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Configure environment variables in `.env`:
   - `HUGGINGFACEHUB_API_TOKEN=<your_token>`

## Run
- `python app.py`

## Usage
1. Choose source type: `pdf` or `url`
2. Provide source path/URL
3. Ask questions in loop (`exit` to quit)

## Notes
- The app validates required config and source inputs before running.
- Retrieved indexes are cached by source to reduce repeated indexing cost.
=======
# multiagent-rag-system
>>>>>>> 3bef41d2dd9bce69e1029dc050e2e9fdb0757b5f
