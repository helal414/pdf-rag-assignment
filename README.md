# PDF RAG Assignment

Minimal PDF-based Retrieval-Augmented Generation (RAG) CLI built with LangChain, Gemini embeddings, Chroma, and OpenRouter.

**Final PDF used:** `data/rag.pdf`

## Project Overview

The application ingests a PDF, splits it into overlapping chunks, embeds those chunks with Gemini, stores them in a local Chroma vector store, retrieves the most relevant passages for a question, and sends the retrieved context to an OpenRouter chat model to produce an answer with source chunks.

## Architecture Flow

`PDF -> Chunking -> Embeddings -> Chroma -> Retrieval -> LLM -> Answer + Source Chunks`

- **PDF loading:** PyPDFLoader
- **Chunking:** RecursiveCharacterTextSplitter
- **Embeddings:** Gemini (`models/gemini-embedding-001`)
- **Vector store:** Chroma
- **Generation:** OpenRouter via OpenAI-compatible API (`openrouter/auto`)

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

## Required API Keys

- `GOOGLE_API_KEY`: used for Gemini embeddings
- `OPENROUTER_API_KEY`: used for OpenRouter text generation

## Example Commands

```bash
python app.py "What is Retrieval-Augmented Generation (RAG)?" --pdf "data/rag.pdf" --rebuild
python app.py "What are the main challenges of RAG systems?" --pdf "data/rag.pdf"
python app.py "What is the difference between BM25 and Dense Passage Retrieval (DPR)?" --pdf "data/rag.pdf"
```

## Example Questions and Outputs

### Q1: What is Retrieval-Augmented Generation (RAG)?

**Answer:**  
RAG combines document retrieval with language generation. It fetches relevant external knowledge and uses that context to generate grounded answers, improving factuality over pure generation.

### Q2: What are the main challenges of RAG systems?

**Answer:**  
Main challenges include retrieval quality, poor alignment between retrieval and generation, hallucinations or incoherence, dataset bias, and the computational cost of running both retrieval and generation for each query.

### Q3: What is the difference between BM25 and Dense Passage Retrieval (DPR)?

**Answer:**  
BM25 is a keyword-based ranking method built on term frequency statistics. DPR uses dense vector embeddings to capture semantic similarity, making it stronger for complex natural-language queries that do not rely on exact term overlap.

## Design Notes

LangChain orchestrates the RAG pipeline, Gemini provides semantic embeddings, Chroma stores vectors locally, and OpenRouter handles answer generation through an OpenAI-compatible API. This stack was chosen because it is simple, modular, inexpensive to run, and easy to validate end to end in a local CLI workflow. The main limitation is that retrieval quality depends heavily on chunking strategy and embedding quality. Future improvements could include OCR for scanned PDFs, reranking, metadata or page citations, and better preprocessing for tables and noisy text. AI tools assisted development and cleanup, with final behavior validated through local runs.
