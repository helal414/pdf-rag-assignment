"""Minimal PDF RAG CLI using Gemini embeddings, Chroma, and OpenRouter."""

import os
import sys
import shutil
import argparse

from dotenv import load_dotenv
load_dotenv()  # loads GOOGLE_API_KEY (and any other vars) from .env

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ---------------------------------------------------------------------------
# Configuration — tweak these at the top rather than hunting through the code
# ---------------------------------------------------------------------------
PDF_PATH = "data/rag.pdf"
VECTORSTORE_DIR = "vectorstore"
INDEX_MARKER = os.path.join(VECTORSTORE_DIR, ".index_built")
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 200        # overlap between consecutive chunks
EMBEDDING_MODEL = "models/gemini-embedding-001"  # Gemini embeddings
CHAT_MODEL = "openrouter/auto"  # OpenRouter auto-selected model
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
TOP_K = 4                  # number of chunks to retrieve per query

# ---------------------------------------------------------------------------
# RAG pipeline functions
# ---------------------------------------------------------------------------

def vectorstore_exists() -> bool:
    """
    Return True only when a real Chroma index has been built.
    Relies on a marker file rather than os.listdir() to avoid treating
    .gitkeep as a populated index.
    """
    return os.path.isfile(INDEX_MARKER)


def clear_vectorstore() -> None:
    """
    Remove all Chroma index files while preserving .gitkeep so Git
    continues to track the (now empty) directory.
    """
    if not os.path.isdir(VECTORSTORE_DIR):
        return
    for entry in os.listdir(VECTORSTORE_DIR):
        if entry == ".gitkeep":
            continue
        full_path = os.path.join(VECTORSTORE_DIR, entry)
        if os.path.isdir(full_path):
            shutil.rmtree(full_path)
        else:
            os.remove(full_path)
    print(f"      Cleared existing vector store in '{VECTORSTORE_DIR}'.")


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def get_chat_model() -> ChatOpenAI:
    """Return OpenRouter chat model via OpenAI-compatible API."""
    return ChatOpenAI(
        model=CHAT_MODEL,
        base_url=OPENROUTER_API_BASE,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
    )


def load_pdf(pdf_path: str) -> list:
    """
    Load a PDF from disk using PyPDFLoader.
    Each page becomes one Document with metadata (source, page number).
    """
    print(f"[1/4] Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"      Loaded {len(documents)} page(s).")
    return documents


def split_documents(documents: list) -> list:
    """
    Split documents into smaller, overlapping chunks.
    RecursiveCharacterTextSplitter tries to split on natural boundaries
    (paragraphs → sentences → words) before falling back to characters.
    """
    print(f"[2/4] Splitting into chunks "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"      Created {len(chunks)} chunk(s).")
    return chunks


def build_vectorstore(chunks: list) -> Chroma:
    """
    Embed each chunk and persist them to a local
    Chroma vector store.  Only called when building from scratch.
    """
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    print(f"[3/4] Embedding chunks and building vector store "
          f"in '{VECTORSTORE_DIR}'...")
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTORSTORE_DIR,
    )
    # Write the sentinel marker so vectorstore_exists() returns True next run
    with open(INDEX_MARKER, "w", encoding="utf-8") as f:
        f.write("built\n")
    print(f"      Vector store built and persisted.")
    return vectorstore


def load_vectorstore() -> Chroma:
    """
    Re-attach to an existing Chroma vector store from disk.
    No re-embedding happens — uses the persisted index.
    """
    print(f"[1/2] Loading existing vector store from '{VECTORSTORE_DIR}'...")
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )
    return vectorstore


def retrieve_chunks(vectorstore: Chroma, question: str) -> list:
    """
    Run a similarity search against the vector store and return the
    TOP_K most relevant Document chunks.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    return retriever.invoke(question)


def generate_answer(source_docs: list, question: str) -> str:
    """
    Build a prompt from the retrieved chunks (context) and the user question,
    then call the selected chat model via LangChain's LCEL chain.
    Returns the model's answer as a plain string.
    """
    # Concatenate chunk texts into a single context block
    context = "\n\n---\n\n".join(doc.page_content for doc in source_docs)

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant that answers questions based solely on the \
provided document context.
If the answer cannot be found in the context, say \
"I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""
    )

    llm = get_chat_model()

    # LCEL chain: prompt → LLM → parse to string
    chain = prompt | llm | StrOutputParser()

    return chain.invoke({"context": context, "question": question})


def print_results(question: str, answer: str, source_docs: list) -> None:
    """
    Display the question, LLM answer, and each retrieved source chunk
    in a readable format.
    """
    divider = "=" * 65

    print(f"\n{divider}")
    print("QUESTION")
    print(divider)
    print(question)

    print(f"\n{divider}")
    print("ANSWER")
    print(divider)
    print(answer)

    print(f"\n{divider}")
    print("RETRIEVED SOURCE CHUNKS")
    print(divider)
    for i, doc in enumerate(source_docs, start=1):
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "unknown")
        print(f"\n[Chunk {i}]  source={source}  page={page}")
        print("-" * 40)
        # Truncate long chunks for readability; full text was sent to the LLM
        snippet = doc.page_content
        if len(snippet) > 500:
            snippet = snippet[:500] + " ..."
        print(snippet)

    print(f"\n{divider}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question about a PDF using RAG."
    )
    parser.add_argument(
        "question",
        type=str,
        help="The question to answer from the PDF.",
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=PDF_PATH,
        help=f"Path to the PDF file (default: {PDF_PATH}).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force-rebuild the vector store even if one already exists.",
    )
    args = parser.parse_args()

    # Validate required API keys before doing any work.
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY environment variable is not set.")
        sys.exit(1)

    if not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY environment variable is not set.")
        sys.exit(1)

    if args.rebuild:
        # Remove existing index files (keeps .gitkeep) so we start fresh
        print("[--rebuild] Clearing existing vector store...")
        clear_vectorstore()

    if not vectorstore_exists():
        # --- Ingest path (PDF → chunks → embeddings → Chroma) ---
        if not os.path.isfile(args.pdf):
            print(f"Error: PDF not found at '{args.pdf}'.")
            print("Place a PDF at that path or pass --pdf <path>.")
            sys.exit(1)
        documents = load_pdf(args.pdf)
        chunks = split_documents(documents)
        vectorstore = build_vectorstore(chunks)
        print(f"[4/4] Retrieving top-{TOP_K} chunks and generating answer...")
    else:
        # --- Query path (load existing store, no re-embedding) ---
        vectorstore = load_vectorstore()
        print(f"[2/2] Retrieving top-{TOP_K} chunks and generating answer...")

    source_docs = retrieve_chunks(vectorstore, args.question)
    answer = generate_answer(source_docs, args.question)

    print_results(args.question, answer, source_docs)


if __name__ == "__main__":
    main()
