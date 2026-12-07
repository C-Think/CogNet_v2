"""PDF -> chunks -> Chroma vector store (cached on disk by file hash)."""
import hashlib
import os
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200


def load_chunks(pdf_path: str) -> List:
    """Split a PDF into chunks (same splitter settings as the original system)."""
    try:
        docs = PyPDFLoader(pdf_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                                  separators=["\n\n", "\n", ". ", " ", ""])
        return splitter.split_documents(docs)
    except Exception:
        return []


def build_rag_from_pdf(pdf_path: str, embeddings) -> Optional[Chroma]:
    with open(pdf_path, "rb") as fh:
        file_hash = hashlib.md5(fh.read()).hexdigest()[:8]
    persist_dir = f"./chroma_{file_hash}"
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        return Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    try:
        chunks = load_chunks(pdf_path)
        if not chunks:
            return None
        return Chroma.from_documents(documents=chunks, embedding=embeddings,
                                     persist_directory=persist_dir)
    except Exception:
        return None
