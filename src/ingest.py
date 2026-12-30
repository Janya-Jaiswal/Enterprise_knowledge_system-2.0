import argparse
from src.data_loader import load_all_documents
from src.embeddings import EmbeddingManager, split_documents
from src.vectorstore import VectorStore


def rebuild_vector_store(
    data_dir: str = "data/pdf",
    persist_dir: str = "data/vector_store",
    collection_name: str = "pdf_documents",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    reset: bool = True,
) -> int:
    """Load documents from disk, chunk, embed, and index into ChromaDB."""
    docs = load_all_documents(data_dir)
    if not docs:
        raise ValueError(f"No documents found in {data_dir}")

    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    embeddings = embedding_manager.generate_embeddings([c.page_content for c in chunks])

    vector_store = VectorStore(collection_name=collection_name, persist_directory=persist_dir)
    if reset:
        vector_store.reset_collection()
    vector_store.add_documents(chunks, embeddings)
    return vector_store.collection.count()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the ChromaDB vector store.")
    parser.add_argument("--data-dir", default="data/pdf")
    parser.add_argument("--persist-dir", default="data/vector_store")
    parser.add_argument("--collection", default="pdf_documents")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--no-reset", action="store_true", help="Upsert without resetting existing collection")
    args = parser.parse_args()

    count = rebuild_vector_store(
        data_dir=args.data_dir,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=not args.no_reset,
    )
    print(f"Vector store ready with {count} chunks.")
