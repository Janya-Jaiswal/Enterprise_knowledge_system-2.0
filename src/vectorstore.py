import hashlib
import os
import chromadb
import numpy as np
from typing import List, Any

class VectorStore:
    """Manages document embeddings in a ChromaDB vector store"""
    
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "data/vector_store"):
        """
        Initialize the vector store
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector store
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        """Initialize ChromaDB client and collection"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Use cosine distance so `1 - distance` maps cleanly to cosine similarity
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "description": "PDF document embeddings for RAG"
                }
            )
            space = (self.collection.metadata or {}).get("hnsw:space", "l2")
            if space != "cosine":
                print(
                    f"WARNING: Existing collection '{self.collection_name}' uses '{space}' distance "
                    "instead of 'cosine'. Rebuild the index to apply cosine similarity."
                )
            print(f"Vector store initialized. Collection: {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")
            
        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def reset_collection(self):
        """Delete and recreate the collection with cosine similarity metadata."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception as e:
            if "does not exist" not in str(e).lower():
                print(f"Warning deleting collection '{self.collection_name}': {e}")
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "description": "PDF document embeddings for RAG"
            }
        )

    @staticmethod
    def _make_chunk_id(source: str, page: Any, content: str, occurrence: int) -> str:
        """Build a deterministic ID from source, page, occurrence, and chunk text."""
        raw = f"{source}|{page}|{occurrence}|{content}".encode("utf-8")
        return f"chunk_{hashlib.sha256(raw).hexdigest()[:24]}"

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """
        Upsert documents and their embeddings to the vector store using deterministic IDs.
        
        Args:
            documents: List of LangChain documents
            embeddings: Corresponding embeddings for the documents
        """
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        if not documents:
            return
        
        print(f"Upserting {len(documents)} documents to vector store...")
        
        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []
        seen_counts = {}
        
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            metadata = dict(doc.metadata)
            source_key = metadata.get("source_file") or metadata.get("source") or "unknown"
            page_key = metadata.get("page", 0)
            dedup_key = (source_key, page_key, doc.page_content)
            occurrence = seen_counts.get(dedup_key, 0)
            seen_counts[dedup_key] = occurrence + 1

            doc_id = self._make_chunk_id(str(source_key), page_key, doc.page_content, occurrence)
            ids.append(doc_id)
            
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)
            
            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())
        
        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=documents_text
            )
            print(f"Successfully upserted {len(documents)} documents to vector store")
            print(f"Total documents in collection: {self.collection.count()}")
            
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise
