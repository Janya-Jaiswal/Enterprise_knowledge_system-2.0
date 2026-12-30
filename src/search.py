import numpy as np
from typing import List, Dict, Any
from langsmith import traceable
from src.vectorstore import VectorStore
from src.embeddings import EmbeddingManager

class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        """
        Initialize the retriever

        Args:
            vector_store: Vector store containing document embeddings
            embedding_manager: Manager for generating query embeddings
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    @traceable(run_type="retriever", name="chroma_retrieve")
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query

        Args:
            query: The search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold

        Returns:
            List of retrieved documents
        """
        print(f"\nRetrieving documents for query: '{query}'")
        print(f"Top K: {top_k}")
        print(f"Score Threshold: {score_threshold}")

        # Generate query embedding
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            total_docs = self.vector_store.collection.count()
            if total_docs == 0:
                print("No documents in vector store.")
                return []

            # Fetch extra candidates so we can cap per-page duplicates and preserve multi-page coverage
            fetch_k = min(max(top_k * 2, 10), total_docs)
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=fetch_k,
                include=["documents", "metadatas", "distances"]
            )

            retrieved_docs = []
            page_counts: Dict[Any, int] = {}

            if results["documents"] and results["documents"][0]:
                documents = results["documents"][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]
                ids = results["ids"][0]

                for i, (doc_id, document, metadata, distance) in enumerate(
                    zip(ids, documents, metadatas, distances)
                ):
                    # Convert cosine distance (0 = identical, 2 = opposite) to bounded similarity score
                    similarity_score = max(0.0, min(1.0, 1.0 - float(distance)))

                    if score_threshold <= 0.0 or similarity_score >= score_threshold:
                        page_key = metadata.get("page", "unknown")
                        if page_counts.get(page_key, 0) >= 2:
                            continue
                        page_counts[page_key] = page_counts.get(page_key, 0) + 1
                        retrieved_docs.append({
                            "id": doc_id,
                            "content": document,
                            "metadata": metadata,
                            "similarity_score": similarity_score,
                            "distance": float(distance),
                            "rank": len(retrieved_docs) + 1,
                        })
                        if len(retrieved_docs) >= top_k:
                            break

                print(f"Retrieved {len(retrieved_docs)} documents")
            else:
                print("No documents found.")

            return retrieved_docs

        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []
