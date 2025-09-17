"""
Retrieval system that combines binary quantization with Milvus vector search.
Implements efficient similarity search using Hamming distance.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from src.binary_quantization import BinaryQuantizer, HammingDistanceCalculator
from src.milvus_db import MilvusManager
from src.data_ingestion import DocumentLoader
from llama_index.core.schema import BaseNode
import logging
import os
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class BinaryRAGRetriever:
    """High-level retriever that combines all components for binary RAG."""
    
    def __init__(self, 
                 embedding_model: str = "text-embedding-3-small",
                 top_k: int = 5,
                 chunk_size: int = 512,
                 chunk_overlap: int = 50):
        """
        Initialize the binary RAG retriever.
        
        Args:
            embedding_model: OpenAI embedding model
            top_k: Number of top results to retrieve
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.top_k = top_k
        
        # Initialize components
        self.quantizer = BinaryQuantizer(embedding_model=embedding_model)
        self.milvus_manager = MilvusManager()
        self.document_loader = DocumentLoader(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Track if data has been indexed
        self.is_indexed = False
        self.binary_embeddings = None
        self.metadata_list = None
        
    def setup_database(self) -> None:
        """Initialize the Milvus database."""
        try:
            self.milvus_manager.initialize()
            logger.info("Milvus database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to setup database: {e}")
            raise
    
    def index_documents(self, data_path: str) -> Dict[str, Any]:
        """
        Index documents from a directory.
        
        Args:
            data_path: Path to documents directory
            
        Returns:
            Indexing statistics
        """
        try:
            logger.info(f"Starting document indexing from {data_path}")
            
            # Load and chunk documents
            nodes = self.document_loader.load_and_chunk(data_path)
            logger.info(f"Loaded {len(nodes)} chunks")
            
            # Generate binary embeddings
            binary_embeddings, metadata_list = self.quantizer.process_nodes_to_binary(nodes)
            
            # Store in Milvus
            ids = self.milvus_manager.store_embeddings(binary_embeddings, metadata_list)
            
            # Store locally for fallback search
            self.binary_embeddings = binary_embeddings
            self.metadata_list = metadata_list
            self.is_indexed = True
            
            stats = {
                'num_documents': len(set(metadata['node_id'] for metadata in metadata_list)),
                'num_chunks': len(nodes),
                'embedding_dimension': self.quantizer.embedding_dim,
                'binary_dimension': binary_embeddings.shape[1] if binary_embeddings.size > 0 else 0,
                'memory_reduction': f"{(self.quantizer.embedding_dim or 1536) * 4 // (binary_embeddings.shape[1] if binary_embeddings.size > 0 else 1)}x",
                'stored_ids': len(ids)
            }
            
            logger.info(f"Indexing completed: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Error during indexing: {e}")
            raise
    
    def retrieve(self, query: str, use_milvus: bool = True) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Query string
            use_milvus: Whether to use Milvus for search (True) or local search (False)
            
        Returns:
            List of retrieved documents with metadata and scores
        """
        try:
            if not self.is_indexed:
                raise ValueError("No documents have been indexed. Call index_documents() first.")
            
            # Generate binary embedding for query
            query_binary = self.quantizer.quantize_query(query)
            logger.info(f"Generated binary embedding for query: '{query[:50]}...'")
            
            if use_milvus:
                return self._retrieve_with_milvus(query_binary)
            else:
                return self._retrieve_with_local_search(query_binary)
                
        except Exception as e:
            logger.error(f"Error during retrieval: {e}")
            raise
    
    def _retrieve_with_milvus(self, query_binary: np.ndarray) -> List[Dict[str, Any]]:
        """Retrieve using Milvus vector database."""
        try:
            results, distances = self.milvus_manager.search_similar(query_binary, self.top_k)
            
            # Format results
            formatted_results = []
            for result, distance in zip(results, distances):
                formatted_result = {
                    'text': result['text'],
                    'node_id': result['node_id'],
                    'metadata': result['metadata'],
                    'distance': distance,
                    'similarity_score': 1 / (1 + distance),  # Convert distance to similarity
                    'source': 'milvus'
                }
                formatted_results.append(formatted_result)
            
            logger.info(f"Retrieved {len(formatted_results)} documents using Milvus")
            return formatted_results
            
        except Exception as e:
            logger.warning(f"Milvus search failed: {e}, falling back to local search")
            return self._retrieve_with_local_search(query_binary)
    
    def _retrieve_with_local_search(self, query_binary: np.ndarray) -> List[Dict[str, Any]]:
        """Retrieve using local Hamming distance calculation."""
        try:
            if self.binary_embeddings is None or self.metadata_list is None:
                raise ValueError("No local embeddings available")
            
            # Find top-k similar using Hamming distance
            calculator = HammingDistanceCalculator()
            top_indices, distances = calculator.find_top_k_similar(
                query_binary, self.binary_embeddings, self.top_k
            )
            
            # Format results
            formatted_results = []
            for idx, distance in zip(top_indices, distances):
                metadata = self.metadata_list[idx]
                formatted_result = {
                    'text': metadata['text'],
                    'node_id': metadata['node_id'],
                    'metadata': metadata['metadata'],
                    'distance': int(distance),
                    'similarity_score': 1 / (1 + distance),  # Convert distance to similarity
                    'source': 'local'
                }
                formatted_results.append(formatted_result)
            
            logger.info(f"Retrieved {len(formatted_results)} documents using local search")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Local search failed: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retrieval system statistics."""
        stats = {
            'is_indexed': self.is_indexed,
            'top_k': self.top_k,
            'embedding_model': self.quantizer.embedding_model,
            'embedding_dim': self.quantizer.embedding_dim
        }
        
        if self.is_indexed:
            stats.update({
                'num_stored_chunks': len(self.metadata_list) if self.metadata_list else 0,
                'binary_embedding_shape': self.binary_embeddings.shape if self.binary_embeddings is not None else None
            })
            
            # Get Milvus stats
            try:
                milvus_stats = self.milvus_manager.get_stats()
                stats['milvus'] = milvus_stats
            except Exception as e:
                stats['milvus'] = {'error': str(e)}
        
        return stats


class RetrievalEvaluator:
    """Utility class for evaluating retrieval performance."""
    
    @staticmethod
    def evaluate_retrieval_speed(retriever: BinaryRAGRetriever, 
                                queries: List[str], 
                                num_runs: int = 3) -> Dict[str, float]:
        """
        Evaluate retrieval speed.
        
        Args:
            retriever: BinaryRAGRetriever instance
            queries: List of test queries
            num_runs: Number of runs for averaging
            
        Returns:
            Speed statistics
        """
        import time
        
        if not retriever.is_indexed:
            raise ValueError("Retriever must be indexed before evaluation")
        
        milvus_times = []
        local_times = []
        
        for _ in range(num_runs):
            for query in queries:
                # Test Milvus search
                start_time = time.time()
                try:
                    retriever.retrieve(query, use_milvus=True)
                    milvus_times.append(time.time() - start_time)
                except Exception as e:
                    logger.warning(f"Milvus search failed: {e}")
                
                # Test local search
                start_time = time.time()
                try:
                    retriever.retrieve(query, use_milvus=False)
                    local_times.append(time.time() - start_time)
                except Exception as e:
                    logger.warning(f"Local search failed: {e}")
        
        stats = {}
        if milvus_times:
            stats['milvus_avg_time'] = sum(milvus_times) / len(milvus_times)
            stats['milvus_min_time'] = min(milvus_times)
            stats['milvus_max_time'] = max(milvus_times)
        
        if local_times:
            stats['local_avg_time'] = sum(local_times) / len(local_times)
            stats['local_min_time'] = min(local_times)
            stats['local_max_time'] = max(local_times)
        
        stats['num_queries'] = len(queries)
        stats['num_runs'] = num_runs
        
        return stats


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Initialize retriever
    retriever = BinaryRAGRetriever(top_k=3)
    
    try:
        # Setup database
        retriever.setup_database()
        
        # Index documents (assumes sample documents exist)
        data_path = "data/documents"
        
        # Create sample documents if they don't exist
        if not os.path.exists(data_path):
            from src.data_ingestion import create_sample_documents
            create_sample_documents(data_path)
        
        # Index documents
        stats = retriever.index_documents(data_path)
        print(f"Indexing stats: {stats}")
        
        # Test queries
        test_queries = [
            "What is machine learning?",
            "Tell me about vector databases",
            "How does binary quantization work?"
        ]
        
        for query in test_queries:
            print(f"\\nQuery: {query}")
            results = retriever.retrieve(query)
            
            for i, result in enumerate(results):
                print(f"{i+1}. Score: {result['similarity_score']:.3f}")
                print(f"   Text: {result['text'][:100]}...")
                print(f"   Distance: {result['distance']}")
        
        # Get system stats
        system_stats = retriever.get_stats()
        print(f"\\nSystem stats: {system_stats}")
        
        # Evaluate performance
        evaluator = RetrievalEvaluator()
        speed_stats = evaluator.evaluate_retrieval_speed(retriever, test_queries[:2])
        print(f"\\nSpeed evaluation: {speed_stats}")
        
    except Exception as e:
        logger.error(f"Example failed: {e}")
        print(f"Error: {e}")
        print("Note: Make sure to set OPENAI_API_KEY in .env and ensure Milvus is running")