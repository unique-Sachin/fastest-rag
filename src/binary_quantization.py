"""
Binary quantization module for memory-efficient embeddings.
Converts float32 embeddings to binary vectors for 32x memory reduction.
"""

import numpy as np
from typing import List, Tuple, Dict, Any
from llama_index.core.schema import BaseNode
from llama_index.embeddings.openai import OpenAIEmbedding
import logging
import os
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class BinaryQuantizer:
    """Handles embedding generation and binary quantization."""
    
    def __init__(self, embedding_model: str = "text-embedding-3-small"):
        """
        Initialize binary quantizer.
        
        Args:
            embedding_model: OpenAI embedding model to use
        """
        self.embedding_model = embedding_model
        self.embed_model = OpenAIEmbedding(
            model=embedding_model,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        self.embedding_dim = None
        
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            NumPy array of embeddings (float32)
        """
        try:
            embeddings = self.embed_model.get_text_embedding_batch(texts)
            embeddings_array = np.array(embeddings, dtype=np.float32)
            
            if self.embedding_dim is None:
                self.embedding_dim = embeddings_array.shape[1]
                logger.info(f"Embedding dimension: {self.embedding_dim}")
            
            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings_array
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def quantize_to_binary(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Convert float32 embeddings to binary vectors.
        
        The quantization process:
        1. Take the sign of each embedding dimension
        2. Convert positive values to 1, negative/zero to 0
        3. Pack bits for memory efficiency
        
        Args:
            embeddings: Float32 embeddings array
            
        Returns:
            Binary embeddings as uint8 array (packed bits)
        """
        try:
            # Convert to binary: positive -> 1, negative/zero -> 0
            binary_embeddings = (embeddings > 0).astype(np.uint8)
            
            # Pack bits for memory efficiency (8 bits per byte)
            # This reduces memory usage from 32 bits per dimension to 1 bit per dimension
            packed_binary = np.packbits(binary_embeddings, axis=1)
            
            logger.info(f"Quantized {embeddings.shape} float32 to {packed_binary.shape} binary")
            logger.info(f"Memory reduction: {embeddings.nbytes / packed_binary.nbytes:.1f}x")
            
            return packed_binary
            
        except Exception as e:
            logger.error(f"Error in binary quantization: {e}")
            raise
    
    def process_nodes_to_binary(self, nodes: List[BaseNode]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Process text nodes to binary embeddings.
        
        Args:
            nodes: List of text nodes
            
        Returns:
            Tuple of (binary_embeddings, metadata_list)
        """
        try:
            # Extract text content from nodes
            texts = []
            metadata_list = []
            
            for node in nodes:
                if hasattr(node, 'text'):
                    texts.append(getattr(node, 'text'))
                else:
                    texts.append(str(node))
                
                # Store metadata including node_id for later retrieval
                metadata = {
                    'node_id': node.node_id,
                    'metadata': node.metadata,
                    'text': texts[-1]  # Store original text for retrieval
                }
                metadata_list.append(metadata)
            
            # Generate embeddings
            embeddings = self.generate_embeddings(texts)
            
            # Convert to binary
            binary_embeddings = self.quantize_to_binary(embeddings)
            
            logger.info(f"Processed {len(nodes)} nodes to binary embeddings")
            return binary_embeddings, metadata_list
            
        except Exception as e:
            logger.error(f"Error processing nodes: {e}")
            raise
    
    def quantize_query(self, query_text: str) -> np.ndarray:
        """
        Generate binary embedding for a query.
        
        Args:
            query_text: Query string
            
        Returns:
            Binary embedding for the query
        """
        try:
            # Generate embedding for query
            embedding = self.embed_model.get_text_embedding(query_text)
            embedding_array = np.array([embedding], dtype=np.float32)
            
            # Convert to binary
            binary_embedding = self.quantize_to_binary(embedding_array)
            
            return binary_embedding[0]  # Return single query embedding
            
        except Exception as e:
            logger.error(f"Error quantizing query: {e}")
            raise


class HammingDistanceCalculator:
    """Utility class for calculating Hamming distance between binary vectors."""
    
    @staticmethod
    def hamming_distance(vec1: np.ndarray, vec2: np.ndarray) -> int:
        """
        Calculate Hamming distance between two binary vectors.
        
        Args:
            vec1: First binary vector
            vec2: Second binary vector
            
        Returns:
            Hamming distance (number of differing bits)
        """
        # XOR to find differing bits, then count them
        xor_result = np.bitwise_xor(vec1, vec2)
        return np.unpackbits(xor_result).sum()
    
    @staticmethod
    def batch_hamming_distance(query_vec: np.ndarray, database_vecs: np.ndarray) -> np.ndarray:
        """
        Calculate Hamming distances between query and multiple database vectors.
        
        Args:
            query_vec: Query binary vector
            database_vecs: Array of database binary vectors
            
        Returns:
            Array of Hamming distances
        """
        # Broadcast XOR operation
        xor_results = np.bitwise_xor(query_vec[np.newaxis, :], database_vecs)
        
        # Count bits for each vector
        distances = np.array([np.unpackbits(xor_result).sum() for xor_result in xor_results])
        
        return distances
    
    @staticmethod
    def find_top_k_similar(query_vec: np.ndarray, database_vecs: np.ndarray, 
                          k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find top-k most similar vectors using Hamming distance.
        
        Args:
            query_vec: Query binary vector
            database_vecs: Array of database binary vectors
            k: Number of top results to return
            
        Returns:
            Tuple of (indices, distances) of top-k similar vectors
        """
        distances = HammingDistanceCalculator.batch_hamming_distance(query_vec, database_vecs)
        
        # Get indices of k smallest distances (most similar)
        top_k_indices = np.argsort(distances)[:k]
        top_k_distances = distances[top_k_indices]
        
        return top_k_indices, top_k_distances


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Sample texts
    texts = [
        "Machine learning is a subset of artificial intelligence",
        "Vector databases store high-dimensional embeddings",
        "Binary quantization reduces memory usage significantly",
        "Retrieval-augmented generation improves LLM responses"
    ]
    
    # Initialize quantizer
    quantizer = BinaryQuantizer()
    
    # Generate and quantize embeddings
    embeddings = quantizer.generate_embeddings(texts)
    binary_embeddings = quantizer.quantize_to_binary(embeddings)
    
    print(f"Original embeddings shape: {embeddings.shape}")
    print(f"Binary embeddings shape: {binary_embeddings.shape}")
    print(f"Memory reduction: {embeddings.nbytes / binary_embeddings.nbytes:.1f}x")
    
    # Test query quantization
    query = "What is machine learning?"
    query_binary = quantizer.quantize_query(query)
    print(f"Query binary embedding shape: {query_binary.shape}")
    
    # Test similarity search
    calculator = HammingDistanceCalculator()
    top_indices, distances = calculator.find_top_k_similar(query_binary, binary_embeddings, k=2)
    
    print("\\nTop similar texts:")
    for i, (idx, dist) in enumerate(zip(top_indices, distances)):
        print(f"{i+1}. Text: {texts[idx]}")
        print(f"   Distance: {dist}")