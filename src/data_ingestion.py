"""
Data ingestion module for multimodal RAG system.
Handles loading various document types using LlamaIndex.
"""

import os
from pathlib import Path
from typing import List, Optional
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.schema import TextNode, BaseNode
import logging

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles document loading and chunking for RAG system."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """
        Initialize document loader.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.node_parser = SimpleNodeParser.from_defaults(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    
    def load_documents(self, data_path: str) -> List[Document]:
        """
        Load documents from directory.
        
        Args:
            data_path: Path to documents directory
            
        Returns:
            List of loaded documents
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data path does not exist: {data_path}")
        
        try:
            # LlamaIndex can handle various formats: PDF, DOCX, TXT, MD, etc.
            reader = SimpleDirectoryReader(
                input_dir=data_path,
                recursive=True,
                required_exts=[".pdf", ".txt", ".md", ".docx", ".doc"]
            )
            documents = reader.load_data()
            logger.info(f"Loaded {len(documents)} documents from {data_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise
    
    def chunk_documents(self, documents: List[Document]) -> List[BaseNode]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of text nodes (chunks)
        """
        try:
            nodes = self.node_parser.get_nodes_from_documents(documents)
            logger.info(f"Created {len(nodes)} chunks from {len(documents)} documents")
            return nodes
            
        except Exception as e:
            logger.error(f"Error chunking documents: {e}")
            raise
    
    def load_and_chunk(self, data_path: str) -> List[BaseNode]:
        """
        Load documents and split into chunks in one step.
        
        Args:
            data_path: Path to documents directory
            
        Returns:
            List of text chunks ready for embedding
        """
        documents = self.load_documents(data_path)
        return self.chunk_documents(documents)


def create_sample_documents(data_path: str) -> None:
    """
    Create sample documents for testing.
    
    Args:
        data_path: Path where to create sample documents
    """
    os.makedirs(data_path, exist_ok=True)
    
    # Sample document 1
    sample_doc1 = """
    # Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is a branch of computer science that aims to create 
    intelligent machines that work and react like humans. Machine Learning (ML) is a 
    subset of AI that provides systems the ability to automatically learn and improve 
    from experience without being explicitly programmed.
    
    ## Key Concepts in Machine Learning
    
    1. **Supervised Learning**: Learning with labeled data
    2. **Unsupervised Learning**: Finding patterns in unlabeled data  
    3. **Reinforcement Learning**: Learning through interaction with environment
    4. **Neural Networks**: Computing systems inspired by biological neural networks
    5. **Deep Learning**: ML using deep neural networks with multiple layers
    
    ## Applications
    
    - Computer Vision
    - Natural Language Processing
    - Recommendation Systems
    - Autonomous Vehicles
    - Medical Diagnosis
    """
    
    # Sample document 2
    sample_doc2 = """
    # Vector Databases and Embeddings
    
    Vector databases are specialized databases designed to store and query high-dimensional 
    vector data efficiently. They are crucial for AI applications like semantic search, 
    recommendation systems, and retrieval-augmented generation (RAG).
    
    ## What are Embeddings?
    
    Embeddings are numerical representations of text, images, or other data types in a 
    high-dimensional vector space. Similar items have similar embeddings, enabling 
    semantic similarity searches.
    
    ## Popular Vector Databases
    
    1. **Milvus**: Open-source vector database with high performance
    2. **Pinecone**: Managed vector database service
    3. **Weaviate**: Open-source vector search engine
    4. **Chroma**: Lightweight vector database for AI applications
    5. **Qdrant**: Vector similarity search engine
    
    ## Binary Quantization
    
    Binary quantization is a technique that converts floating-point embeddings to binary 
    representations, reducing memory usage by up to 32x while maintaining good search quality.
    """
    
    with open(os.path.join(data_path, "ai_ml_basics.md"), "w") as f:
        f.write(sample_doc1)
    
    with open(os.path.join(data_path, "vector_databases.md"), "w") as f:
        f.write(sample_doc2)
    
    logger.info(f"Created sample documents in {data_path}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    data_path = "data/documents"
    
    # Create sample documents
    create_sample_documents(data_path)
    
    # Load and chunk documents
    loader = DocumentLoader(chunk_size=512, chunk_overlap=50)
    chunks = loader.load_and_chunk(data_path)
    
    print(f"Loaded {len(chunks)} chunks")
    for i, chunk in enumerate(chunks[:3]):  # Show first 3 chunks
        print(f"\nChunk {i+1}:")
        if hasattr(chunk, 'text'):
            print(f"Text: {getattr(chunk, 'text')[:200]}...")
        else:
            print(f"Content: {str(chunk)[:200]}...")
        print(f"Metadata: {chunk.metadata}")