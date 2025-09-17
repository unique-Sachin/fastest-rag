"""
Milvus vector database module for binary embeddings storage and retrieval.
Uses binary vectors with Hamming distance for efficient similarity search.
Updated to use the modern MilvusClient API.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from pymilvus import (
    MilvusClient, connections, Collection, FieldSchema, 
    CollectionSchema, DataType, utility, MilvusException
)
from pymilvus.milvus_client import IndexParams
import logging
import os
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class MilvusVectorDB:
    """Milvus vector database client for binary embeddings."""
    
    def __init__(self, 
                 host: str = "localhost",
                 port: str = "19530",
                 collection_name: str = "binary_rag_collection",
                 embedding_dim: int = 1536,
                 token: Optional[str] = None,
                 uri: Optional[str] = None):
        """
        Initialize Milvus client using the modern MilvusClient API.
        
        Args:
            host: Milvus server host (for local connections)
            port: Milvus server port (for local connections)
            collection_name: Name of the collection
            embedding_dim: Dimension of original embeddings (before binary conversion)
            token: Authentication token for Zilliz Cloud (optional)
            uri: Full URI for Zilliz Cloud (optional, overrides host:port)
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        # Binary embeddings are packed, so actual stored dimension is embedding_dim // 8
        self.binary_dim = embedding_dim // 8
        
        # Determine connection URI
        if uri:
            # Use provided URI (for Zilliz Cloud)
            self.uri = uri
            self.is_cloud = True
        else:
            # Build URI from host:port (for local Milvus)
            self.uri = f"http://{host}:{port}"
            self.is_cloud = False
            
        self.token = token
        self.client: Optional[MilvusClient] = None
        self.collection: Optional[Collection] = None
        
    def connect(self) -> None:
        """Connect to Milvus server using modern MilvusClient."""
        try:
            # Use the modern MilvusClient with URI
            if self.token:
                self.client = MilvusClient(
                    uri=self.uri,
                    token=self.token,
                    timeout=30  # 30 second timeout
                )
                logger.info(f"Connected to Zilliz Cloud at {self.uri} with authentication")
            else:
                self.client = MilvusClient(
                    uri=self.uri,
                    timeout=30  # 30 second timeout
                )
                logger.info(f"Connected to Milvus at {self.uri}")
            
            # Establish legacy connection for Collection operations if using local Milvus
            if not self.is_cloud:
                if self.token:
                    # Parse token for legacy connection
                    username, password = self.token.split(':') if ':' in self.token else ('root', self.token)
                    connections.connect(
                        alias="default",
                        host=self.host,
                        port=self.port,
                        user=username,
                        password=password
                    )
                else:
                    connections.connect(
                        alias="default",
                        host=self.host,
                        port=self.port
                    )
            else:
                # For cloud connections, we'll use only the MilvusClient API
                logger.info("Using Zilliz Cloud - skipping legacy connection setup")
            
        except MilvusException as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error connecting to Milvus: {e}")
            raise
    
    def has_collection(self) -> bool:
        """Check if collection exists using modern API."""
        if not self.client:
            raise ValueError("Not connected to Milvus. Call connect() first.")
        
        try:
            # Use modern MilvusClient API to check collection existence
            return self.client.has_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.warning(f"Error checking collection existence with modern API: {e}")
            # Fallback to legacy method for local connections
            if not self.is_cloud:
                try:
                    return utility.has_collection(self.collection_name)
                except Exception as fallback_error:
                    logger.error(f"Fallback collection check also failed: {fallback_error}")
                    return False
            else:
                logger.error(f"Cloud collection check failed: {e}")
                return False
    
    def create_collection(self) -> None:
        """Create collection with binary vector field."""
        try:
            # Check if collection already exists
            if self.has_collection():
                logger.info(f"Collection {self.collection_name} already exists")
                if not self.is_cloud:
                    # Only use Collection object for local connections
                    self.collection = Collection(self.collection_name)
                return
            
            # Define schema for binary vectors
            fields = [
                FieldSchema(
                    name="id",
                    dtype=DataType.INT64,
                    is_primary=True,
                    auto_id=True
                ),
                FieldSchema(
                    name="binary_vector",
                    dtype=DataType.BINARY_VECTOR,
                    dim=self.binary_dim * 8  # Binary dimension in bits (192 bytes * 8 = 1536 bits)
                ),
                FieldSchema(
                    name="text",
                    dtype=DataType.VARCHAR,
                    max_length=65535
                ),
                FieldSchema(
                    name="node_id",
                    dtype=DataType.VARCHAR,
                    max_length=255
                ),
                FieldSchema(
                    name="metadata_json",
                    dtype=DataType.VARCHAR,
                    max_length=65535
                )
            ]
            
            schema = CollectionSchema(
                fields=fields,
                description="Binary RAG collection with Hamming distance search"
            )
            
            if self.is_cloud:
                # Use modern MilvusClient API for cloud connections
                if not self.client:
                    raise ValueError("MilvusClient not initialized. Call connect() first.")
                    
                self.client.create_collection(
                    collection_name=self.collection_name,
                    schema=schema
                )
                logger.info(f"Created collection using MilvusClient API: {self.collection_name}")
            else:
                # Use legacy Collection API for local connections
                self.collection = Collection(
                    name=self.collection_name,
                    schema=schema
                )
                logger.info(f"Created collection using Collection API: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def create_index(self) -> None:
        """Create index for binary vectors using BIN_FLAT."""
        try:
            # BIN_FLAT index for binary vectors with Hamming distance
            index_params = {
                "metric_type": "HAMMING", 
                "index_type": "BIN_FLAT",
                "params": {}
            }
            
            if self.is_cloud:
                # Use modern MilvusClient API for cloud connections
                if not self.client:
                    raise ValueError("MilvusClient not initialized. Call connect() first.")
                    
                # Create proper IndexParams object for modern API
                index_params = IndexParams()
                index_params.add_index(
                    field_name="binary_vector",
                    index_type="BIN_FLAT",
                    metric_type="HAMMING",
                    params={}
                )
                
                self.client.create_index(
                    collection_name=self.collection_name,
                    index_params=index_params
                )
                logger.info("Created BIN_FLAT index with Hamming distance using MilvusClient API")
            else:
                # Use legacy Collection API for local connections
                if self.collection is None:
                    raise ValueError("Collection not initialized")
                    
                self.collection.create_index(
                    field_name="binary_vector",
                    index_params=index_params
                )
                logger.info("Created BIN_FLAT index with Hamming distance using Collection API")
            
        except Exception as e:
            logger.error(f"Error creating index: {e}")
            raise
    
    def insert_data(self, 
                   binary_embeddings: np.ndarray, 
                   metadata_list: List[Dict[str, Any]]) -> List[int]:
        """
        Insert binary embeddings and metadata into collection.
        
        Args:
            binary_embeddings: Packed binary embeddings
            metadata_list: List of metadata dictionaries
            
        Returns:
            List of inserted IDs
        """
        try:
            # Prepare data for insertion
            # For binary vectors, Milvus expects the packed bytes directly
            binary_data = []
            for binary_vec in binary_embeddings:
                # Convert numpy array to list of integers (packed bytes)
                binary_data.append(binary_vec.tolist())
            
            if self.is_cloud:
                # Use modern MilvusClient API for cloud connections
                if not self.client:
                    raise ValueError("MilvusClient not initialized. Call connect() first.")
                
                # Prepare data for modern API (list of dictionaries)
                data_list = []
                for i, metadata in enumerate(metadata_list):
                    data_list.append({
                        "binary_vector": binary_data[i],
                        "text": metadata['text'],
                        "node_id": metadata['node_id'],
                        "metadata_json": str(metadata['metadata'])
                    })
                
                # Insert using modern API
                insert_result = self.client.insert(
                    collection_name=self.collection_name,
                    data=data_list
                )
                
                logger.info(f"Inserted {len(metadata_list)} vectors using MilvusClient API")
                # Modern API returns different format
                return list(insert_result.get('ids', []))
                
            else:
                # Use legacy Collection API for local connections
                if self.collection is None:
                    raise ValueError("Collection not initialized")
                
                # Prepare data for legacy API (list of lists)
                data = [
                    binary_data,  # binary_vector (packed)
                    [metadata['text'] for metadata in metadata_list],  # text
                    [metadata['node_id'] for metadata in metadata_list],  # node_id
                    [str(metadata['metadata']) for metadata in metadata_list]  # metadata_json
                ]
                
                # Insert data
                insert_result = self.collection.insert(data)
                
                # Ensure data is persisted
                self.collection.flush()
                
                logger.info(f"Inserted {len(metadata_list)} vectors using Collection API")
                return insert_result.primary_keys
            
        except Exception as e:
            logger.error(f"Error inserting data: {e}")
            raise
    
    def search(self, 
              query_binary: np.ndarray, 
              top_k: int = 5) -> Tuple[List[Dict[str, Any]], List[float]]:
        """
        Search for similar vectors using Hamming distance.
        
        Args:
            query_binary: Query binary vector (packed)
            top_k: Number of top results to return
            
        Returns:
            Tuple of (results, distances)
        """
        try:
            # For binary vectors, use packed format
            query_data = query_binary.tolist()
            
            if self.is_cloud:
                # Use modern MilvusClient API for cloud connections
                if not self.client:
                    raise ValueError("MilvusClient not initialized. Call connect() first.")
                
                # Load collection before search for cloud connections
                try:
                    self.client.load_collection(collection_name=self.collection_name)
                except Exception as load_error:
                    logger.warning(f"Could not load collection: {load_error}")
                
                # Modern API search
                search_results = self.client.search(
                    collection_name=self.collection_name,
                    data=[query_data],
                    anns_field="binary_vector",
                    limit=top_k,
                    output_fields=["text", "node_id", "metadata_json"]
                )
                
                # Process modern API results
                results = []
                distances = []
                
                if search_results and len(search_results) > 0:
                    for hit in search_results[0]:  # First query results
                        result = {
                            'id': hit.get('id'),
                            'text': hit.get('entity', {}).get('text', ''),
                            'node_id': hit.get('entity', {}).get('node_id', ''),
                            'metadata': hit.get('entity', {}).get('metadata_json', ''),
                            'distance': hit.get('distance', 0.0)
                        }
                        results.append(result)
                        distances.append(hit.get('distance', 0.0))
                        
                logger.info(f"Found {len(results)} similar vectors using MilvusClient API")
                
            else:
                # Use legacy Collection API for local connections
                if self.collection is None:
                    raise ValueError("Collection not initialized")
                    
                # Load collection to memory for search
                self.collection.load()
                
                # Search parameters
                search_params = {
                    "metric_type": "HAMMING",
                    "params": {}
                }
                
                # Perform search with packed binary vector
                search_results = self.collection.search(
                    data=[query_data],
                    anns_field="binary_vector",
                    param=search_params,
                    limit=top_k,
                    output_fields=["text", "node_id", "metadata_json"]
                )
                
                # Process results
                results = []
                distances = []
                
                # Handle search results with defensive programming
                if search_results:
                    try:
                        # Attempt to access the first result set
                        result_list = search_results[0]  # type: ignore
                        
                        # Process each hit in the result list
                        for hit in result_list:
                            result = {
                                'id': hit.id,
                                'text': hit.entity.get('text'),
                                'node_id': hit.entity.get('node_id'),
                                'metadata': hit.entity.get('metadata_json'),
                                'distance': hit.distance
                            }
                            results.append(result)
                            distances.append(hit.distance)
                            
                    except Exception as e:
                        # If any error occurs accessing results, log and continue with empty results
                        logger.warning(f"Could not process search results: {e}. Returning empty results.")
                        results = []
                        distances = []
                
                logger.info(f"Found {len(results)} similar vectors using Collection API")
            
            return results, distances
            
        except Exception as e:
            logger.error(f"Error during search: {e}")
            raise
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            if self.collection is None:
                raise ValueError("Collection not initialized")
                
            # Use utility function to get collection stats
            stats = utility.get_query_segment_info(self.collection_name)
            row_count = sum(segment.num_rows for segment in stats)
            
            return {
                'row_count': row_count,
                'collection_name': self.collection_name,
                'embedding_dim': self.embedding_dim,
                'binary_dim': self.binary_dim
            }
            
        except MilvusException as e:
            logger.error(f"Error getting stats: {e}")
            # Return basic info if detailed stats fail
            return {
                'collection_name': self.collection_name,
                'embedding_dim': self.embedding_dim,
                'binary_dim': self.binary_dim
            }
    
    def drop_collection(self) -> None:
        """Drop the collection (careful!)."""
        try:
            if utility.has_collection(self.collection_name):
                utility.drop_collection(self.collection_name)
                logger.info(f"Dropped collection: {self.collection_name}")
            else:
                logger.info(f"Collection {self.collection_name} does not exist")
                
        except MilvusException as e:
            logger.error(f"Error dropping collection: {e}")
            raise
    
    def setup(self) -> None:
        """Complete setup: connect, create collection, and index."""
        self.connect()
        self.create_collection()
        self.create_index()


class MilvusManager:
    """High-level manager for Milvus operations."""
    
    def __init__(self, 
                 host: Optional[str] = None,
                 port: Optional[str] = None,
                 collection_name: Optional[str] = None,
                 embedding_dim: int = 1536,
                 uri: Optional[str] = None,
                 token: Optional[str] = None):
        """
        Initialize Milvus manager with environment variables support.
        
        Args:
            host: Milvus host (defaults to env MILVUS_HOST)
            port: Milvus port (defaults to env MILVUS_PORT)
            collection_name: Collection name (defaults to env MILVUS_COLLECTION_NAME)
            embedding_dim: Embedding dimension
            uri: Zilliz Cloud URI (defaults to env MILVUS_URI)
            token: Zilliz Cloud token (defaults to env MILVUS_TOKEN)
        """
        # Read from environment variables
        self.uri = uri or os.getenv("MILVUS_URI")
        self.token = token or os.getenv("MILVUS_TOKEN")
        self.host = host or os.getenv("MILVUS_HOST", "localhost")
        self.port = port or os.getenv("MILVUS_PORT", "19530")
        self.collection_name = collection_name or os.getenv("MILVUS_COLLECTION_NAME", "binary_rag_collection")
        self.embedding_dim = embedding_dim
        
        # Initialize the database with appropriate connection method
        self.db = MilvusVectorDB(
            host=self.host,
            port=self.port,
            collection_name=self.collection_name,
            embedding_dim=embedding_dim,
            uri=self.uri,
            token=self.token
        )
    
    def initialize(self) -> None:
        """Initialize the database."""
        self.db.setup()
    
    def store_embeddings(self, 
                        binary_embeddings: np.ndarray, 
                        metadata_list: List[Dict[str, Any]]) -> List[int]:
        """Store binary embeddings."""
        return self.db.insert_data(binary_embeddings, metadata_list)
    
    def search_similar(self, 
                      query_binary: np.ndarray, 
                      top_k: int = 5) -> Tuple[List[Dict[str, Any]], List[float]]:
        """Search for similar vectors."""
        return self.db.search(query_binary, top_k)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        return self.db.get_collection_stats()


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Initialize manager
    manager = MilvusManager()
    
    try:
        # Initialize database
        manager.initialize()
        
        # Create some sample binary data
        # In practice, this would come from binary_quantization.py
        sample_binary = np.random.randint(0, 256, (3, 192), dtype=np.uint8)  # 192 = 1536/8
        sample_metadata = [
            {'text': 'Sample text 1', 'node_id': 'node_1', 'metadata': {}},
            {'text': 'Sample text 2', 'node_id': 'node_2', 'metadata': {}},
            {'text': 'Sample text 3', 'node_id': 'node_3', 'metadata': {}}
        ]
        
        # Store data
        ids = manager.store_embeddings(sample_binary, sample_metadata)
        print(f"Stored vectors with IDs: {ids}")
        
        # Search
        query_binary = np.random.randint(0, 256, 192, dtype=np.uint8)
        results, distances = manager.search_similar(query_binary, top_k=2)
        
        print("Search results:")
        for i, (result, distance) in enumerate(zip(results, distances)):
            print(f"{i+1}. Text: {result['text'][:50]}...")
            print(f"   Distance: {distance}")
        
        # Get stats
        stats = manager.get_stats()
        print(f"Collection stats: {stats}")
        
    except Exception as e:
        logger.error(f"Example failed: {e}")
        print(f"Error: {e}")
        print("Note: Make sure Milvus is running locally on port 19530")