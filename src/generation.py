"""
Generation pipeline using Groq for ultra-fast LLM inference.
Combines retrieved context with user queries for enhanced responses.
"""

import os
from typing import List, Dict, Any, Optional
from groq import Groq
import logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class GroqGenerator:
    """LLM generation using Groq's ultra-fast inference."""
    
    def __init__(self, 
                 model: str = "mixtral-8x7b-32768",
                 temperature: float = 0.1,
                 max_tokens: int = 2048):
        """
        Initialize Groq generator.
        
        Args:
            model: Groq model to use
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize Groq client
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.client = Groq(api_key=api_key)
        logger.info(f"Initialized Groq generator with model: {model}")
    
    def generate_response(self, 
                         query: str, 
                         context: str,
                         system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate response using retrieved context.
        
        Args:
            query: User query
            context: Retrieved context from RAG
            system_prompt: Optional system prompt override
            
        Returns:
            Generation result with response and metadata
        """
        try:
            # Default system prompt for RAG
            if system_prompt is None:
                system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
                
Guidelines:
- Use the provided context to answer the question accurately
- If the context doesn't contain relevant information, say so clearly
- Don't make up information not present in the context
- Provide concise but comprehensive answers
- Cite specific parts of the context when relevant"""
            
            # Construct the prompt
            user_prompt = f"""Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context above."""
            
            # Generate response using Groq
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                top_p=1,
                stream=False,
                stop=None
            )
            
            # Extract response details
            usage_info = response.usage if response.usage else None
            result = {
                'response': response.choices[0].message.content,
                'model': self.model,
                'usage': {
                    'prompt_tokens': usage_info.prompt_tokens if usage_info else 0,
                    'completion_tokens': usage_info.completion_tokens if usage_info else 0,
                    'total_tokens': usage_info.total_tokens if usage_info else 0
                } if usage_info else {},
                'finish_reason': response.choices[0].finish_reason
            }
            
            logger.info(f"Generated response using {self.model}")
            logger.info(f"Token usage: {result['usage']}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def generate_streaming_response(self, 
                                  query: str, 
                                  context: str,
                                  system_prompt: Optional[str] = None):
        """
        Generate streaming response for real-time display.
        
        Args:
            query: User query
            context: Retrieved context
            system_prompt: Optional system prompt override
            
        Yields:
            Response chunks as they're generated
        """
        try:
            # Default system prompt for RAG
            if system_prompt is None:
                system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
                
Guidelines:
- Use the provided context to answer the question accurately
- If the context doesn't contain relevant information, say so clearly
- Don't make up information not present in the context
- Provide concise but comprehensive answers
- Cite specific parts of the context when relevant"""
            
            # Construct the prompt
            user_prompt = f"""Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context above."""
            
            # Generate streaming response
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                top_p=1,
                stream=True,
                stop=None
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            raise


class RAGGenerator:
    """High-level RAG generator that combines retrieval and generation."""
    
    def __init__(self, 
                 retriever,
                 groq_model: str = "mixtral-8x7b-32768",
                 temperature: float = 0.1,
                 max_tokens: int = 2048,
                 context_window: int = 4000):
        """
        Initialize RAG generator.
        
        Args:
            retriever: BinaryRAGRetriever instance
            groq_model: Groq model for generation
            temperature: Generation temperature
            max_tokens: Max tokens to generate
            context_window: Max context length to use
        """
        self.retriever = retriever
        self.context_window = context_window
        
        self.generator = GroqGenerator(
            model=groq_model,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        logger.info("Initialized RAG generator")
    
    def generate_answer(self, 
                       query: str, 
                       use_milvus: bool = True,
                       include_sources: bool = True) -> Dict[str, Any]:
        """
        Generate answer to query using RAG pipeline.
        
        Args:
            query: User query
            use_milvus: Whether to use Milvus for retrieval
            include_sources: Whether to include source information
            
        Returns:
            Complete RAG response with answer and metadata
        """
        try:
            # Step 1: Retrieve relevant context
            logger.info(f"Processing query: '{query[:50]}...'")
            retrieved_docs = self.retriever.retrieve(query, use_milvus=use_milvus)
            
            if not retrieved_docs:
                return {
                    'answer': "I couldn't find any relevant information to answer your question.",
                    'query': query,
                    'sources': [],
                    'retrieval_count': 0
                }
            
            # Step 2: Prepare context from retrieved documents
            context = self._prepare_context(retrieved_docs)
            
            # Step 3: Generate response
            generation_result = self.generator.generate_response(query, context)
            
            # Step 4: Prepare final response
            response = {
                'answer': generation_result['response'],
                'query': query,
                'model': generation_result['model'],
                'usage': generation_result['usage'],
                'retrieval_count': len(retrieved_docs),
                'finish_reason': generation_result['finish_reason']
            }
            
            if include_sources:
                response['sources'] = self._prepare_sources(retrieved_docs)
                response['context_used'] = context[:500] + "..." if len(context) > 500 else context
            
            logger.info(f"Generated answer for query (tokens: {generation_result['usage']['total_tokens']})")
            return response
            
        except Exception as e:
            logger.error(f"Error in RAG generation: {e}")
            raise
    
    def generate_streaming_answer(self, 
                                query: str, 
                                use_milvus: bool = True):
        """
        Generate streaming answer for real-time display.
        
        Args:
            query: User query
            use_milvus: Whether to use Milvus for retrieval
            
        Yields:
            Response chunks and metadata
        """
        try:
            # Retrieve context
            retrieved_docs = self.retriever.retrieve(query, use_milvus=use_milvus)
            
            if not retrieved_docs:
                yield {
                    'type': 'final',
                    'content': "I couldn't find any relevant information to answer your question.",
                    'sources': []
                }
                return
            
            # Prepare context
            context = self._prepare_context(retrieved_docs)
            
            # Yield retrieval info
            yield {
                'type': 'retrieval',
                'retrieval_count': len(retrieved_docs),
                'sources': self._prepare_sources(retrieved_docs)
            }
            
            # Stream generation
            full_response = ""
            for chunk in self.generator.generate_streaming_response(query, context):
                full_response += chunk
                yield {
                    'type': 'generation',
                    'content': chunk
                }
            
            # Final response
            yield {
                'type': 'final',
                'content': full_response,
                'query': query
            }
            
        except Exception as e:
            logger.error(f"Error in streaming RAG generation: {e}")
            yield {
                'type': 'error',
                'content': f"Error: {str(e)}"
            }
    
    def _prepare_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Prepare context string from retrieved documents.
        
        Args:
            retrieved_docs: List of retrieved documents
            
        Returns:
            Formatted context string
        """
        context_parts = []
        current_length = 0
        
        for i, doc in enumerate(retrieved_docs):
            # Format document with similarity score
            doc_text = f"""[Document {i+1}] (Similarity: {doc['similarity_score']:.3f})
{doc['text']}
"""
            
            # Check if adding this document would exceed context window
            if current_length + len(doc_text) > self.context_window:
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n".join(context_parts)
    
    def _prepare_sources(self, retrieved_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Prepare source information from retrieved documents.
        
        Args:
            retrieved_docs: List of retrieved documents
            
        Returns:
            List of source information
        """
        sources = []
        for i, doc in enumerate(retrieved_docs):
            source = {
                'rank': i + 1,
                'similarity_score': doc['similarity_score'],
                'distance': doc['distance'],
                'text_preview': doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text'],
                'node_id': doc['node_id'],
                'source_type': doc.get('source', 'unknown')
            }
            sources.append(source)
        
        return sources


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # This example assumes you have already set up the retriever
    try:
        from src.retrieval import BinaryRAGRetriever
        from src.data_ingestion import create_sample_documents
        
        # Initialize components
        retriever = BinaryRAGRetriever(top_k=3)
        retriever.setup_database()
        
        # Create and index sample documents
        data_path = "data/documents"
        if not os.path.exists(data_path):
            create_sample_documents(data_path)
        
        retriever.index_documents(data_path)
        
        # Initialize RAG generator
        rag_generator = RAGGenerator(retriever)
        
        # Test queries
        test_queries = [
            "What is machine learning and how does it work?",
            "Explain vector databases and their applications",
            "How does binary quantization help with memory efficiency?"
        ]
        
        print("=== RAG Generation Examples ===\n")
        
        for query in test_queries:
            print(f"Query: {query}")
            print("-" * 50)
            
            # Generate answer
            result = rag_generator.generate_answer(query, include_sources=True)
            
            print(f"Answer: {result['answer']}")
            print(f"Model: {result['model']}")
            print(f"Tokens used: {result['usage']['total_tokens']}")
            print(f"Retrieved {result['retrieval_count']} documents")
            
            if 'sources' in result:
                print("\nSources:")
                for source in result['sources'][:2]:  # Show top 2 sources
                    print(f"  {source['rank']}. Similarity: {source['similarity_score']:.3f}")
                    print(f"     Preview: {source['text_preview']}")
            
            print("\n" + "=" * 80 + "\n")
        
        # Test streaming
        print("=== Streaming Example ===\n")
        query = "What are the benefits of using binary quantization in RAG systems?"
        print(f"Streaming query: {query}")
        print("-" * 50)
        
        for chunk in rag_generator.generate_streaming_answer(query):
            if chunk['type'] == 'retrieval':
                print(f"Retrieved {chunk['retrieval_count']} documents")
            elif chunk['type'] == 'generation':
                print(chunk['content'], end='', flush=True)
            elif chunk['type'] == 'final':
                print("\n\nGeneration complete!")
        
    except Exception as e:
        logger.error(f"Example failed: {e}")
        print(f"Error: {e}")
        print("Make sure to set GROQ_API_KEY and OPENAI_API_KEY in your .env file")