"""
Multimodal RAG System with Binary Quantization for 32x Memory Efficiency
Main application file that orchestrates the entire RAG pipeline.

Based on the article: "Make RAG systems 32x Memory Efficient!"
- Uses binary quantization for 32x memory reduction
- Milvus vector database with Hamming distance search
- Groq for ultra-fast LLM inference
- LlamaIndex for document processing
"""

import os
import sys
import logging
import streamlit as st
from typing import Optional
from dotenv import load_dotenv

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_ingestion import DocumentLoader, create_sample_documents
from src.binary_quantization import BinaryQuantizer
from src.milvus_db import MilvusManager
from src.retrieval import BinaryRAGRetriever
from src.generation import RAGGenerator

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultimodalRAGApp:
    """Main application class for the multimodal RAG system."""
    
    def __init__(self):
        """Initialize the RAG application."""
        self.retriever: Optional[BinaryRAGRetriever] = None
        self.rag_generator: Optional[RAGGenerator] = None
        self.is_initialized = False
        
    def initialize(self):
        """Initialize all components of the RAG system."""
        try:
            st.info("🔧 Initializing RAG system components...")
            
            # Initialize retriever
            self.retriever = BinaryRAGRetriever(
                embedding_model="text-embedding-3-small",
                top_k=int(os.getenv("TOP_K", 5)),
                chunk_size=int(os.getenv("CHUNK_SIZE", 512)),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 50))
            )
            
            # Setup database
            self.retriever.setup_database()
            
            # Initialize RAG generator
            self.rag_generator = RAGGenerator(
                retriever=self.retriever,
                groq_model=os.getenv("GROQ_MODEL", "mixtral-8x7b-32768"),
                temperature=float(os.getenv("TEMPERATURE", 0.1)),
                max_tokens=int(os.getenv("MAX_TOKENS", 2048))
            )
            
            self.is_initialized = True
            st.success("✅ RAG system initialized successfully!")
            
        except Exception as e:
            st.error(f"❌ Error initializing RAG system: {e}")
            logger.error(f"Initialization error: {e}")
            raise
    
    def index_documents(self, data_path: str) -> dict:
        """Index documents from the specified path."""
        try:
            if not self.is_initialized or self.retriever is None:
                raise ValueError("RAG system not initialized")
            
            st.info(f"📚 Indexing documents from {data_path}...")
            stats = self.retriever.index_documents(data_path)
            st.success(f"✅ Indexed {stats['num_chunks']} chunks from {stats['num_documents']} documents")
            return stats
            
        except Exception as e:
            st.error(f"❌ Error indexing documents: {e}")
            logger.error(f"Indexing error: {e}")
            raise
    
    def generate_answer(self, query: str, use_milvus: bool = True) -> dict:
        """Generate answer for the given query."""
        try:
            if not self.is_initialized or self.retriever is None or self.rag_generator is None:
                raise ValueError("RAG system not initialized")
            
            if not self.retriever.is_indexed:
                raise ValueError("No documents indexed. Please index documents first.")
            
            return self.rag_generator.generate_answer(query, use_milvus=use_milvus)
            
        except Exception as e:
            logger.error(f"Answer generation error: {e}")
            raise
    
    def generate_streaming_answer(self, query: str, use_milvus: bool = True):
        """Generate streaming answer for the given query."""
        try:
            if not self.is_initialized or self.retriever is None or self.rag_generator is None:
                raise ValueError("RAG system not initialized")
            
            if not self.retriever.is_indexed:
                raise ValueError("No documents indexed. Please index documents first.")
            
            return self.rag_generator.generate_streaming_answer(query, use_milvus=use_milvus)
            
        except Exception as e:
            logger.error(f"Streaming answer generation error: {e}")
            raise


def main_streamlit():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="🚀 Fastest RAG Stack powered by Milvus and Groq",
        page_icon="�",
        layout="wide"
    )
    
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 20px;">
        <h1>🚀 Fastest RAG Stack powered by <span style="color: #00D4AA;">milvus</span> and groq</h1>
        <p style="color: #666;">This app is deployed on ⚡ beam</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'app' not in st.session_state:
        st.session_state.app = MultimodalRAGApp()
        st.session_state.initialized = False
        st.session_state.indexed = False
        st.session_state.messages = []
        st.session_state.processing_status = ""
    
    # Auto-initialize the system
    if not st.session_state.initialized:
        try:
            with st.spinner("🔧 Initializing RAG system..."):
                st.session_state.app.initialize()
                st.session_state.initialized = True
                
                # Check if documents are already indexed
                if st.session_state.app.retriever and st.session_state.app.retriever.is_indexed:
                    st.session_state.indexed = True
                    st.session_state.processing_status = "✅ Documents ready for chat!"
                
        except Exception as e:
            st.error(f"❌ Error initializing RAG system: {e}")
            return
    
    # Sidebar for document upload and status
    with st.sidebar:
        st.header("📄 Document Upload")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'docx', 'md'],
            help="Upload documents to chat about"
        )
        
        # Process uploaded files
        if uploaded_files and st.button("Process Documents", type="primary"):
            try:
                # Save uploaded files temporarily
                import tempfile
                import shutil
                
                with tempfile.TemporaryDirectory() as temp_dir:
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                    
                    # Index the documents
                    with st.spinner("🔍 Processing and indexing documents..."):
                        stats = st.session_state.app.index_documents(temp_dir)
                        st.session_state.indexed = True
                        st.session_state.processing_status = f"✅ Document processed and ready for chat!"
                        st.success(f"✅ Processed {stats['num_chunks']} chunks from {stats['num_documents']} documents")
                        st.rerun()
                        
            except Exception as e:
                st.error(f"❌ Error processing documents: {e}")
        
        # Sample documents option
        st.subheader("📚 Or Use Sample Documents")
        if st.button("Load Sample Documents"):
            try:
                data_path = "data/documents"
                # Auto-create sample documents if they don't exist
                if not os.path.exists(data_path):
                    create_sample_documents(data_path)
                
                with st.spinner("📚 Loading sample documents..."):
                    stats = st.session_state.app.index_documents(data_path)
                    st.session_state.indexed = True
                    st.session_state.processing_status = "✅ Sample documents loaded and ready for chat!"
                    st.success("✅ Sample documents loaded!")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Error loading sample documents: {e}")
        
        # Status display
        if st.session_state.processing_status:
            st.success(st.session_state.processing_status)
        
        if st.session_state.indexed:
            st.info("Ready to Chat! 💬")
    
    # Main chat interface
    if st.session_state.indexed:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    # Display answer
                    st.write(message["content"])
                    
                    # Display sources if available
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 Sources"):
                            for source in message["sources"]:
                                st.write(f"**Source {source['rank']}** (Score: {source['similarity_score']:.3f})")
                                st.write(source['text_preview'])
                                st.divider()
                else:
                    st.write(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your document..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.write(prompt)
            
            # Generate and display assistant response
            with st.chat_message("assistant"):
                try:
                    # Create placeholder for streaming response
                    response_placeholder = st.empty()
                    sources_placeholder = st.empty()
                    
                    # Initialize variables for streaming
                    full_response = ""
                    sources_data = []
                    
                    # Stream the response
                    for chunk in st.session_state.app.generate_streaming_answer(prompt, use_milvus=True):
                        if chunk['type'] == 'retrieval':
                            # Store sources for later display
                            sources_data = chunk.get('sources', [])
                            
                        elif chunk['type'] == 'generation':
                            # Update the response as it streams
                            full_response += chunk['content']
                            response_placeholder.write(full_response + "▌")  # Add cursor effect
                            
                        elif chunk['type'] == 'final':
                            # Final response, remove cursor
                            full_response = chunk['content']
                            response_placeholder.write(full_response)
                            
                        elif chunk['type'] == 'error':
                            # Handle errors
                            response_placeholder.error(chunk['content'])
                            full_response = chunk['content']
                            break
                    
                    # Display sources after response is complete
                    if sources_data:
                        with sources_placeholder.expander("📚 Sources"):
                            for source in sources_data:
                                try:
                                    rank = source.get('rank', 'N/A') if isinstance(source, dict) else 'N/A'
                                    score = source.get('similarity_score', 0.0) if isinstance(source, dict) else 0.0
                                    preview = source.get('text_preview', str(source)) if isinstance(source, dict) else str(source)
                                    st.write(f"**Source {rank}** (Score: {score:.3f})")
                                    st.write(preview)
                                    st.divider()
                                except Exception as e:
                                    st.write(f"Source: {str(source)}")
                                    st.divider()
                    
                    # Add assistant response to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": sources_data
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Error generating answer: {e}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    else:
        # Welcome screen when no documents are loaded
        st.markdown("""
        <div style="text-align: center; padding: 50px;">
            <h2>Welcome to the Fastest RAG Stack! 🚀</h2>
            <p style="font-size: 18px; color: #666;">
                Upload your documents using the sidebar to get started, or load sample documents to try it out.
            </p>
            <br>
            <div style="background: linear-gradient(90deg, #ff6b6b, #4ecdc4); color: white; padding: 20px; border-radius: 10px; margin: 20px 0;">
                <h3>🔥 Features</h3>
                <p>✨ 32x Memory Efficient with Binary Quantization</p>
                <p>⚡ Lightning Fast Search with Milvus Vector Database</p>
                <p>🤖 Ultra-Fast LLM Inference with Groq</p>
                <p>📄 Support for PDF, TXT, DOCX, and Markdown files</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Example questions
        st.subheader("� Example Questions You Can Ask:")
        example_questions = [
            "What is DSPy?",
            "What is this paper about?", 
            "Explain the main concepts in the document",
            "What are the key findings?",
            "Summarize the methodology"
        ]
        
        cols = st.columns(len(example_questions))
        for i, question in enumerate(example_questions):
            with cols[i]:
                if st.button(question, key=f"example_{i}", use_container_width=True):
                    if st.session_state.indexed:
                        # Auto-fill the question
                        st.session_state.temp_question = question
                        st.rerun()
                    else:
                        st.warning("Please upload documents first!")
    
def main_cli():
    """Command-line interface for the RAG system."""
    print("🔍 Multimodal RAG with Binary Quantization")
    print("=" * 50)
    
    # Initialize app
    app = MultimodalRAGApp()
    
    try:
        # Initialize system
        print("🔧 Initializing RAG system...")
        app.initialize()
        print("✅ System initialized!")
        
        # Create sample documents
        data_path = "data/documents"
        if not os.path.exists(data_path):
            print("📚 Creating sample documents...")
            create_sample_documents(data_path)
            print(f"✅ Sample documents created in {data_path}")
        
        # Index documents
        print("📊 Indexing documents...")
        stats = app.index_documents(data_path)
        print(f"✅ Indexed {stats['num_chunks']} chunks from {stats['num_documents']} documents")
        print(f"📈 Memory reduction: {stats['memory_reduction']}")
        
        # Interactive query loop
        print("\n💬 Enter your questions (type 'quit' to exit):")
        print("-" * 50)
        
        while True:
            query = input("\n🔍 Query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            try:
                print("🤔 Generating answer...")
                result = app.generate_answer(query)
                
                print(f"\n📝 Answer:")
                print(result['answer'])
                
                print(f"\n📊 Stats:")
                print(f"   🔍 Retrieved: {result['retrieval_count']} documents")
                print(f"   🎯 Tokens: {result['usage']['total_tokens']}")
                print(f"   🤖 Model: {result['model']}")
                
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\n👋 Goodbye!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0


def main():
    """Default main function for backward compatibility."""
    return main_cli()


if __name__ == "__main__":
    # Always run Streamlit mode when called directly
    main_streamlit()
