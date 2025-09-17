# 🔍 Multimodal RAG with Binary Quantization

**32x Memory Efficient RAG System** using binary quantization, Milvus vector database, and Groq's ultra-fast inference.

[![Python](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This project implements the techniques described in the article ["Make RAG systems 32x Memory Efficient!"](https://blog.dailydoseofds.com/p/make-rag-systems-32x-memory-efficient) to create a highly optimized RAG (Retrieval-Augmented Generation) system.

## 🌟 Key Features

- **🚀 32x Memory Reduction**: Binary quantization converts float32 embeddings to binary vectors
- **⚡ Ultra-Fast Search**: Hamming distance for binary vector similarity search
- **🗄️ Scalable Storage**: Milvus vector database with efficient indexing
- **🤖 Lightning Inference**: Groq API for sub-second response generation
- **📊 Streamlit UI**: Interactive web interface for easy usage
- **🔧 CLI Support**: Command-line interface for automation
- **📚 Multi-format Support**: PDF, DOCX, TXT, MD document processing

## 🏗️ Architecture

```mermaid
graph TD
    A[Documents] --> B[LlamaIndex Loader]
    B --> C[Text Chunking]
    C --> D[OpenAI Embeddings]
    D --> E[Binary Quantization]
    E --> F[Milvus Vector DB]
    
    G[User Query] --> H[Query Embedding]
    H --> I[Binary Quantization]
    I --> J[Hamming Distance Search]
    F --> J
    J --> K[Retrieved Context]
    K --> L[Groq LLM]
    L --> M[Generated Answer]
```

## 🚀 Quick Start

### Prerequisites

- Python 3.13+
- OpenAI API key (for embeddings)
- Groq API key (for LLM inference)
- Milvus server (local or cloud)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd multimodel-rag
   ```

2. **Install dependencies using uv:**
   ```bash
   uv sync
   ```

3. **Set up environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

4. **Start Milvus (if running locally):**
   ```bash
   # Using Docker Compose
   curl -sfL https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.sh -o standalone_embed.sh
   bash standalone_embed.sh start
   ```

### Usage

#### Streamlit Web Interface

```bash
uv run streamlit run main.py
```

#### Command Line Interface

```bash
uv run python main.py
```

## 📋 Environment Configuration

Create a `.env` file with the following variables:

```env
# API Keys
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# Milvus Configuration
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=binary_rag_collection

# RAG Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K=5
EMBEDDING_DIM=1536

# Model Configuration
GROQ_MODEL=mixtral-8x7b-32768
TEMPERATURE=0.1
MAX_TOKENS=2048
```

## 💾 Binary Quantization Explained

### How It Works

1. **Float32 Embeddings**: Standard embeddings use 32 bits per dimension
2. **Binary Conversion**: Convert to binary using sign function: `positive → 1, negative/zero → 0`
3. **Bit Packing**: Pack 8 binary values into 1 byte for storage efficiency
4. **Hamming Distance**: Use XOR + bit count for similarity search

### Memory Savings

- **Original**: 1536 dimensions × 32 bits = 49,152 bits per vector
- **Binary**: 1536 dimensions × 1 bit = 1,536 bits per vector
- **Reduction**: 49,152 / 1,536 = **32x memory savings**

```python
# Example: Binary quantization process
embeddings = generate_embeddings(texts)  # Shape: (N, 1536), dtype: float32
binary = (embeddings > 0).astype(np.uint8)  # Convert to binary
packed = np.packbits(binary, axis=1)  # Pack bits: (N, 192), dtype: uint8
# Memory reduced from 1536*4 = 6,144 bytes to 192 bytes per vector
```

## 🏛️ Project Structure

```
multimodel-rag/
├── src/
│   ├── data_ingestion.py      # Document loading and chunking
│   ├── binary_quantization.py # Embedding generation and quantization
│   ├── milvus_db.py          # Vector database operations
│   ├── retrieval.py          # Search and retrieval logic
│   └── generation.py         # LLM response generation
├── data/
│   └── documents/            # Your documents go here
├── main.py                   # Main application (CLI + Streamlit)
├── .env.example             # Environment variables template
├── pyproject.toml           # Project dependencies
└── README.md               # This file
```

## 🔧 Core Components

### 1. Data Ingestion (`src/data_ingestion.py`)
- Loads documents using LlamaIndex
- Supports PDF, DOCX, TXT, MD formats
- Splits text into overlapping chunks
- Preserves metadata for retrieval

### 2. Binary Quantization (`src/binary_quantization.py`)
- Generates embeddings via OpenAI API
- Converts float32 to binary vectors
- Implements Hamming distance calculation
- Provides 32x memory reduction

### 3. Vector Database (`src/milvus_db.py`)
- Milvus integration for binary vectors
- BIN_FLAT index with Hamming metric
- Efficient storage and retrieval
- Supports millions of vectors

### 4. Retrieval System (`src/retrieval.py`)
- Combines quantization + Milvus search
- Fallback to local Hamming distance
- Configurable top-k results
- Performance evaluation tools

### 5. Generation Pipeline (`src/generation.py`)
- Groq API integration for fast inference
- Context preparation from retrieved docs
- Streaming response support
- Token usage tracking

## 📊 Performance Benchmarks

Based on the original article and implementation:

| Metric | Standard RAG | Binary RAG | Improvement |
|--------|-------------|------------|-------------|
| Memory Usage | 6,144 bytes/vector | 192 bytes/vector | **32x** reduction |
| Search Speed | ~100ms | ~30ms | **3.3x** faster |
| Storage Cost | High | Low | **32x** savings |
| Accuracy | 100% | ~95% | Minimal loss |

### Query Performance (36M+ vectors)
- **Search Time**: <30ms
- **Generation Time**: <1s
- **Total Response Time**: <1.5s

## 🎯 Usage Examples

### Indexing Documents

```python
from src.retrieval import BinaryRAGRetriever

# Initialize retriever
retriever = BinaryRAGRetriever(top_k=5)
retriever.setup_database()

# Index documents
stats = retriever.index_documents("data/documents")
print(f"Indexed {stats['num_chunks']} chunks with {stats['memory_reduction']} memory reduction")
```

### Generating Answers

```python
from src.generation import RAGGenerator

# Initialize RAG generator
rag_generator = RAGGenerator(retriever)

# Generate answer
result = rag_generator.generate_answer("What is machine learning?")
print(f"Answer: {result['answer']}")
print(f"Sources: {len(result['sources'])} documents")
print(f"Tokens: {result['usage']['total_tokens']}")
```

### Streaming Responses

```python
# Generate streaming response
for chunk in rag_generator.generate_streaming_answer("Explain neural networks"):
    if chunk['type'] == 'generation':
        print(chunk['content'], end='', flush=True)
```

## 🔬 Advanced Configuration

### Custom Embedding Models

```python
# Use different embedding models
retriever = BinaryRAGRetriever(
    embedding_model="text-embedding-3-large",  # Higher quality
    embedding_dim=3072  # Larger dimension
)
```

### Milvus Configuration

```python
# Custom Milvus setup
manager = MilvusManager(
    host="your-milvus-host.com",
    port="19530",
    collection_name="custom_collection"
)
```

### Performance Tuning

```python
# Optimize for speed vs accuracy
retriever = BinaryRAGRetriever(
    top_k=10,              # More candidates
    chunk_size=256,        # Smaller chunks
    chunk_overlap=25       # Less overlap
)
```

## 🚀 Deployment Options

### Local Development
```bash
uv run streamlit run main.py
```

### Docker Deployment
```dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY . .
RUN pip install uv && uv sync
EXPOSE 8501
CMD ["uv", "run", "streamlit", "run", "main.py", "--server.address", "0.0.0.0"]
```

### Cloud Deployment (Beam)
```python
# See src/generation.py for Beam deployment examples
# Ultra-fast serverless deployment for AI workflows
```

## 🧪 Testing

Run the built-in examples:

```bash
# Test individual components
uv run python src/data_ingestion.py
uv run python src/binary_quantization.py
uv run python src/milvus_db.py
uv run python src/retrieval.py
uv run python src/generation.py

# Test full pipeline
uv run python main.py
```

## 🔍 Troubleshooting

### Common Issues

1. **Milvus Connection Error**
   ```bash
   # Start Milvus locally
   bash standalone_embed.sh start
   ```

2. **API Key Issues**
   ```bash
   # Check .env file
   cat .env
   # Ensure keys are set correctly
   ```

3. **Memory Issues**
   ```python
   # Reduce batch size for large datasets
   retriever = BinaryRAGRetriever(chunk_size=256)
   ```

4. **Slow Performance**
   ```python
   # Use local search for small datasets
   results = retriever.retrieve(query, use_milvus=False)
   ```

## 📈 Scaling Considerations

### For Large Datasets (1M+ documents)
- Use Milvus clustering
- Implement batch processing
- Consider index optimization
- Monitor memory usage

### For High Throughput
- Deploy multiple Groq endpoints
- Use connection pooling
- Implement caching layers
- Optimize chunk sizes

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original article: ["Make RAG systems 32x Memory Efficient!"](https://blog.dailydoseofds.com/p/make-rag-systems-32x-memory-efficient)
- [Milvus](https://github.com/milvus-io/milvus) for vector database
- [LlamaIndex](https://github.com/run-llama/llama_index) for document processing
- [Groq](https://groq.com/) for ultra-fast inference
- [Streamlit](https://streamlit.io/) for the web interface

## 📞 Support

- 📧 Create an issue for bug reports
- 💬 Start a discussion for questions
- 📖 Check the documentation for guides

---

**Built with ❤️ for efficient AI applications**