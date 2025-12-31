# RAG System with MCP Tools & Ollama

A Retrieval-Augmented Generation (RAG) system that uses MCP (Model Context Protocol) tools for document processing and an open-source language model (Ollama) to generate intelligent answers based on documents.

## Project Overview

This system demonstrates a complete RAG implementation with:
- **ReAct Agent** - Autonomous agent with reasoning and action capabilities
- **3 MCP Tools** - Document reading, chunking, and semantic search
- **Local LLM** - Ollama (Mistral) for privacy and offline operation
- **Vector Database** - ChromaDB for semantic search with embeddings
- **Modular Architecture** - Clean, readable, and well-documented code

## Architecture

See `architecture_simple.txt` for the complete architecture diagram.

**Key Components:**
1. **User Interface** (main.py) - Accepts questions and displays answers
2. **RAG Agent** (rag_agent.py) - Decides which tools to use and in what order
3. **MCP Tools** (tools.py) - Three tools for document processing:
   - `read_file` - Reads text files from disk
   - `chunk_and_store` - Splits text into chunks and stores in vector DB
   - `search_document` - Searches for relevant chunks using semantic similarity
4. **ChromaDB** - Vector database for storing document chunks with embeddings
5. **Embedding Model** (embeddings.py) - Converts text to numerical vectors
6. **Ollama (Mistral)** - Local language model for generating answers

## Installation

### Prerequisites
- Python 3.8 or higher
- Ollama installed on your system

### Step 1: Install Ollama
```bash
# Download from https://ollama.ai
# After installation, pull the Mistral model:
ollama pull mistral
```

### Step 2: Install Python Dependencies
```bash
# Create virtual environment
python -m venv env

# Activate virtual environment
# Windows:
env\Scripts\activate
# Linux/Mac:
source env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Dependencies

The system uses the following technologies:
- **LangChain** - Framework for building agents
- **Ollama** - Local LLM (Mistral 7B)
- **ChromaDB** - Vector database
- **Sentence Transformers** - Embedding model (all-MiniLM-L6-v2)
- **Python 3.8+** - Programming language

## Usage

### Running the System
```bash
python main.py
```

The system will:
1. Prompt you to enter a question
2. Read the document from `data/document.txt`
3. Split it into chunks and store in ChromaDB
4. Search for relevant chunks
5. Generate an answer using Ollama
6. Display the final answer

### Example Questions
- "What is artificial intelligence?"
- "What are the types of machine learning?"
- "What are the applications of AI?"

## Project Structure

```
TESTRAG/
├── main.py                 # Entry point - user interface
├── rag_agent.py           # RAG Agent with ReAct pattern
├── tools.py               # 3 MCP tools (read, chunk, search)
├── embeddings.py          # Embedding model wrapper
├── requirements.txt       # Python dependencies
├── architecture_simple.txt # Architecture diagram
├── data/
│   └── document.txt        # Sample document
├── db/
│   └── chroma/            # ChromaDB storage (auto-created)
└── logs/
    └── app.log            # System logs (auto-created)
```

## How It Works

### Data Flow
1. **User asks a question** → System receives input
2. **Agent decides** → Calls `read_file` tool
3. **File is read** → Content cached in memory
4. **Agent decides** → Calls `chunk_and_store` tool
5. **Text is chunked** → Split into 500-character chunks
6. **Embeddings created** → Each chunk converted to vector
7. **Stored in ChromaDB** → Chunks + embeddings saved
8. **Agent decides** → Calls `search_document` tool
9. **Semantic search** → Finds 3 most relevant chunks
10. **LLM generates answer** → Ollama creates response based on context
11. **User receives answer** → Final answer displayed

### Key Features
- **Autonomous Decision Making** - Agent decides which tools to use
- **Privacy First** - All data stays local, no external API calls
- **Semantic Search** - Finds relevant information by meaning, not just keywords
- **Optimized Performance** - Uses cache to avoid passing large text through LLM
- **Full Logging** - Tracks every action for debugging and monitoring

## Configuration

### Change LLM Model
Edit `rag_agent.py`:
```python
llm = Ollama(model="mistral", temperature=0)
# Try: "llama2", "codellama", etc.
```

### Change Chunk Size
Edit `tools.py`:
```python
max_chars = 500  # Adjust chunk size
```

### Change Number of Search Results
Edit `tools.py` in `search_document`:
```python
n_results=3  # Change to 5, 10, etc.
```

## Troubleshooting

### Ollama Not Responding
```bash
# Start Ollama service
ollama serve
```

### Model Not Found
```bash
# Pull the model
ollama pull mistral
```

### ChromaDB Errors
```bash
# Delete the database and restart
rm -rf db/chroma
python main.py
```

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## Screenshots

See the `sceenshots/` folder for example runs demonstrating:
- System startup
- Question input
- Agent reasoning process
- Tool execution
- Final answer generation

## Assignment Requirements Met

This project fulfills all requirements:

**Architecture Diagram** - Simple diagram showing data flow (`architecture_simple.txt`)  
**6 Components** - User Interface, RAG Agent, 3 MCP Tools, Vector DB, Embedding Model, LLM  
**Component Descriptions** - Each component has a clear one-sentence description  
**Working System** - Fully functional RAG implementation  
**Open Source LLM** - Uses Ollama (Mistral)  
**3 MCP Tools** - read_file, chunk_and_store, search_document  
**RAG Capabilities** - Document retrieval and augmented generation  
**Readable Code** - Clean, modular, well-commented  
**Documentation** - Docstrings and comments throughout  
**Screenshots** - Demonstration of system execution  
**README** - Complete setup and usage instructions  

## Code Quality

- **Modular Design** - Each component in separate file
- **Type Hints** - Clear function signatures
- **Docstrings** - Every function documented
- **Error Handling** - Graceful error management
- **Logging** - Comprehensive logging for debugging
- **Comments** - Inline explanations where needed

## Privacy & Security

- All processing happens locally
- No data sent to external servers
- Documents stay on your machine
- Open source components only

## License

MIT License - Feel free to use and modify

## Development

Built with AI assistance to demonstrate modern RAG architecture and best practices in AI engineering.

---

**Note:** This is an educational project demonstrating RAG system implementation with MCP tools and local LLM.
