"""
MCP (Model Context Protocol) Tools for Document Processing.

Contains 3 tools:
1. read_file - Read text files
2. chunk_and_store - Split text into chunks and store in database
3. search_document - Search for relevant chunks
"""

from langchain_core.tools import tool
from embeddings import LocalEmbeddingModel
import chromadb
import uuid
import logging

logger = logging.getLogger(__name__)

embedding_model = LocalEmbeddingModel()

chroma_client = chromadb.PersistentClient(path="./db/chroma")

collection = chroma_client.get_or_create_collection("documents")

# Global cache for file contents
_file_cache = {}

@tool
def read_file(path: str) -> str:
    """Read text file from disk and cache it"""
    logger.info(f"\nTOOL CALLED: read_file with path={path}")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    _file_cache[path] = content
    logger.info(f"File read successfully, length={len(content)} characters\n")
    return f"File '{path}' loaded successfully ({len(content)} characters). Now use chunk_and_store with the same path."

@tool
def chunk_and_store(path: str) -> str:
    """Split cached file into chunks and store in vector database. Use the same path from read_file."""
    logger.info(f"\nTOOL CALLED: chunk_and_store with path={path}")
    
    if path not in _file_cache:
        return f"Error: File '{path}' not found. Please use read_file first."
    
    text = _file_cache[path]
    logger.info(f"Retrieved {len(text)} characters from cache")
    
    # Split into chunks
    max_chars = 500
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    
    logger.info(f"   Created {len(chunks)} chunks")
    
    # Store automatically
    embeddings = embedding_model.embed(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
    )
    
    logger.info(f"Stored {len(chunks)} chunks successfully in ChromaDB\n")
    return f"Successfully split into {len(chunks)} chunks and stored in database."

@tool
def search_document(question: str) -> str:
    """Search for relevant information in stored document chunks to answer a question."""
    
    logger.info("\n" + "="*100)
    logger.info("SEMANTIC SEARCH")
    logger.info("="*100)
    logger.info(f"Query: {question}")
    
    query_embedding = embedding_model.embed([question])[0]
    
    logger.info("\n" + "-"*100)
    logger.info("QUERY EMBEDDING ANALYSIS")
    logger.info("-"*100)
    logger.info(f"Dimension: {len(query_embedding)}")
    logger.info(f"First 10 values: {[round(v, 4) for v in query_embedding[:10]]}")
    logger.info(f"Last 10 values: {[round(v, 4) for v in query_embedding[-10:]]}")
    logger.info(f"L2 Norm: {sum(v**2 for v in query_embedding)**0.5:.6f}")
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "distances", "embeddings"]
    )
    
    if results["documents"] and len(results["documents"]) > 0:
        num_results = len(results["documents"][0])
        
        logger.info("\n" + "="*100)
        logger.info(f"SEARCH RESULTS: {num_results} CHUNKS FOUND")
        logger.info("="*100)
        
        for i in range(num_results):
            doc = results["documents"][0][i]
            distance = results["distances"][0][i]
            chunk_embedding = results["embeddings"][0][i]
            similarity = 1 - distance
            
            logger.info("\n" + "-"*100)
            logger.info(f"CHUNK {i+1} OF {num_results}")
            logger.info("-"*100)
            logger.info(f"Similarity Score: {similarity:.6f}")
            logger.info(f"Distance: {distance:.6f}")
            
            logger.info("\nChunk Embedding:")
            logger.info(f"  Dimension: {len(chunk_embedding)}")
            logger.info(f"  First 10: {[round(v, 4) for v in chunk_embedding[:10]]}")
            logger.info(f"  Last 10: {[round(v, 4) for v in chunk_embedding[-10:]]}")
            logger.info(f"  L2 Norm: {sum(v**2 for v in chunk_embedding)**0.5:.6f}")
            
            logger.info("\nChunk Text:")
            logger.info(f"{doc}")
        
        logger.info("\n" + "="*100)
        logger.info("SEARCH COMPLETED")
        logger.info("="*100 + "\n")
        
        return "\n\n".join(results["documents"][0])
    
    logger.info("\n" + "="*100)
    logger.info("NO RESULTS FOUND")
    logger.info("="*100 + "\n")
    return "No relevant information found."

