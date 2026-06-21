#!/usr/bin/env python3
"""
Example demonstrating the complete transformation pipeline:
PDF -> Reader -> Document -> Chunker -> Embedding
"""

from io import StringIO
from src.document.v1 import Document
from src.chunker.v1 import NaiveChunker
from src.embedding.naive import NaiveEmbedding

def main():
    print("=== Complete Transformation Pipeline Example ===\n")
    
    # Step 1: Source - Create mock PDF content (since we don't have a real PDF)
    print("1. SOURCE (Mock PDF content):")
    mock_pdf_content = """
    This is a mock PDF document for demonstration purposes.
    It contains several paragraphs of text to show the transformation process.
    
    The first paragraph introduces the topic of machine learning.
    Machine learning is a subset of artificial intelligence that focuses on 
    algorithms that can learn from data and make predictions or decisions.
    
    The second paragraph discusses deep learning approaches.
    Deep learning uses neural networks with multiple layers to model 
    complex patterns in data.
    
    Finally, the third paragraph covers practical applications.
    These applications include computer vision, natural language processing,
    and autonomous vehicles.
    """
    
    print("Content preview:")
    lines = mock_pdf_content.strip().split('\n')
    for i, line in enumerate(lines[:20]):
        print(f"{i+1:2d}: {line}")
    print(f"... (truncated to 20 lines)\n")
    
    # Step 2: Reader - Convert PDF to text (simulated)
    print("2. READER (PDF to Text Conversion):")
    print("PDF text extraction completed.")
    print("Extracted text preview:")
    extracted_text = mock_pdf_content
    extracted_lines = extracted_text.strip().split('\n')
    for i, line in enumerate(extracted_lines[:20]):
        print(f"{i+1:2d}: {line}")
    print(f"... (truncated to 20 lines)\n")
    
    # Step 3: Document - Store processed content
    print("3. DOCUMENT (Content Storage):")
    # Create document with the extracted text
    document = Document()
    document = document.from_markdown(extracted_text, "sample.pdf")
    print(f"Document created with name: {document.name}")
    print(f"Document source: {document.source}")
    print(f"Text lines stored: {len(document.text)}")
    print("First few lines of document text:")
    for i, line in enumerate(document.text[:20]):
        print(f"{i+1:2d}: {line}")
    print(f"... (truncated to 20 lines)\n")
    
    # Step 4: Chunker - Split text into chunks
    print("4. CHUNKER (Text Chunking):")
    chunker = NaiveChunker(chunk_size=512)
    chunks = chunker.chunk(extracted_text)
    print(f"Text split into {len(chunks)} chunks")
    print("First chunk preview:")
    first_chunk = chunks[0]
    for i, line in enumerate(first_chunk[:20]):
        print(f"{i+1:2d}: {line}")
    print(f"... (truncated to 20 lines)\n")
    
    # Step 5: Embedding - Generate embeddings
    print("5. EMBEDDING (Generating Embeddings):")
    embedding = NaiveEmbedding(chunker)
    embeddings = embedding.embed_documents([extracted_text])
    print(f"Generated {len(embeddings)} embeddings")
    print(f"Each embedding dimension: {len(embeddings[0]) if embeddings else 0}")
    print("First embedding vector (first 10 values):")
    if embeddings:
        print(embeddings[0][:10])
    print("\nFirst query embedding:")
    query_embedding = embedding.embed_query("What is machine learning?")
    print(f"Query embedding dimension: {len(query_embedding)}")
    print("First 10 values of query embedding:")
    print(query_embedding[:10])
    
    print("\n=== Process Complete ===")

if __name__ == "__main__":
    main()