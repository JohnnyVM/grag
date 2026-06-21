#!/usr/bin/env python3
"""
Simple example showing the transformation pipeline using doc.text directly
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.document.v1 import Document
from src.chunker.v1 import NaiveChunker
from src.embedding.naive import NaiveEmbedding

def main():
    print("=== Text to Embedding Pipeline Using doc.text ===\n")
    
    # Sample text (equivalent to PDF content)
    text = """
    Artificial Intelligence (AI) is intelligence demonstrated by machines, 
    in contrast to the natural intelligence displayed by humans and animals. 
    Leading AI textbooks define the field as the study of "intelligent agents": 
    any device that perceives its environment and takes actions that maximize 
    its chance of successfully achieving its goals. Colloquially, the term 
    "artificial intelligence" is often used to describe machines that mimic 
    "cognitive" functions that humans associate with the human mind, such as 
    "learning" and "problem solving".
    
    Machine learning is a method of data analysis that automates analytical 
    model building. It is a branch of artificial intelligence based on the 
    idea that systems can learn from data, identify patterns and make 
    decisions with minimal human intervention.
    
    Deep learning is a subset of machine learning that uses neural networks 
    with multiple layers to model complex patterns in data. These networks 
    are inspired by the structure and function of the brain.
    """.strip()
    
    print("1. INPUT TEXT (Source):")
    lines = text.split('\n')
    for i, line in enumerate(lines[:10]):
        print(f"{i+1:2d}: {line}")
    print("...")
    
    # Step 1: Document processing
    print("\n2. DOCUMENT PROCESSING:")
    doc = Document()
    doc = doc.from_markdown(text, "sample.txt")
    print(f"   Document created with {len(doc.text)} text lines")
    print("   First few lines:")
    for i, line in enumerate(doc.text[:5]):
        print(f"   {i+1}: {line}")
    
    # Step 2: Chunking using doc.text directly
    print("\n3. CHUNKING USING doc.text:")
    chunker = NaiveChunker(chunk_size=256)
    # Use doc.text directly for chunking
    chunks = chunker.chunk('\n'.join(doc.text))
    print(f"   Split into {len(chunks)} chunks")
    print("   First chunk preview:")
    for i, line in enumerate(chunks[0][:5]):
        print(f"   {i+1}: {line}")
    
    # Step 3: Embedding using doc.text directly
    print("\n4. EMBEDDING GENERATION:")
    embedding = NaiveEmbedding(chunker)
    # Use doc.text directly for embedding
    embeddings = embedding.embed_documents(doc.text)
    print(f"   Generated {len(embeddings)} embeddings from {len(doc.text)} text lines")
    print(f"   Each embedding has {len(embeddings[0])} dimensions")
    print("   First embedding (first 5 values):")
    print(f"   {embeddings[0][:5]}")
    
    print("\n5. QUERY EMBEDDING:")
    query_embedding = embedding.embed_query("What is machine learning?")
    print(f"   Query embedding has {len(query_embedding)} dimensions")
    print("   First 5 values:")
    print(f"   {query_embedding[:5]}")
    
    print("\n=== Pipeline Complete ===")

if __name__ == "__main__":
    main()