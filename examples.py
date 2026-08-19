"""
Example usage of multimodal RAG
"""

import os
from multimodal_rag import (
    extract_pdf,
    ask_hybrid_rag,
    ask_full_multimodal_rag,
    get_llm
)


def example_hybrid_rag():
    """Example: Hybrid RAG (text search + multimodal generation)"""
    print("=== HYBRID RAG ===\n")
    
    pdf_path = "your_document.pdf"  # Replace with your PDF
    
    answer = ask_hybrid_rag(
        pdf_path,
        "Which month had the highest revenue?"
    )
    
    print("Answer:", answer)
    print("\n")


def example_full_multimodal():
    """Example: Full multimodal RAG (CLIP embeddings)"""
    print("=== FULL MULTIMODAL RAG ===\n")
    
    pdf_path = "your_document.pdf"  # Replace with your PDF
    
    answer = ask_full_multimodal_rag(
        pdf_path,
        "What are the main risk factors?"
    )
    
    print("Answer:", answer)
    print("\n")


def example_batch_queries():
    """Example: Multiple queries on the same PDF"""
    print("=== BATCH QUERIES ===\n")
    
    pdf_path = "your_document.pdf"  # Replace with your PDF
    llm = get_llm()
    
    # Extract once
    chunks = extract_pdf(pdf_path)
    
    queries = [
        "Where is the company headquartered?",
        "Which month had the highest revenue?",
        "What are the main risk factors?",
    ]
    
    for query in queries:
        answer = ask_hybrid_rag(
            pdf_path,
            query,
            llm=llm
        )
        print(f"Q: {query}")
        print(f"A: {answer}\n")


if __name__ == "__main__":
    # Set your API key before running:
    # export GOOGLE_API_KEY="your-key-here"
    
    example_hybrid_rag()
    example_full_multimodal()
