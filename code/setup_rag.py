"""
Script to set up and test the RAG system.
Run this to verify that PDFs and datasets are being loaded correctly.
"""

import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(__file__))

from rag_system import RAGSystem
from mcphases_loader import McPhasesLoader


def main():
    """Set up and test RAG system."""
    print("=" * 60)
    print("RAG System Setup and Test")
    print("=" * 60)
    print()
    
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    data_path = Path(data_dir)
    
    print(f"Data directory: {data_path}")
    print()
    
    pdf_files = list(data_path.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files:
        print(f"  - {pdf.name}")
    print()
    
    mcphases_path = data_path / "mcphases"
    if mcphases_path.exists():
        print(f"mcPHASES dataset found at: {mcphases_path}")
        csv_files = list(mcphases_path.glob("*.csv"))
        print(f"  Found {len(csv_files)} CSV file(s)")
    else:
        print(f"mcPHASES dataset not found at: {mcphases_path}")
        print("  (This is optional - RAG will work with PDFs only)")
    print()
    
    print("Initializing RAG system...")
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("Warning: OPENAI_API_KEY not set.")
        print("RAG will use keyword-based retrieval (less accurate).")
        print("Set OPENAI_API_KEY for embedding-based semantic search.")
        print()
    
    try:
        rag = RAGSystem(data_dir=str(data_path), api_key=api_key)
        
        print(f"RAG system initialized successfully!")
        print(f"  Documents loaded: {len(rag.documents)}")
        print(f"  Embeddings available: {rag.use_embeddings}")
        print()
        
        print("Testing retrieval with sample queries...")
        test_queries = [
            "What are the effects of menstrual cycle on sleep?",
            "How does exercise affect menstrual symptoms?",
            "What is cycle syncing?",
        ]
        
        for query in test_queries:
            print(f"\nQuery: {query}")
            chunks = rag.retrieve(query, top_k=2)
            if chunks:
                print(f"  Retrieved {len(chunks)} relevant chunks:")
                for i, chunk in enumerate(chunks, 1):
                    print(f"    {i}. From {chunk.source} (chunk {chunk.chunk_id})")
                    print(f"       Preview: {chunk.text[:100]}...")
            else:
                print("  No relevant chunks found.")
        
        print()
        print("=" * 60)
        print("RAG System Setup Complete!")
        print("=" * 60)
        
        if mcphases_path.exists():
            print("\nLoading mcPHASES dataset...")
            rag.load_mcphases_dataset(str(mcphases_path))
            print(f"  Total documents after loading mcPHASES: {len(rag.documents)}")
        
        # load MENST dataset
        print("\nLoading MENST dataset from Hugging Face...")
        rag.load_menst_dataset()
        print(f"  Total documents after loading MENST: {len(rag.documents)}")
        
        # test retrieval with MENST-specific queries
        print("\nTesting retrieval with MENST-specific queries...")
        menst_queries = [
            "What should I do if I miss my period?",
            "Is it normal to have irregular periods?",
            "What are common menstrual symptoms?",
        ]
        
        for query in menst_queries:
            print(f"\nQuery: {query}")
            chunks = rag.retrieve(query, top_k=2)
            if chunks:
                print(f"  Retrieved {len(chunks)} relevant chunks:")
                for i, chunk in enumerate(chunks, 1):
                    source_type = chunk.metadata.get("type", "unknown")
                    print(f"    {i}. From {chunk.source} (type: {source_type})")
                    preview = chunk.text[:150].replace("\n", " ")
                    print(f"       Preview: {preview}...")
            else:
                print("  No relevant chunks found.")
        
    except Exception as e:
        print(f"Error initializing RAG system: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())


