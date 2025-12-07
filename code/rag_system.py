"""
Retrieval Augmented Generation (RAG) system for incorporating research papers
and dataset information into LLM responses.
"""

import os
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import numpy as np

PDF_LIB = None
try:
    import PyPDF2
    PDF_AVAILABLE = True
    PDF_LIB = 'PyPDF2'
except ImportError:
    try:
        import pdfplumber
        PDF_AVAILABLE = True
        PDF_LIB = 'pdfplumber'
    except ImportError:
        PDF_AVAILABLE = False
        PDF_LIB = None

# vector store and embeddings
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class DocumentChunk:
    """Represents a chunk of text from a document."""
    def __init__(self, text: str, source: str, chunk_id: int = 0, metadata: Dict = None):
        self.text = text
        self.source = source  # PDF filename or dataset name
        self.chunk_id = chunk_id
        self.metadata = metadata or {}
        self.embedding = None


class RAGSystem:
    """Retrieval Augmented Generation system for research papers and datasets."""
    
    def __init__(self, data_dir: str = "../data", api_key: Optional[str] = None):
        """
        Initialize RAG system.
        
        Args:
            data_dir: Directory containing PDFs and datasets
            api_key: OpenAI API key for embeddings (or set OPENAI_API_KEY)
        """
        self.data_dir = Path(data_dir)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if OPENAI_AVAILABLE and self.api_key:
            self.client = OpenAI(api_key=self.api_key)
            self.use_embeddings = True
        else:
            self.client = None
            self.use_embeddings = False
            print("Warning: OpenAI not available. Using keyword-based retrieval.")
        
        self.documents: List[DocumentChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.vector_index = None
        
        self._load_documents()
    
    def _load_pdf(self, pdf_path: Path) -> List[str]:
        """Extract text from a PDF file."""
        if not PDF_AVAILABLE:
            print(f"Warning: PDF parsing libraries not available. Install PyPDF2 or pdfplumber.")
            return []
        
        text_chunks = []
        
        try:
            if PDF_LIB == 'pdfplumber':
                import pdfplumber
                with pdfplumber.open(pdf_path) as pdf:
                    for page_num, page in enumerate(pdf.pages):
                        text = page.extract_text()
                        if text:
                            text_chunks.append(text)
            else:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page_num, page in enumerate(pdf_reader.pages):
                        text = page.extract_text()
                        if text:
                            text_chunks.append(text)
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
            return []
        
        return text_chunks
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        words = text.split()
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
            if i + chunk_size >= len(words):
                break
        
        return chunks
    
    def _load_documents(self):
        """Load all PDF documents from data directory."""
        if not self.data_dir.exists():
            print(f"Data directory {self.data_dir} does not exist.")
            return
        
        pdf_files = list(self.data_dir.glob("*.pdf"))
        
        for pdf_path in pdf_files:
            print(f"Loading PDF: {pdf_path.name}")
            text_chunks = self._load_pdf(pdf_path)
            
            for chunk_idx, chunk_text in enumerate(text_chunks):
                sub_chunks = self._chunk_text(chunk_text)
                
                for sub_idx, sub_chunk in enumerate(sub_chunks):
                    doc = DocumentChunk(
                        text=sub_chunk,
                        source=pdf_path.name,
                        chunk_id=len(self.documents),
                        metadata={
                            "type": "research_paper",
                            "page": chunk_idx,
                            "chunk": sub_idx
                        }
                    )
                    self.documents.append(doc)
        
        print(f"Loaded {len(self.documents)} document chunks from {len(pdf_files)} PDFs")
        
        if self.use_embeddings and self.documents:
            self._generate_embeddings()
        elif self.documents:
            self._build_keyword_index()
    
    def _generate_embeddings(self):
        """Generate embeddings for all documents using OpenAI."""
        if not self.client:
            return
        
        print("Generating embeddings...")
        embeddings_list = []
        
        for doc in self.documents:
            try:
                response = self.client.embeddings.create(
                    model="text-embedding-3-small", 
                    input=doc.text
                )
                embedding = response.data[0].embedding
                doc.embedding = embedding
                embeddings_list.append(embedding)
            except Exception as e:
                print(f"Error generating embedding: {e}")
                embeddings_list.append([0.0] * 1536) 
        
        if embeddings_list:
            self.embeddings = np.array(embeddings_list).astype('float32')
            
            if FAISS_AVAILABLE:
                dimension = self.embeddings.shape[1]
                self.vector_index = faiss.IndexFlatL2(dimension)
                self.vector_index.add(self.embeddings)
                print(f"Built FAISS index with {len(self.documents)} documents")
            else:
                print("FAISS not available. Using numpy-based similarity search.")
        
        print("Embeddings generated.")
    
    def _build_keyword_index(self):
        """Build a simple keyword-based index for fallback retrieval."""
        self.keyword_index = {}
        for doc in self.documents:
            words = doc.text.lower().split()
            for word in words:
                if len(word) > 3: 
                    if word not in self.keyword_index:
                        self.keyword_index[word] = []
                    self.keyword_index[word].append(doc.chunk_id)
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def _get_query_embedding(self, query: str) -> Optional[np.ndarray]:
        """Get embedding for a query."""
        if not self.client:
            return None
        
        try:
            response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=query
            )
            return np.array(response.data[0].embedding).astype('float32')
        except Exception as e:
            print(f"Error generating query embedding: {e}")
            return None
    
    def retrieve(self, query: str, top_k: int = 5) -> List[DocumentChunk]:
        """
        Retrieve most relevant document chunks for a query.
        
        Args:
            query: User query
            top_k: Number of chunks to retrieve
            
        Returns:
            List of relevant document chunks
        """
        if not self.documents:
            return []
        
        if self.use_embeddings and self.embeddings is not None:
            query_embedding = self._get_query_embedding(query)
            if query_embedding is not None:
                if self.vector_index is not None:
                    query_embedding = query_embedding.reshape(1, -1)
                    distances, indices = self.vector_index.search(query_embedding, top_k)
                    return [self.documents[idx] for idx in indices[0] if idx < len(self.documents)]
                else:
                    similarities = []
                    for i, doc_embedding in enumerate(self.embeddings):
                        sim = self._cosine_similarity(query_embedding, doc_embedding)
                        similarities.append((sim, i))
                    similarities.sort(reverse=True)
                    return [self.documents[idx] for _, idx in similarities[:top_k]]
        
        query_words = set(word.lower() for word in query.split() if len(word) > 3)
        doc_scores = {}
        
        for word in query_words:
            if word in self.keyword_index:
                for doc_id in self.keyword_index[word]:
                    doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1
        
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return [self.documents[doc_id] for doc_id, _ in sorted_docs[:top_k]]
    
    def format_context(self, chunks: List[DocumentChunk]) -> str:
        """Format retrieved chunks as context for LLM."""
        if not chunks:
            return ""
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            if chunk.metadata.get("type") == "qa_pair" and chunk.metadata.get("dataset") == "MENST":
                source_info = f"[Source: {chunk.source}"
                if chunk.metadata.get("topic"):
                    source_info += f" - Topic: {chunk.metadata['topic']}"
                source_info += "]"
                context_parts.append(f"{source_info}\n{chunk.text}\n")
            else:
                context_parts.append(f"[Source: {chunk.source}]\n{chunk.text}\n")
        
        return "\n---\n".join(context_parts)
    
    def load_mcphases_dataset(self, dataset_path: Optional[str] = None):
        """
        Load mcPHASES dataset when available.
        
        Args:
            dataset_path: Path to mcPHASES dataset directory
        """
        try:
            from mcphases_loader import McPhasesLoader
        except ImportError:
            print("Warning: mcphases_loader not available. Install required dependencies.")
            return
        
        if dataset_path is None:
            dataset_path = self.data_dir / "mcphases" / "1.0.0"
            if not dataset_path.exists():
                dataset_path = self.data_dir / "mcphases"
        
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            print(f"mcPHASES dataset not found at {dataset_path}")
            print("Please download and extract the dataset to this location.")
            print("Dataset available at: https://www.physionet.org/content/mcphases/1.0.0/")
            return
        
        print(f"Loading mcPHASES dataset from {dataset_path}")
        
        loader = McPhasesLoader(str(dataset_path))
        
        if not loader.load_dataset():
            print("Failed to load mcPHASES dataset.")
            return
        
        insights = loader.extract_insights_for_rag()
        
        for idx, insight in enumerate(insights):
            insight_text = ' '.join(insight.split())
            if len(insight_text) > 50: 
                doc = DocumentChunk(
                    text=insight_text,
                    source="mcPHASES_dataset",
                    chunk_id=len(self.documents),
                    metadata={
                        "type": "dataset_insight",
                        "insight_index": idx,
                        "dataset": "mcPHASES"
                    }
                )
                self.documents.append(doc)
        
        stats = loader.get_statistics()
        stats_text = f"""mcPHASES Dataset Statistics:
        - Tables loaded: {stats['tables_loaded']}
        - Total data rows: {stats['total_rows']:,}
        - Available tables: {', '.join(stats['table_names'][:15])}
        - Dataset contains comprehensive physiological, hormonal, and self-reported data
        - Data collected from 42 participants over two 3-month periods
        - Enables analysis of cycle-related patterns in multiple physiological signals"""
        
        doc = DocumentChunk(
            text=stats_text,
            source="mcPHASES_dataset",
            chunk_id=len(self.documents),
            metadata={"type": "dataset_statistics", "dataset": "mcPHASES"}
        )
        self.documents.append(doc)
        
        self._add_mcphases_pattern_chunks(loader)
        
        print(f"mcPHASES dataset loaded: {len(insights)} insights + pattern chunks added to RAG system")
        print(f"Total document chunks: {len(self.documents)}")
        
        if self.use_embeddings and self.documents:
            print("Regenerating embeddings with mcPHASES data...")
            self._generate_embeddings()
    
    def _add_mcphases_pattern_chunks(self, loader):
        """Add specific pattern-based chunks from mcPHASES data for better retrieval."""
        data_tables = loader.data_tables
        
        hr = data_tables.get('heart_rate')
        if hr is not None:
            hr_col = None
            for col in hr.columns:
                if 'bpm' in col.lower() or 'heart' in col.lower():
                    hr_col = col
                    break
            if hr_col is None:
                numeric_cols = hr.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    hr_col = numeric_cols[0]
            
            if hr_col:
                hr_mean = hr[hr_col].mean()
                hr_std = hr[hr_col].std()
                chunk_text = f"""Heart Rate Patterns in mcPHASES Dataset:
                Average heart rate: {hr_mean:.1f} BPM (SD: {hr_std:.1f})
                Heart rate shows daily circadian patterns and may vary by cycle phase.
                Monitoring heart rate trends can help identify cycle phase transitions.
                Resting heart rate typically increases during luteal phase."""
                doc = DocumentChunk(
                    text=chunk_text,
                    source="mcPHASES_dataset",
                    chunk_id=len(self.documents),
                    metadata={"type": "pattern_insight", "signal": "heart_rate", "dataset": "mcPHASES"}
                )
                self.documents.append(doc)
        
        temp = data_tables.get('computed_temperature')
        if temp is not None and 'nightly_temperature' in temp.columns:
            temp_mean = temp['nightly_temperature'].mean()
            chunk_text = f"""Temperature Patterns in mcPHASES Dataset:
                Average nightly skin temperature: {temp_mean:.2f}°C
                Temperature shows baseline variations that correlate with cycle phases.
                Temperature typically rises 0.3-0.5°C after ovulation (luteal phase).
                Monitoring temperature can help predict cycle phase transitions."""
            doc = DocumentChunk(
                text=chunk_text,
                source="mcPHASES_dataset",
                chunk_id=len(self.documents),
                metadata={"type": "pattern_insight", "signal": "temperature", "dataset": "mcPHASES"}
            )
            self.documents.append(doc)
        
        active = data_tables.get('active_minutes')
        if active is not None:
            if 'moderately' in active.columns and 'very' in active.columns:
                mod_avg = active['moderately'].mean()
                very_avg = active['very'].mean()
                chunk_text = f"""Activity Patterns in mcPHASES Dataset:
                Average moderate activity: {mod_avg:.1f} minutes/day
                Average vigorous activity: {very_avg:.1f} minutes/day
                Activity levels may naturally align with cycle phases.
                Follicular and ovulatory phases often show higher activity capacity.
                Luteal phase may benefit from moderate, restorative activities."""
                doc = DocumentChunk(
                    text=chunk_text,
                    source="mcPHASES_dataset",
                    chunk_id=len(self.documents),
                    metadata={"type": "pattern_insight", "signal": "activity", "dataset": "mcPHASES"}
                )
                self.documents.append(doc)
        
        glucose = loader.get_glucose_data()
        if glucose is not None and 'glucose_value' in glucose.columns:
            glucose_mean = glucose['glucose_value'].mean()
            normal_pct = (glucose['glucose_value'].between(3.9, 5.5).sum() / len(glucose) * 100)
            chunk_text = f"""Glucose Patterns in mcPHASES Dataset:
                Average glucose: {glucose_mean:.2f} mmol/L
                {normal_pct:.1f}% of readings in normal range (3.9-5.5 mmol/L)
                Glucose levels show daily patterns and may vary by cycle phase.
                Luteal phase may show increased insulin resistance.
                Timing meals with cycle phase can optimize glucose management."""
            doc = DocumentChunk(
                text=chunk_text,
                source="mcPHASES_dataset",
                chunk_id=len(self.documents),
                metadata={"type": "pattern_insight", "signal": "glucose", "dataset": "mcPHASES"}
            )
            self.documents.append(doc)
    
    def load_menst_dataset(self, use_cache: bool = True):
        """
        Load MENST (Menstrual Education kNowledge for Support and Training) dataset from Hugging Face.
        
        The MENST dataset contains curated Q&A pairs about menstrual health with metadata including
        age groups, regions, topics, and keywords. This enhances RAG responses with structured
        educational content.
        
        Args:
            use_cache: Whether to use cached dataset if available
        """
        try:
            from datasets import load_dataset
        except ImportError:
            print("Warning: datasets library not available. Install with: pip install datasets")
            return
        
        print("Loading MENST dataset from Hugging Face...")
        
        try:
            dataset = load_dataset("proadhikary/MENST", cache_dir=None if not use_cache else ".cache")
            
            train_data = dataset.get("train", None)
            if train_data is None:
                train_data = dataset.get(list(dataset.keys())[0], None)
            
            if train_data is None:
                print("Warning: Could not find data split in MENST dataset")
                return
            
            print(f"Found {len(train_data)} Q&A pairs in MENST dataset")
            
            chunks_added = 0
            for idx, item in enumerate(train_data):
                question = item.get("Question", "")
                answer = item.get("Answer", "")
                topic = item.get("Topic", "")
                age_group = item.get("Age Group", "")
                region = item.get("Region", "")
                keywords = item.get("Keywords", "")
                doc_id = item.get("Document Id", "")
                
                if not question or not answer:
                    continue
                
                chunk_text = f"""Question: {question}

Answer: {answer}"""
                
                metadata_parts = []
                if topic:
                    metadata_parts.append(f"Topic: {topic}")
                if age_group:
                    metadata_parts.append(f"Age Group: {age_group}")
                if region:
                    metadata_parts.append(f"Region: {region}")
                if keywords:
                    metadata_parts.append(f"Keywords: {keywords}")
                
                if metadata_parts:
                    chunk_text += f"\n\nContext: {'; '.join(metadata_parts)}"
                
                doc = DocumentChunk(
                    text=chunk_text,
                    source="MENST_dataset",
                    chunk_id=len(self.documents),
                    metadata={
                        "type": "qa_pair",
                        "dataset": "MENST",
                        "topic": topic,
                        "age_group": age_group,
                        "region": region,
                        "keywords": keywords,
                        "document_id": doc_id,
                        "qa_index": idx
                    }
                )
                self.documents.append(doc)
                chunks_added += 1
            
            print(f"MENST dataset loaded: {chunks_added} Q&A pairs added to RAG system")
            print(f"Total document chunks: {len(self.documents)}")
            
            if self.use_embeddings and self.documents:
                print("Regenerating embeddings with MENST data...")
                self._generate_embeddings()
            elif self.documents:
                self._build_keyword_index()
            
        except Exception as e:
            print(f"Warning: Could not load MENST dataset: {e}")
            print("The RAG system will continue with existing documents.")
            import traceback
            traceback.print_exc()
    
    def get_relevant_context(self, query: str, max_chunks: int = 5) -> str:
        """
        Get formatted context for a query.
        
        Args:
            query: User query
            max_chunks: Maximum number of chunks to include
            
        Returns:
            Formatted context string
        """
        chunks = self.retrieve(query, top_k=max_chunks)
        return self.format_context(chunks)

