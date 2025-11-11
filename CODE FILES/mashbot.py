"""
MashBot - RAG-based chatbot for Afrimash customer insights
"""
import os
import pandas as pd

# Optional imports for full RAG, only needed if using MashBot class.
try:
    import pickle
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    import torch
    from langchain.docstore.document import Document
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    FULL_RAG_AVAILABLE = True
except ImportError:
    FULL_RAG_AVAILABLE = False

class MashBot:
    def __init__(self, data_path, cache_dir="./mashbot_cache"):
        """
        Initialize MashBot with RAG capabilities
        
        Args:
            data_path: Path to the RAG master CSV file
            cache_dir: Directory to store FAISS index and embeddings
        """
        self.data_path = data_path
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        self.faiss_index_path = os.path.join(cache_dir, "faiss_index.index")
        self.chunked_docs_path = os.path.join(cache_dir, "chunked_docs.pkl")
        
        # Configuration
        self.embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.gen_model_id = "mistralai/Mistral-7B-Instruct-v0.2"
        self.chunk_size = 256
        self.chunk_overlap = 64
        self.k_retrieve = 4
        
        # Device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize models (lazy loading)
        self.embedder = None
        self.generator = None
        self.index = None
        self.chunked_docs = None
        
    def _load_embedder(self):
        """Load the embedding model"""
        if self.embedder is None:
            self.embedder = SentenceTransformer(self.embedding_model_name, device=self.device)
        return self.embedder
    
    def _load_generator(self):
        """Load the Mistral generation model"""
        if self.generator is None:
            tokenizer = AutoTokenizer.from_pretrained(self.gen_model_id)
            
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    self.gen_model_id,
                    load_in_4bit=True,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            except Exception as e:
                print(f"4-bit loading failed: {e}. Using fp16...")
                model = AutoModelForCausalLM.from_pretrained(
                    self.gen_model_id,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            
            self.generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        return self.generator
    
    def prepare_knowledge_base(self):
        """Prepare documents and create FAISS index"""
        # Check if index already exists
        if os.path.exists(self.faiss_index_path) and os.path.exists(self.chunked_docs_path):
            print("Loading existing FAISS index...")
            self.index = faiss.read_index(self.faiss_index_path)
            with open(self.chunked_docs_path, "rb") as f:
                self.chunked_docs = pickle.load(f)
            return
        
        print("Building knowledge base from scratch...")
        
        # Load CSV
        try:
            df = pd.read_csv(self.data_path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(self.data_path, encoding="latin1")
        
        # Detect Q&A columns
        q_col = [c for c in df.columns if c.lower().startswith("question")][0]
        a_col = [c for c in df.columns if c.lower().startswith("answer")][0]
        
        # Create documents
        docs = []
        for i, row in df.iterrows():
            q = str(row[q_col])
            a = str(row[a_col])
            text = f"Q: {q}\nA: {a}"
            docs.append(Document(page_content=text, metadata={"source": "rag_master", "index": int(i)}))
        
        # Chunk documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        
        chunked_docs = []
        for d in docs:
            chunks = text_splitter.split_text(d.page_content)
            for i, c in enumerate(chunks):
                chunked_docs.append(Document(page_content=c, metadata={**d.metadata, "chunk": i}))
        
        self.chunked_docs = chunked_docs
        
        # Save chunked docs
        with open(self.chunked_docs_path, "wb") as f:
            pickle.dump(chunked_docs, f)
        
        # Create embeddings
        embedder = self._load_embedder()
        emb_list = []
        batch_size = 64
        
        for i in range(0, len(chunked_docs), batch_size):
            batch_texts = [d.page_content for d in chunked_docs[i:i+batch_size]]
            emb = embedder.encode(batch_texts, convert_to_numpy=True)
            emb_list.append(emb)
        
        embeddings = np.vstack(emb_list)
        faiss.normalize_L2(embeddings)
        
        # Build FAISS index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        
        # Save index
        faiss.write_index(self.index, self.faiss_index_path)
        print("Knowledge base prepared and saved!")
    
    def embed_query(self, query: str):
        """Embed a query string"""
        embedder = self._load_embedder()
        qvec = embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(qvec)
        return qvec
    
    def retrieve(self, query: str, k=None):
        """Retrieve top-k relevant chunks"""
        if k is None:
            k = self.k_retrieve
        
        if self.index is None or self.chunked_docs is None:
            self.prepare_knowledge_base()
        
        qvec = self.embed_query(query)
        D, I = self.index.search(qvec, k)
        results = [self.chunked_docs[i].page_content for i in I[0] if i >= 0]
        return results
    
    def generate_answer(self, query: str, retrieved_chunks: list, max_new_tokens=256):
        """Generate answer using Mistral"""
        generator = self._load_generator()
        
        context = "\n\n---\n\n".join(retrieved_chunks)
        prompt = f"""You are MashBot, an AI assistant for Afrimash, providing insights based on company data.
Use ONLY the context below to answer. If you don't have enough data, say so clearly.

Context:
{context}

Question: {query}
Answer:"""
        
        out = generator(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )[0]["generated_text"]
        
        # Clean output
        if out.startswith(prompt):
            out = out[len(prompt):].strip()
        return out.strip()
    
    def answer_query(self, query: str, k=None):
        """Main method: retrieve and generate answer"""
        retrieved = self.retrieve(query, k=k)
        answer = self.generate_answer(query, retrieved)
        return answer


# Simplified version for CPU-only environments
class SimpleMashBot:
    """Lightweight version that uses simple keyword matching without heavy models"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.qa_pairs = self._load_qa_pairs()
    
    def _load_qa_pairs(self):
        """Load Q&A pairs from CSV"""
        try:
            df = pd.read_csv(self.data_path, encoding="utf-8")
        except:
            df = pd.read_csv(self.data_path, encoding="latin1")
        
        q_col = [c for c in df.columns if c.lower().startswith("question")][0]
        a_col = [c for c in df.columns if c.lower().startswith("answer")][0]
        
        qa_pairs = []
        for _, row in df.iterrows():
            qa_pairs.append({
                "question": str(row[q_col]).lower(),
                "answer": str(row[a_col])
            })
        return qa_pairs
    
    def answer_query(self, query: str):
        """Find most relevant answer using keyword matching"""
        query_lower = query.lower()
        
        # Find best matching Q&A pair
        best_match = None
        best_score = 0
        
        for qa in self.qa_pairs:
            # Simple keyword matching
            question_words = set(qa["question"].split())
            query_words = set(query_lower.split())
            overlap = len(question_words & query_words)
            
            if overlap > best_score:
                best_score = overlap
                best_match = qa
        
        if best_match and best_score > 0:
            return best_match["answer"]
        else:
            return "I don't have enough information to answer that question. Please try rephrasing or ask about customer segments, churn, revenue, or product performance."
