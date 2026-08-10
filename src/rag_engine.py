import os
import sys

# Ensure src module is visible
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.retrievers import BM25Retriever
from src.rag_ingest import create_documents

FAISS_DB_DIR = r"C:\temp\datatransport_db"

class RAGEngine:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(RAGEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
        
    def __init__(self):
        if self._initialized:
            return
            
        print("[RAG Engine] Initializing models (This may take a few seconds...)")
        
        # Load LLM
        print("[RAG Engine] Loading LLM: qwen2.5:3b")
        self.llm = OllamaLLM(model="qwen2.5:3b", temperature=0.1)
        
        # Load Vector Store & FAISS Retriever
        print("[RAG Engine] Loading Vector Store...")
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.load_local(FAISS_DB_DIR, self.embeddings, allow_dangerous_deserialization=True)
        self.faiss_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 10})
        
        # Load BM25 Index
        print("[RAG Engine] Loading BM25 Index...")
        docs = create_documents()
        self.bm25_retriever = BM25Retriever.from_documents(docs)
        self.bm25_retriever.k = 10
        
        self._initialized = True
        print("[RAG Engine] Initialization Complete!")
        
    def ask(self, query: str, history: list = None) -> str:
        """
        Executes hybrid search (FAISS + BM25) and passes the context to the LLM.
        """
        if history is None:
            history = []
            
        # Retrieve documents from both
        docs_bm25 = self.bm25_retriever.invoke(query)
        docs_faiss = self.faiss_retriever.invoke(query)
        
        # Reciprocal Rank Fusion (RRF)
        doc_scores = {}
        content_to_doc = {}
        
        for rank, doc in enumerate(docs_bm25):
            doc_scores[doc.page_content] = doc_scores.get(doc.page_content, 0) + 1 / (60 + rank)
            content_to_doc[doc.page_content] = doc
            
        for rank, doc in enumerate(docs_faiss):
            doc_scores[doc.page_content] = doc_scores.get(doc.page_content, 0) + 1 / (60 + rank)
            content_to_doc[doc.page_content] = doc
            
        # Sort by score and take top 15
        sorted_contents = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)
        docs = [content_to_doc[content] for content in sorted_contents][:15]
            
        context = "\n".join([f"- {d.page_content}" for d in docs])
        
        # Construct Prompt
        # Optionally incorporate history if provided
        history_context = ""
        if history and len(history) > 0:
            history_context = "Önceki Sohbet Geçmişi:\n"
            for msg in history[-3:]: # Take last 3 messages
                role = "Kullanıcı" if msg.get("role") == "user" else "Asistan"
                history_context += f"{role}: {msg.get('content')}\n"
            history_context += "\n"
            
        prompt = f"""Sadece sana verilen aşağıdaki bağlama dayanarak soruyu yanıtla.
Eğer sorulan hat veya bilgi bağlamda yoksa "Bu hat hakkında veri bulunamadı" de.

Bağlam:
{context}

{history_context}
Soru: {query}
Cevap:
"""
        
        response = self.llm.invoke(prompt)
        return response.strip()

# Global accessor to get the singleton instance
_rag_engine_instance = None

def get_rag_engine():
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = RAGEngine()
    return _rag_engine_instance
