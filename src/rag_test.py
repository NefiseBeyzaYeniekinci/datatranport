import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import re
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.retrievers import BM25Retriever
from src.rag_ingest import create_documents
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
FAISS_DB_DIR = r"C:\temp\datatransport_db"

def main():
    print("Ollama modeli yükleniyor: qwen2.5:3b")
    llm = OllamaLLM(model="qwen2.5:3b", temperature=0.1)
    
    print("Vektör veritabanı yükleniyor...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(FAISS_DB_DIR, embeddings, allow_dangerous_deserialization=True)
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    
    print("BM25 (Kelime bazlı) indeks yükleniyor...")
    docs = create_documents()
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 10
    
    print("\n" + "="*50)
    print("DATransport RAG Asistanı (Ollama & FAISS)")
    print("Çıkmak için 'q', 'quit' veya 'exit' yazın.")
    print("="*50 + "\n")
    
    while True:
        try:
            query = input("Soru: ")
            if query.lower().strip() in ['q', 'quit', 'exit']:
                break
                
            print("\nYanıtlanıyor...\n")
            
            # Retrieve documents from both
            docs_bm25 = bm25_retriever.invoke(query)
            docs_faiss = faiss_retriever.invoke(query)
            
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
            
            # Construct Prompt manually
            prompt = f"""Sadece sana verilen aşağıdaki bağlama dayanarak soruyu yanıtla.
Eğer sorulan hat veya bilgi bağlamda yoksa "Bu hat hakkında veri bulunamadı" de.

Bağlam:
{context}

Soru: {query}
Cevap:
"""
            
            response = llm.invoke(prompt)
            
            print(f"Cevap: {response.strip()}\n")
            print("Kullanılan Kaynaklar:")
            for d in docs:
                print(f"- {d.page_content[:150]}... (Metada: {d.metadata})")
            print("-" * 50 + "\n")
        except KeyboardInterrupt:
            break
        except EOFError:
            break

if __name__ == "__main__":
    main()
