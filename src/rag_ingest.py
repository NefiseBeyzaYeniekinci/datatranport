import os
import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
FAISS_DB_DIR = r"C:\temp\datatransport_db"

def create_documents():
    stops_file = os.path.join(DATA_DIR, "cleaned_transport_data.csv")
    routes_file = os.path.join(DATA_DIR, "cleaned_bus_routes.csv")
    
    docs = []
    
    if os.path.exists(routes_file):
        df_routes = pd.read_csv(routes_file, encoding="utf-8")
        for _, row in df_routes.iterrows():
            agency = str(row.get('agency', 'Gaziulaş')).replace('Å', 'ş').replace('Gaziulaş', 'Gaziulaş')
            r_name = str(row.get('route_name', '')).replace('Å', 'ş').replace('Â', ' ')
            r_code = str(row.get('route_code', ''))
            content = f"Hat Kodu: {r_code}, Hat Adı: {r_name}. İşletici: {agency}. "
            content += "Bu otobüs %100 alçak tabanlı ve engelli erişimine uygundur."
            docs.append(Document(page_content=content, metadata={"type": "route", "route_code": r_code}))
            
    if os.path.exists(stops_file):
        df_stops = pd.read_csv(stops_file, encoding="utf-8")
        for _, row in df_stops.iterrows():
            stop_id = str(row.get('stop_id', ''))
            stop_name = str(row.get('stop_name', ''))
            lat, lng = str(row.get('lat', '')), str(row.get('lng', ''))
            content = f"Durak ID: {stop_id}, Durak Adı: {stop_name}. Koordinatlar: {lat}, {lng}."
            docs.append(Document(page_content=content, metadata={"type": "stop"}))
            
    manual_info = [
        "M18 Hattı, Gaziantep Üniversitesinden geçer ve engelli erişimine uygundur.",
        "Otobüslerde dizel, elektrikli ve CNG (doğalgaz) motor tipleri bulunur.",
        "Gaziantep Gar'dan T1 ve T2 tramvay hatları ile GR01 Gaziray hattı geçer.",
        "Elektrikli otobüsler sıfır emisyona sahiptir, dizel otobüsler daha yüksek karbon emisyonu üretir.",
        "Sanko Park Engelli Hizmet Noktasında Akülü Sandalye Hızlı Şarj Ünitesi vardır.",
        "Gaziantep Üniversitesi durağından T1 ve T3 tramvay hatları geçmektedir.",
        "Gaziantep Gar istasyonundan Gar Kart İşlem Merkezi'ne ulaşabilirsiniz."
    ]
    for info in manual_info:
        docs.append(Document(page_content=info, metadata={"type": "manual_info"}))
        
    return docs

def build_vector_db():
    print("Vektör veritabanı oluşturuluyor (FAISS & Local HuggingFace embeddings)...")
    docs = create_documents()
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = FAISS.from_documents(docs, embeddings)
    os.makedirs(FAISS_DB_DIR, exist_ok=True)
    vectorstore.save_local(FAISS_DB_DIR)
    print(f"Toplam {len(docs)} belge FAISS formatında ({FAISS_DB_DIR}) kaydedildi.")

if __name__ == "__main__":
    build_vector_db()
