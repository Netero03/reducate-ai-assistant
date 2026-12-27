import pymupdf as fitz
import chromadb
from sentence_transformers import SentenceTransformer

PDF_PATH = "CS (AIDS).pdf"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aicte_aids"

def chunk_text(text, chunk_size=800, overlap=150):
    """Splits text into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if len(chunk) > 50:  
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def main():
    print(f"Loading PDF: {PDF_PATH}")
    doc = fitz.open(PDF_PATH)

    documents = []
    metadatas = []
    ids = []
    idx = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        for chunk in chunk_text(text):
            documents.append(chunk)
            metadatas.append({"page": page_num + 1})
            ids.append(f"chunk_{idx}")
            idx += 1

    print(f"Created {len(documents)} chunks from {len(doc)} pages.")

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(documents, show_progress_bar=True).tolist()

    print(f"Saving to ChromaDB at {CHROMA_PATH}...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Reset collection if re-running with a new chunk size
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=COLLECTION_NAME)

    # Add in batches to keep memory smooth
    batch_size = 200
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size],
        )

    print("Done! Database is ready.")

if __name__ == "__main__":
    main()