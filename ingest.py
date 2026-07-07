
"""
ingest.py
Reads a PDF, splits it into chunks, embeds each chunk,
and stores the embeddings in a local ChromaDB database.
"""
 
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
 
PDF_PATH = "notes.pdf"       # <-- change this if your PDF has a different name
CHUNK_SIZE = 500              # characters per chunk
CHUNK_OVERLAP = 50            # overlap between chunks so we don't cut sentences awkwardly
 
def load_pdf_text(path):
    reader = PdfReader(path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text
 
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
 
def main():
    print(f"Reading {PDF_PATH} ...")
    text = load_pdf_text(PDF_PATH)
    print(f"Extracted {len(text)} characters.")
 
    print("Splitting into chunks...")
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks.")
 
    print("Loading embedding model (this may take a moment the first time)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
 
    print("Creating embeddings for each chunk...")
    embeddings = embedder.encode(chunks).tolist()
 
    print("Storing in ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="pdf_chunks")
 
    # Clear old data if we're re-ingesting
    existing_ids = collection.get()["ids"]
    if existing_ids:
        collection.delete(ids=existing_ids)
 
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks
    )
 
    print(f"Done! Stored {len(chunks)} chunks in the database.")
    print("You can now run chat.py to ask questions about this PDF.")
 
if __name__ == "__main__":
    main()