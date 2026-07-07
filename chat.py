"""
chat.py
Lets you ask questions about your PDF. It finds the most relevant
chunks from ChromaDB, then sends them + your question to llama3.2
(running locally via Ollama) to generate an answer.
"""

import chromadb
from sentence_transformers import SentenceTransformer
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
TOP_K = 3  # how many chunks to retrieve per question

def get_relevant_chunks(question, collection, embedder, top_k=TOP_K):
    question_embedding = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k
    )
    return results["documents"][0]  # list of chunk texts

def ask_ollama(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer:"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )
    response.raise_for_status()
    return response.json()["response"]

def main():
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Connecting to database...")
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="pdf_chunks")

    count = collection.count()
    if count == 0:
        print("No data found! Run ingest.py first to load your PDF.")
        return

    print(f"Ready! {count} chunks loaded from your PDF.")
    print("Ask me anything about the document. Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not question:
            continue

        chunks = get_relevant_chunks(question, collection, embedder)
        print("\nThinking...\n")
        answer = ask_ollama(question, chunks)
        print(f"Bot: {answer}\n")

if __name__ == "__main__":
    main()