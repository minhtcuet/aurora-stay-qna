
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"

# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")

# ---------------------------------------------------------
# Load the embedding model and the saved FAISS index (once, at start-up)
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True   # the index was created by this project, so the pickle is trusted
)

print(f"Vectors stored: {vectorstore.index.ntotal}")

# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """Health check for the root URL."""
    return "Welcome to the Aurora Stay RAG API!"

# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    POST /v1/relevant_chunks
    Body: {"query": "What is the cancellation policy?", "k": 6}
    Returns the chunks the pipeline would pass to the generator.
    """
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 6)

    chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    return jsonify({"query": query, "k": k, "relevant_chunks": chunks})

# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    POST /v1/answer_with_relevant_chunks
    Body: {"query": "...", "k": 6, "model_name": "gpt-4o-mini",
           "temperature": 0.0, "top_p": 1.0, "max_tokens": 512}
    Returns the generated answer and the chunks it was generated from.
    """
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 6)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    answer, chunks = rag(query=query, k=k, model_name=model_name, temperature=temperature,
                         top_p=top_p, max_tokens=max_tokens, vectorstore=vectorstore)

    return jsonify({"query": query, "k": k, "model_name": model_name, "temperature": temperature,
                    "top_p": top_p, "max_tokens": max_tokens, "relevant_chunks": chunks, "answer": answer})

# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    POST /v1/answer
    Same body as /v1/answer_with_relevant_chunks; returns only the generated answer.
    """
    data = request.get_json()
    query = data["query"]
    k = data.get("k", 6)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    generated_answer, _ = rag(query=query, k=k, model_name=model_name, temperature=temperature,
                              top_p=top_p, max_tokens=max_tokens, vectorstore=vectorstore)

    return jsonify({"answer": generated_answer})

# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(debug=True)
