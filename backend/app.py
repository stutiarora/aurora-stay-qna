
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
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Request validation
# ---------------------------------------------------------

def parse_request():
    """
    Reads and validates the JSON body.

    Returns (data, None) when valid, or (None, error_response)
    with a 400 status when the body is missing, is not JSON,
    has no query, or has an invalid k.
    """

    data = request.get_json(silent=True)

    if not isinstance(data, dict) or not str(data.get("query", "")).strip():
        return None, (jsonify({"error": "Request body must be JSON with a non-empty 'query'."}), 400)

    k = data.get("k", 2)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
        return None, (jsonify({"error": "'k' must be an integer between 1 and 50."}), 400)

    return data, None


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    """

    # Get JSON data from request body
    data, error = parse_request()
    if error:
        return error

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)

    # Retrieve relevant chunks
    try:
        chunks = retrieve(
            query=query,
            k=k,
            vectorstore=vectorstore
        )
    except Exception as e:
        return jsonify({"error": f"Retrieval failed: {e}"}), 500

    # Return the retrieved chunks
    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-6-luna",
        "max_tokens": 512
    }

    Returns both the generated answer and the relevant
    chunks used to generate the answer.
    """

    # Get JSON data from request body
    data, error = parse_request()
    if error:
        return error

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-6-luna")
    max_tokens = data.get("max_tokens", 512)

    # Run the complete RAG pipeline
    try:
        answer, chunks = rag(
            query=query,
            k=k,
            model_name=model_name,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
    except Exception as e:
        return jsonify({"error": f"Answer generation failed: {e}"}), 500

    # Return answer, chunks, and parameters used
    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-6-luna",
        "max_tokens": 512
    }

    Returns only the generated answer.
    """

    # Get JSON data from request body
    data, error = parse_request()
    if error:
        return error

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-6-luna")
    max_tokens = data.get("max_tokens", 512)

    # Run the complete RAG pipeline
    try:
        generated_answer, _ = rag(
            query=query,
            k=k,
            model_name=model_name,
            max_tokens=max_tokens,
            vectorstore=vectorstore
        )
    except Exception as e:
        return jsonify({"error": f"Answer generation failed: {e}"}), 500

    # Return only the answer
    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(debug=True)
