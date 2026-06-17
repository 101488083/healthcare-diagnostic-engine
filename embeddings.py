"""
Stage 2 - Embedding pipeline + local vector store
==================================================
Turns each past ticket into a numeric "embedding" (a vector that captures its
meaning), stores those vectors in a local ChromaDB database, and exposes a
search function that, given a new ticket's text, returns the most semantically
similar past tickets.

Why this matters (plain-language version for a demo):
    Two tickets can describe the *same* underlying problem with completely
    different words ("logged out randomly" vs "session keeps expiring"). Keyword
    search misses that. Embeddings place tickets that *mean* similar things close
    together in space, so we can retrieve genuinely relevant past cases even when
    the wording differs.

Embedding model:
    Uses sentence-transformers 'all-MiniLM-L6-v2'. This runs locally and is free
    - no API key needed for this step. The model (~80MB) downloads automatically
    the first time you run this, then is cached.

Run directly to (re)build the store and run sample queries:
    python embeddings.py
"""

import json
import os
from functools import lru_cache

import chromadb
# NOTE: sentence_transformers (and its heavy torch dependency) is imported
# lazily inside get_model() so this module can be imported quickly and so the
# vector-store logic can be exercised/tested without loading the model.

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "tickets.json")
CHROMA_DIR = os.path.join("data", "chroma")        # vector store persisted here
COLLECTION_NAME = "tickets"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Lazy singletons (load the model / DB once, reuse everywhere)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_model():
    """Load the embedding model once and cache it."""
    from sentence_transformers import SentenceTransformer  # lazy import
    return SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def get_client():
    """A persistent ChromaDB client stored on disk under data/chroma."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


def _ticket_to_text(ticket):
    """
    Combine the fields that describe the *symptom* into one text blob.
    We embed description + log + category (NOT the root cause / resolution),
    because at query time we only have the symptom, so we want to match on
    symptoms, then look up the resolutions of the matches.
    """
    return (
        f"Category: {ticket['category']}\n"
        f"Problem: {ticket['problem_description']}\n"
        f"Logs: {ticket['log_snippet']}"
    )


def embed_texts(texts):
    """Return a list of embedding vectors for a list of strings."""
    model = get_model()
    # convert_to_numpy then tolist so Chroma gets plain Python lists
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False).tolist()


# ---------------------------------------------------------------------------
# Build / rebuild the vector store
# ---------------------------------------------------------------------------
def build_vector_store(rebuild=True):
    """
    Load tickets.json, embed every ticket, and store the vectors in ChromaDB.
    If rebuild=True, any existing collection is deleted first (clean rebuild).
    Returns the number of tickets indexed.
    """
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        tickets = json.load(f)

    client = get_client()

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass  # collection didn't exist yet - fine

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for text embeddings
    )

    ids = [t["ticket_id"] for t in tickets]
    documents = [_ticket_to_text(t) for t in tickets]
    embeddings = embed_texts(documents)
    # Store the full ticket as metadata so search can return everything we need.
    # Chroma metadata values must be scalars/strings, so resolution_steps is
    # serialized to a JSON string and parsed back on the way out.
    metadatas = []
    for t in tickets:
        metadatas.append({
            "ticket_id": t["ticket_id"],
            "problem_description": t["problem_description"],
            "log_snippet": t["log_snippet"],
            "root_cause": t["root_cause"],
            "resolution_steps": json.dumps(t["resolution_steps"]),
            "category": t["category"],
            "resolved_date": t["resolved_date"],
        })

    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    return collection.count()


def add_ticket_to_store(ticket):
    """
    Embed a single ticket and add it to the existing collection (used by the
    Stage 5 feedback loop when a diagnosis is confirmed/corrected).
    """
    client = get_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    text = _ticket_to_text(ticket)
    embedding = embed_texts([text])[0]
    collection.add(
        ids=[ticket["ticket_id"]],
        documents=[text],
        embeddings=[embedding],
        metadatas=[{
            "ticket_id": ticket["ticket_id"],
            "problem_description": ticket["problem_description"],
            "log_snippet": ticket["log_snippet"],
            "root_cause": ticket["root_cause"],
            "resolution_steps": json.dumps(ticket["resolution_steps"]),
            "category": ticket["category"],
            "resolved_date": ticket["resolved_date"],
        }],
    )


# ---------------------------------------------------------------------------
# The core retrieval function used by the rest of the system
# ---------------------------------------------------------------------------
def search_similar_tickets(query_text, top_k=5):
    """
    Given free text (a new ticket's description and/or logs), return the top_k
    most semantically similar past tickets.

    Returns a list of dicts, each containing the original ticket fields plus a
    'similarity' score in [0, 1] (1 = identical meaning). Sorted most-similar
    first.
    """
    client = get_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    query_embedding = embed_texts([query_text])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["metadatas", "distances"],
    )

    out = []
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    for meta, dist in zip(metadatas, distances):
        out.append({
            "ticket_id": meta["ticket_id"],
            "problem_description": meta["problem_description"],
            "log_snippet": meta["log_snippet"],
            "root_cause": meta["root_cause"],
            "resolution_steps": json.loads(meta["resolution_steps"]),
            "category": meta["category"],
            "resolved_date": meta["resolved_date"],
            # cosine distance -> similarity. distance 0 == identical -> sim 1.
            "similarity": round(1.0 - dist, 4),
        })
    return out


# ---------------------------------------------------------------------------
# Manual test harness
# ---------------------------------------------------------------------------
def _print_results(query, results):
    print(f"\nQUERY: {query}")
    print("-" * 80)
    for r in results:
        print(f"  [{r['similarity']:.3f}] {r['ticket_id']} ({r['category']})")
        print(f"      {r['problem_description'][:110]}...")
    print()


if __name__ == "__main__":
    print("Building vector store from", DATA_PATH, "...")
    n = build_vector_store(rebuild=True)
    print(f"Indexed {n} tickets into ChromaDB at {CHROMA_DIR}\n")

    # A few sample queries that SHOULD match specific synthetic clusters.
    samples = [
        "Staff keep getting kicked out of the app and asked to log in again every half hour, says token expired",
        "HL7 messages from the lab are landing in the error queue, parse error on the first segment",
        "App is timing out connecting to the database during the busy morning period",
        "Calls to our pharmacy partner keep coming back as too many requests and the sync is incomplete",
        "Connection to a partner broke with a certificate has expired error",
    ]
    for q in samples:
        _print_results(q, search_similar_tickets(q, top_k=3))
