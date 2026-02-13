import html
import os
from uuid import uuid4
from typing import Any

import chromadb
import requests
from chromadb.utils import embedding_functions
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

DB_PATH = "./db"
COLLECTION_NAME = "deep_recall_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 5
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.2"))
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
SEARCH_POOL_SIZE = int(os.getenv("SEARCH_POOL_SIZE", "25"))

SEED_DOCUMENTS = [
    (
        "sample-1",
        "FastAPI is a modern, high-performance web framework for building APIs with Python 3.8+ based on standard Python type hints.",
        {"title": "FastAPI Overview"},
    ),
    (
        "sample-2",
        "ChromaDB is an open-source embedding database designed to store vectors and metadata for retrieval and semantic search use cases.",
        {"title": "ChromaDB Basics"},
    ),
    (
        "sample-3",
        "HTMX lets you access modern browser features directly from HTML attributes, enabling partial page updates without building a heavy SPA.",
        {"title": "HTMX Primer"},
    ),
    (
        "sample-4",
        "Sentence-Transformers provides state-of-the-art text embeddings for semantic similarity tasks and can run fully locally.",
        {"title": "Sentence-Transformers"},
    ),
    (
        "sample-5",
        "Ollama exposes a local API for running and serving large language models on your own machine for private inference workflows.",
        {"title": "Ollama API"},
    ),
]

app = FastAPI(title="Deep Recall")
templates = Jinja2Templates(directory="templates")

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)
chroma_client = chromadb.PersistentClient(path=DB_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_fn,
)


def seed_collection_if_empty() -> None:
    if collection.count() > 0:
        return
    ids = [doc[0] for doc in SEED_DOCUMENTS]
    documents = [build_searchable_document(doc[2].get("title", ""), doc[1]) for doc in SEED_DOCUMENTS]
    metadatas = [{**doc[2], "content": doc[1]} for doc in SEED_DOCUMENTS]
    collection.add(ids=ids, documents=documents, metadatas=metadatas)


@app.on_event("startup")
def startup() -> None:
    seed_collection_if_empty()
    migrate_existing_documents()


def build_searchable_document(title: str, content: str) -> str:
    safe_title = title.strip() or "Untitled"
    safe_content = content.strip()
    return f"Title: {safe_title}\n\nContent:\n{safe_content}"


def _extract_content_from_searchable(doc_text: str) -> str:
    marker = "\n\nContent:\n"
    if doc_text.startswith("Title:") and marker in doc_text:
        return doc_text.split(marker, 1)[1]
    return doc_text


def migrate_existing_documents() -> None:
    existing = collection.get(include=["documents", "metadatas"])
    ids = existing.get("ids", [])
    docs = existing.get("documents", [])
    metas = existing.get("metadatas", [])
    if not ids:
        return

    update_ids: list[str] = []
    update_docs: list[str] = []
    update_metas: list[dict[str, Any]] = []
    for idx, doc_id in enumerate(ids):
        raw_doc = docs[idx] if idx < len(docs) else ""
        metadata = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        content = metadata.get("content")
        if isinstance(content, str) and content.strip():
            continue

        recovered_content = _extract_content_from_searchable(raw_doc or "")
        title = str(metadata.get("title", doc_id))
        update_ids.append(doc_id)
        update_docs.append(build_searchable_document(title, recovered_content))
        update_metas.append({**metadata, "title": title, "content": recovered_content})

    if update_ids:
        collection.update(ids=update_ids, documents=update_docs, metadatas=update_metas)


def compute_keyword_boost(query: str, title: str, content: str) -> int:
    q = query.casefold().strip()
    if not q:
        return 0

    t = title.casefold()
    c = content.casefold()
    boost = 0
    if q in t:
        boost += 4
    if q in c:
        boost += 2
    for token in (tok for tok in q.split() if len(tok) > 1):
        if token in t:
            boost += 1
        if token in c:
            boost += 1
    return boost


def normalize_search_results(raw_results: dict[str, Any], query: str) -> list[dict[str, Any]]:
    ids = raw_results.get("ids", [[]])
    docs = raw_results.get("documents", [[]])
    dists = raw_results.get("distances", [[]])
    metas = raw_results.get("metadatas", [[]])

    out: list[dict[str, Any]] = []
    for idx, doc_id in enumerate(ids[0] if ids else []):
        distance = dists[0][idx] if dists and dists[0] else None
        if distance is not None and distance > MAX_DISTANCE:
            continue

        text = docs[0][idx] if docs and docs[0] else ""
        metadata = metas[0][idx] if metas and metas[0] else {}
        if not isinstance(metadata, dict):
            metadata = {}
        content = str(metadata.get("content") or _extract_content_from_searchable(text))
        title = str(metadata.get("title", doc_id))
        out.append(
            {
                "id": doc_id,
                "title": title,
                "text": content,
                "snippet": content[:300] + ("..." if len(content) > 300 else ""),
                "distance": distance,
                "keyword_boost": compute_keyword_boost(query, title, content),
            }
        )
    out.sort(
        key=lambda item: (
            -int(item.get("keyword_boost", 0)),
            float(item.get("distance") if item.get("distance") is not None else 999.0),
        )
    )
    for item in out:
        item.pop("keyword_boost", None)
    return out


def render_result_cards(request: Request, results: list[dict[str, Any]]) -> str:
    if not results:
        return """
<div class="rounded-xl border border-slate-200 bg-white p-5 text-slate-600">
  No relevant results found. Try a more specific query.
</div>
"""
    template = templates.env.get_template("components/result_card.html")
    return "\n".join(template.render(request=request, result=result) for result in results)


def get_document_text(doc_id: str) -> str | None:
    result = collection.get(ids=[doc_id], include=["documents", "metadatas"])
    ids = result.get("ids", [])
    docs = result.get("documents", [])
    if not ids or not docs:
        return None
    metadatas = result.get("metadatas", [])
    metadata = metadatas[0] if metadatas and isinstance(metadatas[0], dict) else {}
    content = metadata.get("content")
    if isinstance(content, str) and content.strip():
        return content
    return _extract_content_from_searchable(docs[0])


def summarize_with_ollama(text: str) -> str:
    prompt = (
        "Summarize this document in 4-6 concise bullet points.\n\n"
        f"Document:\n{text}"
    )
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=90)
    response.raise_for_status()
    data = response.json()
    summary = data.get("response", "").strip()
    if not summary:
        raise RuntimeError("Ollama returned an empty summary.")
    return summary


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/search", response_class=HTMLResponse)
def search(request: Request, q: str = "") -> HTMLResponse:
    query = q.strip()
    if not query:
        return HTMLResponse(
            """
<div class="rounded-xl border border-amber-200 bg-amber-50 p-5 text-amber-900">
  Enter a search query to find relevant notes.
</div>
"""
        )

    raw_results = collection.query(
        query_texts=[query],
        n_results=SEARCH_POOL_SIZE,
        include=["documents", "distances", "metadatas"],
    )
    results = normalize_search_results(raw_results, query)[:TOP_K]
    return HTMLResponse(render_result_cards(request, results))


@app.post("/summarize/{doc_id}", response_class=HTMLResponse)
def summarize(doc_id: str) -> HTMLResponse:
    document_text = get_document_text(doc_id)
    if not document_text:
        return HTMLResponse(
            "<div class='rounded-lg bg-rose-50 p-3 text-rose-800'>Document not found.</div>",
            status_code=404,
        )

    try:
        summary = summarize_with_ollama(document_text)
    except requests.RequestException:
        return HTMLResponse(
            "<div class='rounded-lg bg-rose-50 p-3 text-rose-800'>Could not reach Ollama on localhost:11434.</div>",
            status_code=503,
        )
    except Exception as exc:
        safe_msg = html.escape(str(exc))
        return HTMLResponse(
            f"<div class='rounded-lg bg-rose-50 p-3 text-rose-800'>Summary failed: {safe_msg}</div>",
            status_code=500,
        )

    safe_summary = html.escape(summary).replace("\n", "<br>")
    return HTMLResponse(
        f"<div class='rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-slate-800'>{safe_summary}</div>"
    )


@app.post("/add", response_class=HTMLResponse)
def add_document(title: str = Form(""), content: str = Form("")) -> HTMLResponse:
    doc_text = content.strip()
    doc_title = title.strip() or "Untitled Note"
    if not doc_text:
        return HTMLResponse(
            "<div class='rounded-lg bg-amber-50 p-3 text-amber-900'>Please provide content to store.</div>",
            status_code=400,
        )

    doc_id = f"user-{uuid4().hex}"
    searchable_document = build_searchable_document(doc_title, doc_text)
    collection.add(
        ids=[doc_id],
        documents=[searchable_document],
        metadatas=[{"title": doc_title, "content": doc_text}],
    )
    return HTMLResponse(
        "<div class='rounded-lg bg-emerald-50 p-3 text-emerald-900'>Saved. You can now search this note.</div>"
    )
