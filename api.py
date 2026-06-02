import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import numpy as np
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq, GroqError
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import HashingVectorizer


load_dotenv()

STORE_PATH = Path("rag_store.json")
DEFAULT_URLS = [
    "https://developers.openai.com/api/docs/guides/text",
]
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
USER_AGENT = os.getenv(
    "USER_AGENT",
    "WebsiteRAGDemo/1.0 (+https://example.local; educational demo)",
)

app = FastAPI(title="Website RAG Chatbot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

robots_cache: dict[str, RobotFileParser | None] = {}
vectorizer = HashingVectorizer(
    alternate_sign=False,
    norm="l2",
    n_features=4096,
    stop_words="english",
)


class IngestRequest(BaseModel):
    urls: list[str] = Field(default_factory=lambda: DEFAULT_URLS)
    max_pages: int = Field(default=100, ge=1, le=100)
    force: bool = False


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=8)


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def root_domain(netloc: str) -> str:
    host = netloc.split(":")[0].lower()
    parts = host.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else host


def is_same_site(url: str, seed_domains: set[str]) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and root_domain(parsed.netloc) in seed_domains


def can_fetch(url: str) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

    if robots_url not in robots_cache:
        parser = RobotFileParser()
        parser.set_url(robots_url)
        try:
            response = requests.get(robots_url, headers={"User-Agent": USER_AGENT}, timeout=10)
            if response.status_code >= 400:
                robots_cache[robots_url] = None
            else:
                parser.parse(response.text.splitlines())
                robots_cache[robots_url] = parser
        except requests.RequestException:
            robots_cache[robots_url] = None

    parser = robots_cache[robots_url]
    return True if parser is None else parser.can_fetch(USER_AGENT, url)


def extract_page(url: str) -> tuple[str, list[str]]:
    if not can_fetch(url):
        raise HTTPException(
            status_code=403,
            detail=f"robots.txt does not allow scraping this URL with the configured user agent: {url}",
        )

    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else url
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = clean_text(f"{title}\n{main.get_text(' ', strip=True)}")

    links = []
    for anchor in soup.find_all("a", href=True):
        absolute = urldefrag(urljoin(url, anchor["href"]))[0]
        links.append(absolute)

    return text, links


def chunk_text(text: str, source: str, chunk_size: int = 900, overlap: int = 150) -> list[dict[str, str]]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk) > 120:
            chunks.append({"source": source, "text": chunk})
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def build_store(urls: list[str], max_pages: int) -> dict[str, Any]:
    seed_urls = list(dict.fromkeys(urls))
    seed_domains = {root_domain(urlparse(url).netloc) for url in urls}
    queue = seed_urls.copy()
    visited: set[str] = set()
    chunks: list[dict[str, str]] = []

    while queue and len(visited) < max_pages:
        url = queue.pop(0)
        if url in visited or not is_same_site(url, seed_domains):
            continue

        visited.add(url)
        try:
            text, links = extract_page(url)
        except HTTPException:
            raise
        except requests.RequestException:
            continue

        chunks.extend(chunk_text(text, url))
        for link in links:
            if link not in visited and is_same_site(link, seed_domains) and len(queue) < max_pages * 4:
                queue.append(link)

    if not chunks:
        raise HTTPException(status_code=400, detail="No content could be scraped from the provided URLs.")

    matrix = vectorizer.transform([c["text"] for c in chunks]).astype(np.float32)
    store = {
        "embedding_model": "hashing-vectorizer-local",
        "seed_urls": seed_urls,
        "max_pages": max_pages,
        "pages": sorted(visited),
        "chunks": [
            {"source": chunk["source"], "text": chunk["text"], "embedding": matrix[index].toarray()[0].tolist()}
            for index, chunk in enumerate(chunks)
        ],
    }
    STORE_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return store


def load_store() -> dict[str, Any]:
    if not STORE_PATH.exists():
        raise HTTPException(status_code=404, detail="No RAG store found. Run /ingest first.")
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def retrieve(question: str, top_k: int) -> list[dict[str, Any]]:
    store = load_store()
    query_embedding = vectorizer.transform([question]).astype(np.float32).toarray()[0]
    chunk_embeddings = np.array([chunk["embedding"] for chunk in store["chunks"]], dtype=np.float32)

    query_norm = np.linalg.norm(query_embedding)
    chunk_norms = np.linalg.norm(chunk_embeddings, axis=1)
    scores = chunk_embeddings @ query_embedding / (chunk_norms * query_norm + 1e-10)
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "score": float(scores[index]),
            "source": store["chunks"][index]["source"],
            "text": store["chunks"][index]["text"],
        }
        for index in top_indices
    ]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/status")
def status() -> dict[str, Any]:
    if not STORE_PATH.exists():
        return {"ready": False, "pages": [], "chunks": 0}
    store = load_store()
    return {"ready": True, "pages": store["pages"], "chunks": len(store["chunks"])}


@app.post("/ingest")
def ingest(payload: IngestRequest) -> dict[str, Any]:
    requested_urls = list(dict.fromkeys(payload.urls))
    if STORE_PATH.exists() and not payload.force:
        store = load_store()
        existing_urls = store.get("seed_urls", store.get("pages", []))
        existing_max_pages = store.get("max_pages", len(store.get("pages", [])))
        if existing_urls != requested_urls or existing_max_pages != payload.max_pages:
            store = build_store(requested_urls, payload.max_pages)
    else:
        store = build_store(requested_urls, payload.max_pages)
    return {"pages": store["pages"], "chunks": len(store["chunks"])}


@app.post("/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Set GROQ_API_KEY or API_KEY in .env before chatting.")

    matches = retrieve(payload.question, payload.top_k)
    context = "\n\n".join(
        f"Source: {match['source']}\nContent: {match['text']}" for match in matches
    )
    prompt = (
        "Answer using only the website context below. "
        "If the context does not contain the answer, say you do not know.\n\n"
        f"Context:\n{context}\n\nQuestion: {payload.question}"
    )

    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You are a concise educational website assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
    except GroqError as exc:
        raise HTTPException(status_code=502, detail=f"Groq request failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {exc}") from exc

    return {
        "answer": completion.choices[0].message.content,
        "sources": [{"source": m["source"], "score": round(m["score"], 4)} for m in matches],
    }
