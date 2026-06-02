# Website RAG Chatbot

This project is a small Retrieval-Augmented Generation chatbot for website content. It scrapes pages from a seed URL, stores local text embeddings, retrieves relevant chunks for a user question, and sends the retrieved context to Groq for answer generation.

The current demo seed URL is:

```text
https://developers.openai.com/api/docs/guides/text
```

## Features

- Scrapes website pages from a configured seed URL.
- Respects `robots.txt` before fetching pages.
- Keeps crawling within the same root domain.
- Splits scraped page text into chunks.
- Stores local embeddings in `rag_store.json`.
- Retrieves relevant chunks using cosine similarity.
- Uses Groq for final chat response generation.
- Provides a FastAPI backend and Streamlit chat interface.

## Project Files

```text
api.py            FastAPI backend for scraping, retrieval, and chat
app.py            Streamlit UI for scraping and chatting
requirements.txt  Python dependencies
.env.example      Example environment variables
rag_store.json    Generated vector store after scraping
```

`.env` and `rag_store.json` are local-only files. `rag_store.json` is generated when you click **Scrape and Embed** and can become large, so it should not be committed.

## Setup

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The app also accepts `API_KEY`, but `GROQ_API_KEY` is clearer:

```env
API_KEY=your_groq_api_key_here
```

Optional model setting:

```env
GROQ_MODEL=llama-3.1-8b-instant
```

## Run The App

Start the FastAPI backend:

```powershell
uvicorn api:app --reload
```

The backend runs at:

```text
http://localhost:8000
```

Start the Streamlit UI in another terminal:

```powershell
streamlit run app.py
```

Streamlit usually opens at:

```text
http://localhost:8501
```

## When To Scrape

Scrape before asking questions.

In the Streamlit sidebar:

1. Confirm the seed URL.
2. Set **Max pages to scrape**.
3. Tick **Rebuild embeddings** if you changed the URL or page count.
4. Click **Scrape and Embed**.
5. Ask questions after indexing finishes.

The current page limit is 100. The app automatically rebuilds if the seed URL or max page count changes.

## How It Works

1. `/ingest` receives seed URLs and a page limit.
2. The scraper checks `robots.txt`.
3. HTML is downloaded and cleaned with BeautifulSoup.
4. Text is split into overlapping chunks.
5. `HashingVectorizer` creates local embeddings.
6. Chunks and embeddings are saved in `rag_store.json`.
7. `/chat` embeds the question and retrieves the closest chunks.
8. Retrieved context is sent to Groq.
9. The response and source URLs are returned to the UI.

## API Endpoints

Health check:

```http
GET /health
```

Store status:

```http
GET /status
```

Scrape and build embeddings:

```http
POST /ingest
```

Example body:

```json
{
  "urls": ["https://developers.openai.com/api/docs/guides/text"],
  "max_pages": 100,
  "force": true
}
```

Ask a question:

```http
POST /chat
```

Example body:

```json
{
  "question": "Summarize what this website says about text generation.",
  "top_k": 4
}
```

## Important Notes

- The chatbot only knows what was scraped into `rag_store.json`.
- If answers mention an old website, rebuild embeddings.
- If sources show an old URL, tick **Rebuild embeddings** and scrape again.
- `GET /chat` returns `405 Method Not Allowed` because chat only supports POST.
- `GET /favicon.ico` returning `404` is harmless.
- If Groq fails, check your API key, model name, quota, and internet connection.

## Troubleshooting

If the bot still uses old data:

```text
Tick Rebuild embeddings -> Scrape and Embed
```

If you changed `max_pages` but it still uses old data, restart FastAPI and scrape again.

If you see a dependency conflict with `protobuf`, this project no longer requires `fastembed`. Use:

```powershell
pip uninstall fastembed protobuf -y
pip install protobuf==3.20.2
pip install -r requirements.txt
```

If Streamlit cannot reach FastAPI, confirm the backend is running at:

```text
http://localhost:8000
```

## Suggested Questions

After scraping the OpenAI docs seed URL, try:

```text
Summarize what this page explains.
```

```text
What does the documentation say about text generation?
```

```text
What are the important concepts from the scraped docs?
```
