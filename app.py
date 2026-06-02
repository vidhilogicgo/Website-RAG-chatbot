import requests
import streamlit as st


def error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text
    return body.get("detail", str(body))


st.set_page_config(page_title="Website RAG Chatbot", layout="wide")

DEFAULT_URLS = [
    "https://developers.openai.com/api/docs/guides/text",
]

st.title("Website RAG Chatbot")
st.caption("Demo source: OpenAI API docs. Rebuild embeddings after changing seed URLs.")

with st.sidebar:
    API_URL = st.text_input("FastAPI URL", value="http://localhost:8000")
    st.subheader("Website Content")
    urls_text = st.text_area("Seed URLs", value="\n".join(DEFAULT_URLS), height=150)
    max_pages = st.slider("Max pages to scrape", min_value=1, max_value=100, value=100)
    force = st.checkbox("Rebuild embeddings", value=False)

    if st.button("Scrape and Embed", type="primary"):
        urls = [line.strip() for line in urls_text.splitlines() if line.strip()]
        with st.spinner("Scraping pages and building embeddings..."):
            try:
                response = requests.post(
                    f"{API_URL}/ingest",
                    json={"urls": urls, "max_pages": max_pages, "force": force},
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()
                st.success(f"Indexed {result['chunks']} chunks from {len(result['pages'])} pages.")
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

    try:
        status = requests.get(f"{API_URL}/status", timeout=5).json()
        if status.get("ready"):
            st.info(f"Ready: {status['chunks']} chunks indexed.")
            with st.expander("Indexed pages"):
                for page in status["pages"]:
                    st.write(page)
        else:
            st.warning("No embeddings yet. Run Scrape and Embed first.")
    except requests.RequestException:
        st.warning("FastAPI backend is not reachable.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(f"{source['source']}  |  score: {source['score']}")

question = st.chat_input("Ask a question about the indexed website")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant chunks and asking Groq..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat",
                    json={"question": question, "top_k": 4},
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                st.markdown(result["answer"])
                with st.expander("Sources"):
                    for source in result["sources"]:
                        st.write(f"{source['source']}  |  score: {source['score']}")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
            except requests.HTTPError as exc:
                detail = error_detail(exc.response) if exc.response is not None else str(exc)
                st.error(f"Chat failed: {detail}")
            except requests.RequestException as exc:
                st.error(f"Chat failed: {exc}")
