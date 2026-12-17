# YouTube Buddy

A RAG app for searching YouTube course lectures. It uses Qdrant, a cross-encoder reranker, and Groq to answer questions from the transcripts and link to the matching timestamp.

## Demo

https://github.com/user-attachments/assets/4582b6a0-4bd4-428e-91be-8129165dc576

## How it works

1. `chunks/chunking.py` splits 40 English lecture transcripts into 75-second chunks (with 15 seconds of overlap) and writes 1,085 chunks to `chunks/all_chunks.json`.
2. `qdrant/indexing.py` embeds each chunk with `all-MiniLM-L6-v2` (384 dimensions, cosine similarity) and stores the vectors in Qdrant under the `youtube_rag` collection.
3. `frontend/gui.py` embeds your question and pulls the top 20 matches from Qdrant, filtering by lecture number if you include one. It reranks those down to 5 with `cross-encoder/ms-marco-MiniLM-L6-v2`, then asks Groq (`openai/gpt-oss-120b`) for a short answer with citations.
4. Click any `[Source N]` button to jump the embedded YouTube player to that timestamp and read the transcript excerpt.

## Tech stack

- Python 3.13+ and `uv`
- Streamlit (`frontend/gui.py`)
- Qdrant (`qdrant-client`)
- `sentence-transformers` (`all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2`)
- Groq (`openai/gpt-oss-120b`)

## Project structure

```text
chunks/
  chunking.py           Splits raw transcripts into overlapping chunks
  all_chunks.json       1,085 indexed chunks across 40 lectures
embedding/
  embedding.py          Early in-memory NumPy search prototype
frontend/
  gui.py                Streamlit app
qdrant/
  indexing.py           Embeds and upserts chunks into Qdrant
  query.py              CLI prototype of the search pipeline
transcription/          Raw English lecture transcript JSON files
pyproject.toml          Project dependencies
```

## Getting started

### Prerequisites

- Python 3.13+
- `uv`
- A Groq API key
- Qdrant running locally on `http://localhost:6333`

### Setup

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the root folder with your Groq API key:

   ```env
   GROQ_API_KEY=your_groq_api_key
   ```

3. Start Qdrant locally. With Docker:

   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

4. Chunk and index the transcripts. Both scripts currently hardcode local Windows paths, so update those before running them:

   ```bash
   uv run python chunks/chunking.py
   uv run python qdrant/indexing.py
   ```

5. Run the Streamlit app (available at `http://localhost:8501`):

   ```bash
   uv run streamlit run frontend/gui.py
   ```

## Known limitations

- `all-MiniLM-L6-v2` cuts off inputs after 256 tokens, so the end of many 75-second chunks gets truncated during embedding.
- Both the embedding model and the cross-encoder are English-only, so Hinglish or non-English queries can return weaker matches.
- Lecture filtering only picks up the first lecture number in a question.
- `chunks/chunking.py` and `qdrant/indexing.py` have hardcoded local file paths.
