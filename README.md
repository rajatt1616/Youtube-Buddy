

https://github.com/user-attachments/assets/4582b6a0-4bd4-428e-91be-8129165dc576

# YouTube Buddy

A RAG app for searching YouTube course lectures. It uses Qdrant, a cross-encoder reranker, and Groq to answer questions from transcripts with cited timestamps.

## Demo

[![YouTube Buddy demo](assets/demo.jpg)](assets/demo.mp4)

Click the preview above to open the 20-second demo (`assets/demo.mp4`).

## How it works

1. `chunks/chunking.py` splits 40 English lecture transcripts into 75-second chunks with a 15-second overlap and saves them to `chunks/all_chunks.json` (1,085 chunks).
2. `qdrant/indexing.py` embeds each chunk with `all-MiniLM-L6-v2` (384 dimensions, cosine similarity) and upserts the vectors into the `youtube_rag` collection in Qdrant.
3. `frontend/gui.py` embeds your question, retrieves the top 20 matches from Qdrant (filtering by lecture number when you mention one), reranks them to 5 with `cross-encoder/ms-marco-MiniLM-L6-v2`, and sends them to Groq (`openai/gpt-oss-120b`) for a short cited answer.
4. Clicking any `[Source N]` button opens the embedded YouTube player at that timestamp and shows the matching transcript excerpt.

## Tech stack

- Python 3.13+ and `uv`
- Streamlit (`frontend/gui.py`)
- Qdrant (`qdrant-client`)
- `sentence-transformers` (`all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L6-v2`)
- Groq (`openai/gpt-oss-120b`)

## Project structure

```text
assets/
  demo.jpg              Demo poster frame
  demo.mp4              20s showcase video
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

2. Create a `.env` file in the project root with your Groq key:

   ```env
   GROQ_API_KEY=your_groq_api_key
   ```

3. Start Qdrant locally (for example, with Docker):

   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

4. Generate chunks and index them into Qdrant (note: both scripts currently use hardcoded Windows paths that you will need to update for your machine):

   ```bash
   uv run python chunks/chunking.py
   uv run python qdrant/indexing.py
   ```

5. Start the Streamlit app (opens at `http://localhost:8501`):

   ```bash
   uv run streamlit run frontend/gui.py
   ```

## Known limitations

- `all-MiniLM-L6-v2` truncates inputs past 256 tokens, which cuts off the end of many 75-second chunks during embedding.
- Both the embedding model and the cross-encoder are English-only, so non-English or Hinglish queries may return weaker matches.
- Lecture filtering only reads the first lecture number mentioned in a question.
- `chunks/chunking.py` and `qdrant/indexing.py` contain hardcoded local file paths.
