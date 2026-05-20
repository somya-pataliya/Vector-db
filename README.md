# VectorDB Python

A local vector database and RAG project built in Python.

It implements three search paths side by side:

- HNSW-style graph search
- KD-Tree search
- Brute Force search

It also connects to Ollama for real document embeddings and local answer generation.

## What This Project Does

| Feature | Description |
| --- | --- |
| 3 Search Algorithms | HNSW-style graph, KD-Tree, and Brute Force |
| 3 Distance Metrics | Cosine, Euclidean, and Manhattan |
| Demo Vectors | Built-in 16D sample vectors |
| Document Embeddings | Paste text and embed it with `nomic-embed-text` |
| RAG Pipeline | Retrieve document chunks and answer with `llama3.2` |
| REST API | Flask endpoints for search, insert, benchmark, documents, and RAG |

## How It Works

```text
Your text
  -> Ollama / nomic-embed-text
  -> VectorDB Python HNSW index
  -> Semantic search
  -> Ollama / llama3.2
  -> Answer
```

## Prerequisites

Install:

- Python 3.11+
- Git
- Ollama

Pull the Ollama models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

Check Ollama:

```powershell
ollama list
```

You should see:

```text
nomic-embed-text
llama3.2
```

## Setup

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run The Flask API

```powershell
.\.venv\Scripts\python.exe app.py
```

For a stable no-reloader server:

```powershell
.\.venv\Scripts\python.exe serve.py
```

Open:

```text
http://localhost:8080
```

## Run The Simple CLI RAG Demo

```powershell
.\.venv\Scripts\python.exe run_rag.py
```

## REST API

### Demo Vector Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/status` | Ollama and database status |
| GET | `/items` | List demo vectors |
| GET | `/stats` | Database statistics |
| GET | `/hnsw-info` | HNSW graph summary |
| GET | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search |
| POST | `/insert` | Insert a demo vector |
| DELETE | `/delete/<id>` | Delete a demo vector |
| GET | `/benchmark?v=f1,f2,...&k=5&metric=cosine` | Compare algorithms |

### Document And RAG Endpoints

| Method | Endpoint | Body | Description |
| --- | --- | --- | --- |
| POST | `/doc/insert` | `{"title":"...","text":"..."}` | Embed and store document chunks |
| GET | `/doc/list` | | List stored document chunks |
| DELETE | `/doc/delete/<id>` | | Delete a document chunk |
| POST | `/doc/search` | `{"question":"...","k":3}` | Retrieve relevant chunks |
| POST | `/doc/ask` | `{"question":"...","k":3}` | RAG answer from retrieved chunks |

## Example Requests

Search demo vectors:

```powershell
Invoke-RestMethod "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

Insert a document:

```powershell
Invoke-RestMethod "http://localhost:8080/doc/insert" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"title":"DP Notes","text":"Dynamic programming solves problems by reusing overlapping subproblems."}'
```

Ask a question:

```powershell
Invoke-RestMethod "http://localhost:8080/doc/ask" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"What is dynamic programming?","k":3}'
```

## Project Structure

```text
Vector db/
|-- app.py             # Flask API, vector DB, algorithms, Ollama RAG, web UI
|-- serve.py           # Stable Flask server runner
|-- run_rag.py         # Small CLI demo
|-- rag.py             # Simple RAG pipeline class
|-- vector_db.py       # Lightweight pure-Python vector search
|-- ollama_client.py   # Ollama HTTP helper
|-- requirements.txt   # Python dependencies
|-- smoke_test.py      # Local API smoke checks
`-- README.md
```

## Verify The Project

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

## Common Issues

| Problem | Fix |
| --- | --- |
| `Ollama unavailable` | Make sure Ollama is running in the system tray or run `ollama serve` |
| `ollama serve` says port already used | Ollama is already running, so skip that command |
| Flask import error | Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| Port 8080 already in use | Stop the other process or change `port=8080` in `app.py` |
| LLM answer is slow | This is normal on CPU. Try `ollama pull llama3.2:1b` and change the model name in `app.py` |

## Notes

This is a Python version of the educational VectorDB idea. It is designed for learning and local demos, not production storage.
