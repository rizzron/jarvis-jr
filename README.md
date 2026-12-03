# Jarvis Jr.

A personal AI assistant for your portfolio. Visitors such as recruiters and HR teams ask questions about you, and Jarvis Jr. answers using **only a PDF you write about yourself**, so it does not make things up.

**Stack:** FastAPI · Groq (LLM) · Qdrant (vector database) · sentence-transformers (embeddings) · Streamlit (chat interface)

---

## Features

- Answers come only from your own PDF (Retrieval-Augmented Generation)
- Streaming answers, word by word, through Server-Sent Events
- Handles follow-up questions ("tell me more about that project")
- Refuses private, improper and off-topic questions politely
- Prompt-injection safeguards
- A ready-made Streamlit chat page, plus an HTTP API you can call from your own site

## How it works

```
 INGESTION (run once, and again whenever the PDF changes)
 data/about_me.pdf -> split into sections -> split long sections -> embed -> Qdrant

 CHAT (every question)
 question + recent history -> search Qdrant -> build prompt -> Groq streams the answer
```

Ingestion and chat are separate. The chat endpoint never reads the PDF; it only searches Qdrant.

### Behavior rules

| Question type | Jarvis Jr. replies |
|---|---|
| About you, answer is in the PDF | Answers briefly, using only the PDF |
| Private info (phone, address, family, salary) | Says it is private and cannot be shared |
| Vulgar, flirty or love-life questions | Politely says it is not an appropriate question |
| Unrelated to you (general knowledge, coding help) | Says it can't help with that |
| About you, but not in the PDF | Says it doesn't have that information |
| Greetings and thanks | A short friendly reply |

---

## Setup checklist

1. [Install](#1-install)
2. [Get your keys and fill `.env`](#2-get-your-keys-and-fill-env)
3. [Write your PDF](#3-write-your-pdf)
4. [Set up your sections](#4-set-up-your-sections-appchunkerpy)
5. [Change the owner name](#5-change-the-owner-name-two-places)
6. [Load the PDF into Qdrant](#6-load-the-pdf-into-qdrant)
7. [Run the backend and the frontend](#7-run-it)

---

## 1. Install

You need **Python 3.10 or newer** (developed on 3.13).

```bash
git clone https://github.com/rizzron/jarvis-jr.git
cd jarvis-jr
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r frontend/requirements.txt
```

The first install is large because `sentence-transformers` brings PyTorch with it.

## 2. Get your keys and fill `.env`

```bash
cp .env.example .env
```

Open `.env` and fill it in. Write each value on its own line, with no spaces around `=` and no quotes.

| Variable | What to put there |
|---|---|
| `GROQ_API_KEY` | Create a key at [console.groq.com](https://console.groq.com) under API Keys |
| `GROQ_MODEL` | A model ID copied from Groq's models page |
| `QDRANT_URL` | **Your Qdrant cluster URL.** See below |
| `QDRANT_API_KEY` | **Your Qdrant database API key.** See below |
| `QDRANT_COLLECTION` | Any name. Default: `jarvis_jr` |
| `EMBEDDING_MODEL` | Default: `BAAI/bge-small-en-v1.5`. Any 384-dimension model works, for example `all-MiniLM-L6-v2`. See [Changing the embedding model](#changing-the-embedding-model) |
| `TOP_K` | How many chunks to send to the model. Default: 5 (4 also works well) |
| `SCORE_THRESHOLD` | Minimum match score. Default: 0.2. See [Tuning](#tuning) |
| `MAX_MESSAGE_CHARS` | Longest question accepted. Default: 500 |
| `MAX_HISTORY_MESSAGES` | How many earlier messages are used. Default: 6 |

### Where the Qdrant link and key go

1. Create a free cluster at [cloud.qdrant.io](https://cloud.qdrant.io).
2. Open your cluster and copy its **URL** into `QDRANT_URL`. It starts with `https://` and ends with `:6333`, for example `https://xxxxxxxx-xxxx.us-west-1-0.aws.cloud.qdrant.io:6333`. Nothing else should be on that line.
3. In the cluster's **API Keys** section, create a **database API key** and copy it into `QDRANT_API_KEY`. It is shown only once, so create a new one if you lose it. Do not use a Cloud *management* key.

Free Qdrant clusters can be suspended after a period of inactivity. If you come back after a long break and the connection fails, reactivate the cluster from the Qdrant dashboard.

`.env` is listed in `.gitignore`. **Never commit it.**

## 3. Write your PDF

Save your knowledge base as **`data/about_me.pdf`**. The repository does not include one. If you want a different file name, change `PDF_PATH` in `app/config.py`.

Guidelines:

- Use a real text PDF (exported from Word, Google Docs and so on), not a scan or a photo.
- Start every section with a heading on its own line, written like `## Skills`.
- The headings must match the list in `app/chunker.py` (see the next section).
- Make each paragraph **stand on its own**: use your full name and the project name, not "he" or "it". Search finds one chunk at a time, so a chunk must make sense without the rest.
- Keep it plain: one column, no tables, images, headers, footers or page numbers.
- **Only include what you are happy to make public.** The "private" rule is an instruction to the model, not a lock. Leave your phone number, address and family details out entirely.

Example:

```
## About
Jane Doe is a backend developer who builds APIs and AI tools.

## Skills
Jane Doe works with Python, FastAPI and PostgreSQL.

## Chatbot Project
Jane Doe built HelpBot, a support chatbot for an online shop. It uses FastAPI and
answers customer questions from the shop's FAQ. Jane Doe designed the API and the database.
```

If your PDF contains personal details and you do not want it on GitHub, uncomment the `data/*.pdf` line in `.gitignore`.

## 4. Set up your sections (`app/chunker.py`)

Open **`app/chunker.py`** and find `SECTION_HEADINGS` near the top:

```python
SECTION_HEADINGS = {
    "about": ["About", "About Me"],
    "education": ["Education", "Educational Background"],
    "skills": ["Skills"],
    "interests": ["Interests"],
    "hobbies": ["Hobbies"],
    "ecommerce_project": ["E-commerce Project", "Ecommerce Project"],
    "streaming_video_project": ["Streaming Video Project"],
}
```

- The **left side** is an internal name (lowercase, with underscores).
- The **right side** lists the heading spellings you may use in the PDF.
- Matching ignores capital letters, `#` marks, colons and hyphens, so `## E-commerce Project`, `E-commerce Project:` and `ecommerce project` all match. The whole line must match.

**To add a section** (for example, certifications):

1. Add a line to `SECTION_HEADINGS`: `"certifications": ["Certifications", "Certificates"],`
2. Write `## Certifications` followed by its text in your PDF.
3. Run the ingestion again (step 6).

**To remove a section:** delete its line, or just leave it. Unused entries do no harm.

> **Important:** if your PDF contains a heading that is *not* in `SECTION_HEADINGS`, nothing warns you. Its text is merged into the section above it, so a project could be answered under the wrong section. After ingestion, check that the section counts it prints match your headings. Text before the first heading goes into a `general` section.

Other settings in the same file:

- `SECTION_TAGS`: optional keywords stored with each chunk. They do not change search results.
- `PRIVATE_SECTIONS`: section names listed here are stored as private and are never used to answer visitors. Example: `PRIVATE_SECTIONS = {"contact"}`.
- `CHUNK_SIZE` and `CHUNK_OVERLAP`: long sections are split into pieces of about 1200 characters, and each piece starts with its section heading.

## 5. Change the owner name (two places)

The default name is "Rizvy". Change it in both files:

| File | What to change |
|---|---|
| `app/prompts.py` | `OWNER_NAME`, the name the assistant uses in every answer |
| `frontend/streamlit_app.py` | `OWNER_NAME`, used in the page header and greeting. Also edit `GREETING` and `SUGGESTIONS` there, which use "his" and may need other pronouns |

### Optional: few-shot examples

`app/prompts.py` has five lists (`FEWSHOT_ANSWERS`, `FEWSHOT_PRIVATE`, `FEWSHOT_IMPROPER`, `FEWSHOT_IRRELEVANT`, `FEWSHOT_NOT_FOUND`) where you can add example questions with the exact reply style you want. Commented examples show the format. One or two per list is enough, because examples are sent with every question.

## 6. Load the PDF into Qdrant

From the project root, with the virtual environment active:

```bash
python -m scripts.ingest
```

It prints how many chunks each section produced. Run it again whenever you change the PDF: unchanged chunks are updated in place, new ones are added, and chunks you removed are deleted.

Delete the collection in the Qdrant dashboard before re-running ingestion if you **rename the PDF** or switch to an embedding model with a **different vector size**. If you switch to another model of the same size, just [re-run ingestion](#changing-the-embedding-model).

## 7. Run it

Open two terminals. In each, go to the project root and activate the virtual environment first.

**Terminal 1: backend** (http://localhost:8000, interactive docs at `/docs`)

```bash
python -m uvicorn app.main:app --reload
```

**Terminal 2: frontend** (opens http://localhost:8501)

```bash
python -m streamlit run frontend/streamlit_app.py
```

Run the frontend from the project root so it picks up the theme in `.streamlit/config.toml`. If your backend is not at `http://localhost:8000`, set the `JARVIS_API_URL` environment variable.

The backend reloads when you save a `.py` file. **After changing `.env`, restart it.**

Try the API without the frontend:

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What are your skills?"}'
```

---

## API

**`GET /health`** returns `{"status": "ok"}`.

**`POST /chat`** streams the answer as Server-Sent Events.

Request:

```json
{
  "message": "Which database does it use?",
  "history": [
    { "role": "user", "content": "What is the e-commerce project?" },
    { "role": "assistant", "content": "It is an online shop called ShopNest." }
  ]
}
```

- `message` is required and limited to `MAX_MESSAGE_CHARS`.
- `history` is optional (up to 20 messages, 3000 characters each). The client keeps the conversation and sends it back, so the server stores nothing and visitors never share context.

Events in the response:

| Event | Data | Meaning |
|---|---|---|
| `token` | `{"text": "..."}` | A piece of the answer |
| `done` | `{}` | The answer is finished |
| `error` | `{"message": "..."}` | Something failed (the HTTP status cannot change once streaming starts) |

From a browser, read the stream with `fetch` and a stream reader. `EventSource` only supports GET.

## Changing the embedding model

1. Set `EMBEDDING_MODEL` in `.env`.
2. **Re-run `python -m scripts.ingest`.** This is the step people forget. Vectors from the old model would otherwise be compared with questions embedded by the new one. With two 384-dimension models nothing fails, but the matches become meaningless.
3. Models with **384 dimensions** (`BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`) need no code changes. For another size, such as 768, change `VECTOR_SIZE` in `app/config.py`, delete the Qdrant collection, and ingest again.
4. **Match the chunk size to the model.** `all-MiniLM-L6-v2` truncates anything beyond about 256 word pieces, so set `CHUNK_SIZE = 800` and `CHUNK_OVERLAP = 100` in `app/chunker.py`, then ingest again. The default of 1200 characters is meant for the default BGE-small model. `all-MiniLM-L6-v2` is also English-only.
5. **Re-tune `SCORE_THRESHOLD`.** Score scales differ between models (see below). The special question prefix that BGE models like is added automatically, and only for BGE models.

## Tuning

If good questions get "I don't have that information", the score threshold is probably too high. Small embedding models give lower scores than you might expect. With the default BGE-small model, correct matches scored as low as about 0.25. Run:

```bash
python -m app.vector_store "your question here"
```

It lists the closest chunks with their scores and marks each one as kept or dropped. Set `SCORE_THRESHOLD` just below the lowest score of a good match, and above the scores of unrelated chunks. Restart the backend after changing it.

## Project structure

```
jarvis-jr/
├── app/
│   ├── config.py         # loads .env and holds settings
│   ├── pdf_loader.py     # reads the PDF
│   ├── chunker.py        # sections and chunking (edit SECTION_HEADINGS here)
│   ├── embedder.py       # text -> vectors
│   ├── vector_store.py   # all Qdrant calls
│   ├── prompts.py        # system prompt, few-shot examples, owner name
│   ├── llm.py            # Groq streaming
│   ├── rag.py            # search -> prompt -> answer
│   ├── schemas.py        # request validation
│   └── main.py           # FastAPI app (/chat, /health)
├── scripts/
│   └── ingest.py         # loads the PDF into Qdrant
├── frontend/
│   ├── streamlit_app.py  # chat interface
│   └── requirements.txt  # frontend packages
├── data/
│   └── about_me.pdf      # your knowledge base (you add it)
├── .streamlit/config.toml  # frontend theme
├── .env                  # your secrets (you create it, never commit it)
├── .env.example
├── .gitignore
└── requirements.txt      # backend packages
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'app'` | Run commands from the project root, using `python -m ...` as shown |
| `ModuleNotFoundError` for a package | The virtual environment is not active, or your editor uses another interpreter. Activate it and run `python -m pip install -r requirements.txt` |
| `Missing required environment variable` | A value in `.env` is empty. Fill it in |
| Qdrant error mentioning a "label too long" hostname | `QDRANT_URL` has extra text in it. It should contain only the cluster URL |
| Qdrant connection error or timeout | The free cluster may be suspended. Reactivate it in the Qdrant dashboard |
| Answers are always "I don't have that information" | Lower `SCORE_THRESHOLD`, check that ingestion printed your sections, and restart the backend |
| A new section is answered under another section | Its heading is not in `SECTION_HEADINGS` in `app/chunker.py` |
| The frontend says it can't reach the assistant | The backend is not running, or `JARVIS_API_URL` is wrong |

## Not included yet

- CORS settings (needed before a website on another domain can call the API from the browser)
- Rate limiting and authentication. **Anyone who finds your API URL can use up your Groq quota**, so add rate limiting before making it public
- Deployment configuration
