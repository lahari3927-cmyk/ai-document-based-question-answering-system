# AI Document Based Question Answering System

Prathyusha Engineering College, CSE (AI & ML) major project
Team: C Lahari (11142301AM06008), G. Haritha Reddy (11142301AM06016)

**Approach:** RAG + Hybrid Search + Multilingual & Voice Support

## Proposed-system features and where they are implemented

| Existing system | Proposed feature | Implementation |
|---|---|---|
| Keyword-only search | Hybrid search: keyword + meaning-based | `qa_engine.py` – BM25 keyword score + Gemini embedding cosine score, fused with weight `HYBRID_ALPHA` |
| User must think of questions | Auto question suggestions after upload | `Engine._suggest()` – Gemini writes 5 questions; offline rule-based fallback |
| Guesses when unsure | "Not in Document" reply when match score is low | `Engine.ask()` – score below `MATCH_THRESHOLD` → Not in Document; the LLM is also told to reply NOT_IN_DOCUMENT instead of guessing |
| English-only answers | Ask in Tamil / Telugu / Hindi, answer in same language | `detect_language()` (Unicode script detection) + translated query for search + answer generated in the same language |
| Typing only | Voice questions using speech-to-text | `static/app.js` – browser Web Speech API (en-IN, ta-IN, te-IN, hi-IN) + "Read aloud" |
| Long, complex answers | Simple / Detailed answer mode toggle | Toggle in UI → different prompt (and different extractive length offline) |
| Answer without proof | Shows exact source paragraph and page | Every passage stores page + paragraph number; the UI shows it with matched words highlighted |

## Architecture

```
Upload (PDF/DOCX/TXT) → text extraction per page (pypdf / python-docx)
  → paragraph chunking (page no. + paragraph no. kept)
  → index: BM25 keyword index + Gemini embeddings
Question (typed or voice, any of 4 languages)
  → language detection → English translation for search
  → hybrid retrieval (top 4 passages) → match-score check
  → Gemini answers ONLY from the passages (simple/detailed, same language)
  → answer + source page & paragraph
```

## Run locally (Windows / macOS / Linux)

Needs Python 3.10 or newer.

```bash
cd doc-qa-system
python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env      # Mac/Linux: cp .env.example .env
```

Open `.env` and paste your free Gemini key after `GEMINI_API_KEY=` (get it at https://aistudio.google.com/apikey). Then:

```bash
python app.py
```

Open http://127.0.0.1:5000 in **Chrome or Edge** (voice input needs one of these). Try `sample_docs/machine_learning_notes.pdf`.

Without a key the app still runs in offline mode (keyword + character-similarity search, answers taken directly from the document, English only), so the demo never breaks if the internet or the key fails.

Quick self-test (no key needed): `python -m tests.test_engine`

## Deploy on Render (free)

1. Push this folder to a GitHub repository (`.env` is ignored, so your key is not uploaded).
2. On https://render.com choose **New → Blueprint**, select the repository. `render.yaml` sets everything up.
3. When asked, enter `GEMINI_API_KEY`. Deploy, then open the `https://…onrender.com` link.

Manual setup instead of Blueprint: New → Web Service, build command `pip install -r requirements.txt`, start command `gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT`, add `GEMINI_API_KEY` under Environment.

Other hosts: `Procfile` works on Railway/Heroku-style hosts, and a `Dockerfile` is included.

Notes: the free Render plan sleeps after inactivity, so the first request can take ~1 minute. Uploaded documents are kept in memory, so re-upload after a restart. Voice input needs HTTPS (Render provides it) or localhost.

## Settings (.env)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Enables AI answers, embeddings, translation, suggestions |
| `GEMINI_MODEL` | gemini-2.5-flash | Chat model (if unavailable, a working Flash model is picked automatically) |
| `GEMINI_EMBED_MODEL` | gemini-embedding-001 | Embedding model (auto-picked if unavailable) |
| `MATCH_THRESHOLD` | 0.45 | Minimum meaning-match score before answering |
| `HYBRID_ALPHA` | 0.6 | Weight of meaning-based score vs keyword score |
| `MAX_UPLOAD_MB` | 25 | Upload size limit |

## Project structure

```
app.py              Flask routes (/api/upload, /api/ask, /api/health)
qa_engine.py        Parsing, chunking, BM25, hybrid search, answering
llm.py              Gemini REST client with retries and model auto-discovery
templates/index.html, static/style.css, static/app.js   Web interface
tests/test_engine.py   Offline tests
sample_docs/        Demo PDF
render.yaml, Procfile, Dockerfile   Deployment
```

## Troubleshooting

- **"No readable text found"**: the PDF is scanned images. Use a text-based PDF.
- **Mic button greyed out**: use Chrome or Edge; allow microphone access.
- **Tamil/Telugu/Hindi voice**: choose the language in the dropdown before tapping the mic.
- **Status says Offline mode**: the key is missing or wrong in `.env` / Render environment.
- **Good questions get "Not in Document"**: lower `MATCH_THRESHOLD` (e.g. 0.40).
