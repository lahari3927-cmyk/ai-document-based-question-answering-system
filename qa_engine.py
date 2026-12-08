"""Core RAG engine: document parsing, chunking, hybrid search, answering."""
import io
import json
import math
import os
import re
import threading
import uuid
from collections import Counter, OrderedDict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import llm

LANGUAGES = {"en": "English", "ta": "Tamil", "te": "Telugu", "hi": "Hindi"}
NOT_FOUND = {
    "en": "Not in Document: this document does not contain the answer to your question.",
    "ta": "ஆவணத்தில் இல்லை: உங்கள் கேள்விக்கான பதில் இந்த ஆவணத்தில் இல்லை.",
    "te": "డాక్యుమెంట్‌లో లేదు: మీ ప్రశ్నకు సమాధానం ఈ డాక్యుమెంట్‌లో లేదు.",
    "hi": "दस्तावेज़ में नहीं है: आपके प्रश्न का उत्तर इस दस्तावेज़ में नहीं है।",
}
STOPWORDS = set("""a an the is are was were be been being of to in on at by for with from and or not
what which who whom whose when where why how does do did can could should would will shall may might
this that these those it its as about into than then there their they them i me my you your we our
he she his her tell explain describe give list please""".split())

ALPHA = float(os.getenv("HYBRID_ALPHA", "0.6"))            # weight of meaning-based score
EMBED_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.45"))  # used with Gemini embeddings
TFIDF_THRESHOLD = float(os.getenv("OFFLINE_MATCH_THRESHOLD", "0.2"))
TOP_K = 4
MAX_DOCS = 20


# ---------------------------------------------------------------- language
def detect_language(text):
    counts = {"ta": 0, "te": 0, "hi": 0}
    for ch in text:
        o = ord(ch)
        if 0x0B80 <= o <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0C00 <= o <= 0x0C7F:
            counts["te"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["hi"] += 1
    best = max(counts, key=counts.get)
    return best if counts[best] else "en"


# ---------------------------------------------------------------- parsing
def _pseudo_pages(text, size=3000):
    """DOCX/TXT have no real pages; group text into ~3000-character pages."""
    pages, buf, n = [], "", 1
    for para in re.split(r"\n\s*\n", text):
        if len(buf) + len(para) > size and buf:
            pages.append((n, buf))
            n, buf = n + 1, ""
        buf += para + "\n\n"
    if buf.strip():
        pages.append((n, buf))
    return pages


def extract_pages(filename, data):
    """Return (list of (page_no, text), pages_are_exact)."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise ValueError("This PDF is password-protected. Remove the password and upload again.")
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                pages.append((i + 1, page.extract_text() or ""))
            except Exception:
                pages.append((i + 1, ""))
        return pages, True
    if ext == "docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        text = "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
        for table in d.tables:
            for row in table.rows:
                text += "\n\n" + " | ".join(c.text.strip() for c in row.cells)
        return _pseudo_pages(text), False
    if ext in ("txt", "md"):
        return _pseudo_pages(data.decode("utf-8", errors="ignore")), False
    raise ValueError("Unsupported file type. Upload a PDF, DOCX or TXT file.")


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", text) if s.strip()]


def split_paragraphs(text):
    text = text.replace("\r", "")
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        # PDF text often has no blank lines: rebuild paragraphs from lines.
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        lengths = sorted(len(l) for l in lines) or [0]
        full = lengths[int(len(lengths) * 0.9)] if len(lengths) > 1 else lengths[0]
        parts, buf = [], ""
        for line in lines:
            buf = f"{buf} {line}".strip()
            # a noticeably short line ends a paragraph (or is a heading)
            if len(line) < 0.75 * full or len(buf) >= 900:
                parts.append(buf)
                buf = ""
        if buf:
            parts.append(buf)
    # merge short pieces (headings) into the next paragraph
    merged, carry = [], ""
    for p in parts:
        p = f"{carry}\n{p}" if carry else p
        if len(p) < 80:
            carry = p
        else:
            merged.append(p)
            carry = ""
    if carry:
        if merged:
            merged[-1] += "\n" + carry
        else:
            merged.append(carry)
    # split very long paragraphs at sentence boundaries
    final = []
    for p in merged:
        if len(p) <= 1200:
            final.append(p)
            continue
        buf = ""
        for s in split_sentences(p):
            if len(buf) + len(s) > 1000 and buf:
                final.append(buf.strip())
                buf = ""
            buf += s + " "
        if buf.strip():
            final.append(buf.strip())
    return final


def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        for i, para in enumerate(split_paragraphs(text), start=1):
            chunks.append({"id": len(chunks), "page": page_no, "para": i, "text": para})
    return chunks


# ---------------------------------------------------------------- keyword search (BM25)
def tokenize(text, drop_stop=False):
    toks = re.findall(r"\w+", text.lower())
    return [t for t in toks if t not in STOPWORDS] if drop_stop else toks


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = (sum(self.len) / len(self.len)) if self.len else 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query):
        q = tokenize(query, drop_stop=True) or tokenize(query)
        out = np.zeros(len(self.tf), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avgdl or 1))
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out


# ---------------------------------------------------------------- helpers
def _json_from_text(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    return json.loads(m.group(1) if m else text)


def _offline_suggestions(chunks, n=5):
    qs, seen = [], set()
    for c in chunks:
        for s in split_sentences(c["text"]):
            m = re.match(r"^((?:[\w\-]+ ){0,2}[\w\-]+(?: \([^)]{1,15}\))?) (?:is|are|refers to|means) (?:a|an|the)\b", s)
            if m:
                subj = m.group(1).strip()
                if subj.lower() not in seen and subj.split()[0].lower() not in STOPWORDS:
                    seen.add(subj.lower())
                    qs.append(f"What is {subj}?")
            if len(qs) >= n:
                return qs
    # fall back to the most frequent meaningful words
    words = Counter(w for c in chunks for w in tokenize(c["text"], True) if len(w) > 4 and not w.isdigit())
    for w, _ in words.most_common(20):
        if len(qs) >= n:
            break
        if w not in seen:
            seen.add(w)
            qs.append(f"What does the document say about {w}?")
    return qs


def _extractive_answer(question, chunk, mode):
    if mode == "detailed":
        return chunk["text"]
    q = set(tokenize(question, True))
    sents = split_sentences(chunk["text"])
    sents = [x for x in sents if re.search(r"[.!?।]$", x)] or sents or [chunk["text"]]
    ranked = sorted(sents, key=lambda s: len(q & set(tokenize(s))), reverse=True)
    return " ".join(ranked[:2])


# ---------------------------------------------------------------- engine
class Document:
    def __init__(self, name, chunks, exact_pages):
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.chunks = chunks
        self.exact_pages = exact_pages
        texts = [c["text"] for c in chunks]
        self.bm25 = BM25(texts)
        self.mode = "offline"
        self.emb = None
        if llm.available():
            try:
                self.emb = llm.embed(texts, "RETRIEVAL_DOCUMENT")
                self.mode = "gemini"
            except Exception as e:  # keep working offline
                print("Embedding failed, using offline search:", e)
        if self.emb is None:
            self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.tfidf_matrix = self.tfidf.fit_transform(texts)
        self.suggestions = []

    @property
    def threshold(self):
        return EMBED_THRESHOLD if self.mode == "gemini" else TFIDF_THRESHOLD

    def semantic_scores(self, queries):
        if self.mode == "gemini":
            try:
                q = llm.embed(queries, "RETRIEVAL_QUERY")
                return (self.emb @ q.T).max(axis=1)
            except Exception as e:
                print("Query embedding failed:", e)
                return None
        q = self.tfidf.transform(queries)
        return (self.tfidf_matrix @ q.T).toarray().max(axis=1)

    def search(self, queries):
        kw = self.bm25.scores(" ".join(queries))
        kw_norm = kw / kw.max() if kw.max() > 0 else kw
        sem = self.semantic_scores(queries)
        if sem is None:  # API failed mid-way: keyword only
            sem = kw_norm * self.threshold * 1.5
        sem = np.clip(sem, 0, 1)
        hybrid = ALPHA * sem + (1 - ALPHA) * kw_norm
        order = np.argsort(-hybrid)[:TOP_K]
        return [(int(i), float(hybrid[i]), float(sem[i]), float(kw[i])) for i in order]


class Engine:
    def __init__(self):
        self.docs = OrderedDict()
        self.lock = threading.Lock()

    # ---------- upload
    def add_document(self, filename, data):
        pages, exact = extract_pages(filename, data)
        chunks = make_chunks(pages)
        if not chunks:
            raise ValueError("No readable text found. If this is a scanned PDF, upload a text-based PDF instead.")
        doc = Document(filename, chunks, exact)
        doc.suggestions = self._suggest(doc)
        with self.lock:
            self.docs[doc.id] = doc
            while len(self.docs) > MAX_DOCS:
                self.docs.popitem(last=False)
        return {
            "doc_id": doc.id, "name": doc.name, "pages": len(pages), "chunks": len(chunks),
            "search_mode": doc.mode, "exact_pages": exact, "suggestions": doc.suggestions,
        }

    def _suggest(self, doc):
        if llm.available():
            step = max(1, len(doc.chunks) // 12)
            sample = "\n\n".join(c["text"] for c in doc.chunks[::step][:12])[:9000]
            prompt = ("Read the document excerpt below and write 5 short, useful questions a student "
                      "could ask about it. Each question must be answerable from the excerpt. "
                      'Return only a JSON array of strings.\n\nEXCERPT:\n' + sample)
            try:
                qs = _json_from_text(llm.generate(prompt, 0.4))
                qs = [str(q).strip() for q in qs if str(q).strip()][:5]
                if qs:
                    return qs
            except Exception as e:
                print("Suggestion generation failed:", e)
        return _offline_suggestions(doc.chunks)

    # ---------- question answering
    def ask(self, doc_id, question, mode="simple", language="auto"):
        doc = self.docs.get(doc_id)
        if doc is None:
            raise KeyError("Document not found. Upload the document again.")
        question = question.strip()
        if not question:
            raise ValueError("Type or speak a question first.")
        mode = "detailed" if mode == "detailed" else "simple"
        lang = language if language in LANGUAGES else detect_language(question)

        queries, english_q, note = [question], question, None
        if lang != "en":
            if llm.available():
                try:
                    english_q = llm.generate(
                        "Translate this question to English. Reply with the translation only.\n\n" + question, 0)
                    queries.append(english_q)
                except Exception as e:
                    print("Translation failed:", e)
            else:
                note = "Offline mode: Tamil/Telugu/Hindi answers need a GEMINI_API_KEY. Showing the English source."

        results = doc.search(queries)
        best_id, _, best_sem, best_kw = results[0]
        match = round(best_sem, 3)
        base = {"language": lang, "mode": mode, "match_score": match,
                "threshold": doc.threshold, "search_mode": doc.mode}

        if best_sem < doc.threshold and best_kw <= 3:
            return {**base, "found": False, "answer": NOT_FOUND[lang], "sources": [], "note": note}

        context = [doc.chunks[i] for i, *_ in results]
        answer, used = None, context[0]
        if llm.available():
            try:
                answer, used = self._llm_answer(question, context, mode, lang)
            except Exception as e:
                print("Answer generation failed:", e)
                note = "AI answer service unavailable, showing the best matching text from the document."
        if answer is None:
            answer = _extractive_answer(english_q, used, mode)
        if answer == "NOT_IN_DOCUMENT":
            return {**base, "found": False, "answer": NOT_FOUND[lang], "sources": [], "note": note}

        sources = [used] + [c for c in context if c["id"] != used["id"]][:2]
        return {**base, "found": True, "answer": answer, "note": note,
                "exact_pages": doc.exact_pages,
                "sources": [{"page": c["page"], "paragraph": c["para"], "text": c["text"]} for c in sources]}

    def _llm_answer(self, question, context, mode, lang):
        blocks = "\n\n".join(f"[{n}] (page {c['page']}, paragraph {c['para']})\n{c['text']}"
                             for n, c in enumerate(context, 1))
        style = ("Answer in 1-2 short, simple sentences that a beginner can understand."
                 if mode == "simple" else
                 "Give a detailed, well-explained answer (one or two paragraphs, use points if helpful).")
        prompt = f"""You answer questions using ONLY the numbered document passages below.
Rules:
- If the passages do not contain the answer, set "answer" to exactly NOT_IN_DOCUMENT.
- Never use outside knowledge and never guess.
- {style}
- Write the answer in {LANGUAGES[lang]}.
- "source" is the number of the passage that best supports the answer.
Return only JSON: {{"answer": "...", "source": 1}}

PASSAGES:
{blocks}

QUESTION: {question}"""
        data = _json_from_text(llm.generate(prompt, 0.1))
        answer = str(data.get("answer", "")).strip()
        if not answer or "NOT_IN_DOCUMENT" in answer:
            return "NOT_IN_DOCUMENT", context[0]
        try:
            used = context[int(data.get("source", 1)) - 1]
        except (ValueError, IndexError, TypeError):
            used = context[0]
        return answer, used
