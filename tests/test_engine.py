"""Run: python -m tests.test_engine   (works without an API key, using offline mode)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GEMINI_API_KEY", "")

from qa_engine import Engine, detect_language  # noqa: E402

path = os.path.join(os.path.dirname(__file__), "..", "sample_docs", "machine_learning_notes.pdf")
eng = Engine()
info = eng.add_document("machine_learning_notes.pdf", open(path, "rb").read())
print("Upload:", {k: info[k] for k in ("pages", "chunks", "search_mode")})
print("Suggestions:", info["suggestions"])
assert info["pages"] == 3 and info["suggestions"]

r = eng.ask(info["doc_id"], "What is supervised learning?", "simple")
print("\nSimple:", r["answer"], "| page", r["sources"][0]["page"], "| score", r["match_score"])
assert r["found"] and r["sources"][0]["page"] == 2

r = eng.ask(info["doc_id"], "How does RAG reduce hallucination?", "detailed")
print("Detailed:", r["answer"][:120], "... | page", r["sources"][0]["page"])
assert r["found"] and r["sources"][0]["page"] == 3

r = eng.ask(info["doc_id"], "Who won the cricket world cup final?", "simple")
print("Unrelated:", r["answer"], "| score", r["match_score"])
assert not r["found"]

assert detect_language("மெஷின் லேர்னிங் என்றால் என்ன?") == "ta"
assert detect_language("మెషిన్ లెర్నింగ్ అంటే ఏమిటి?") == "te"
assert detect_language("मशीन लर्निंग क्या है?") == "hi"
assert detect_language("What is ML?") == "en"
print("\nAll tests passed.")
