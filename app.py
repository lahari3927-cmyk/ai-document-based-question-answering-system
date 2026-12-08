"""Flask web app for the AI Document Based Question Answering System."""
import os

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, jsonify, render_template, request  # noqa: E402

import llm  # noqa: E402
from qa_engine import Engine  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
engine = Engine()
ALLOWED = {"pdf", "docx", "txt", "md"}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", ai_enabled=llm.available())


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="Choose a file to upload."), 400
    if f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        return jsonify(error="Unsupported file type. Upload a PDF, DOCX or TXT file."), 400
    try:
        return jsonify(engine.add_document(f.filename, f.read()))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        app.logger.exception("Upload failed")
        return jsonify(error=f"Could not read this file ({type(e).__name__}). Try another file."), 500


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(engine.ask(
            data.get("doc_id", ""),
            data.get("question", ""),
            data.get("mode", "simple"),
            data.get("language", "auto"),
        ))
    except KeyError as e:
        return jsonify(error=str(e).strip("'\"")), 404
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        app.logger.exception("Ask failed")
        return jsonify(error=f"Something went wrong while answering ({type(e).__name__})."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"File is too large. The limit is {os.getenv('MAX_UPLOAD_MB', '25')} MB."), 413


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print(f"\n  Open http://127.0.0.1:{port} in Chrome or Edge\n")
    print("  AI mode:", "ON (Gemini)" if llm.available() else "OFF (offline fallback, add GEMINI_API_KEY to .env)")
    app.run(host="0.0.0.0", port=port, debug=False)
