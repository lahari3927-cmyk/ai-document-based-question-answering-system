const $ = (id) => document.getElementById(id);
const state = { docId: null, mode: "simple", busy: false };
const SPEECH_LANG = { auto: "en-IN", en: "en-IN", ta: "ta-IN", te: "te-IN", hi: "hi-IN" };

const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function highlight(text, question) {
  const words = (question.toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) || []);
  let html = esc(text);
  [...new Set(words)].forEach((w) => {
    const re = new RegExp(`(${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "giu");
    html = html.replace(re, "<mark>$1</mark>");
  });
  return html;
}

function addMessage(html, cls) {
  const box = $("messages");
  const empty = box.querySelector(".empty");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = cls;
  div.innerHTML = html;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

async function api(url, options) {
  const res = await fetch(url, options);
  let data;
  try { data = await res.json(); } catch { throw new Error("Server returned an invalid response."); }
  if (!res.ok) throw new Error(data.error || "Request failed.");
  return data;
}

/* ---------- health ---------- */
api("/api/health").then((d) => {
  const s = $("aiStatus");
  s.textContent = d.ai_enabled ? "AI mode on (Gemini)" : "Offline mode: add GEMINI_API_KEY for AI answers and languages";
  s.classList.toggle("on", d.ai_enabled);
}).catch(() => {});

/* ---------- upload ---------- */
async function upload(file) {
  if (!file) return;
  const info = $("docInfo");
  info.hidden = false;
  info.innerHTML = `<b>${esc(file.name)}</b>Reading document and preparing questions…`;
  $("suggestBox").hidden = true;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const d = await api("/api/upload", { method: "POST", body: fd });
    state.docId = d.doc_id;
    info.innerHTML = `<b>${esc(d.name)}</b>${d.pages} page(s), ${d.chunks} passages indexed.<br>
      Search: keyword + ${d.search_mode === "gemini" ? "meaning-based (Gemini embeddings)" : "offline similarity"}`;
    const sug = $("suggestions");
    sug.innerHTML = "";
    d.suggestions.forEach((q) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = q;
      b.onclick = () => { $("question").value = q; ask(); };
      sug.appendChild(b);
    });
    $("suggestBox").hidden = d.suggestions.length === 0;
    $("question").disabled = false;
    $("askBtn").disabled = false;
    $("messages").innerHTML = `<p class="empty">Ready. Ask anything about “${esc(d.name)}”.</p>`;
    $("question").focus();
  } catch (e) {
    info.innerHTML = `<b>Upload failed</b>${esc(e.message)}`;
  }
}
$("fileInput").addEventListener("change", (e) => upload(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

/* ---------- mode toggle ---------- */
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  state.mode = b.dataset.mode;
  document.querySelectorAll(".seg button").forEach((x) => {
    x.classList.toggle("on", x === b);
    x.setAttribute("aria-pressed", x === b);
  });
}));

/* ---------- ask ---------- */
async function ask() {
  const q = $("question").value.trim();
  if (!q || !state.docId || state.busy) return;
  state.busy = true;
  $("askBtn").disabled = true;
  addMessage(esc(q), "q");
  $("question").value = "";
  const wait = addMessage('<span class="thinking">Searching the document…</span>', "a");
  try {
    const d = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: state.docId, question: q, mode: state.mode, language: $("language").value }),
    });
    wait.className = d.found ? "a" : "a notfound";
    let html = `<div class="text">${esc(d.answer)}</div>`;
    if (d.note) html += `<div class="note">${esc(d.note)}</div>`;
    html += `<div class="meta"><span>Match score ${d.match_score.toFixed(2)} (needs ${d.threshold.toFixed(2)})</span>
      <span>${d.mode === "detailed" ? "Detailed" : "Simple"} answer</span>
      <button type="button" class="speak">Read aloud</button></div>`;
    if (d.found && d.sources.length) {
      const s = d.sources[0];
      const pageLabel = d.exact_pages ? `Page ${s.page}` : `Section ${s.page}`;
      html += `<div class="source"><span class="tab">${pageLabel}, paragraph ${s.paragraph}</span>${highlight(s.text, q)}</div>`;
      if (d.sources.length > 1) {
        html += `<details class="more"><summary>Other related passages</summary>${d.sources.slice(1).map((o) =>
          `<div class="source"><span class="tab">${d.exact_pages ? "Page" : "Section"} ${o.page}, paragraph ${o.paragraph}</span>${highlight(o.text, q)}</div>`).join("")}</details>`;
      }
    }
    wait.innerHTML = html;
    wait.querySelector(".speak").onclick = () => speak(d.answer, d.language);
  } catch (e) {
    wait.className = "a notfound";
    wait.innerHTML = `<div class="text">${esc(e.message)}</div>`;
  } finally {
    state.busy = false;
    $("askBtn").disabled = false;
    $("messages").scrollTop = $("messages").scrollHeight;
  }
}
$("askBtn").addEventListener("click", ask);
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });

/* ---------- voice: speech-to-text and read aloud ---------- */
function speak(text, lang) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = SPEECH_LANG[lang] || "en-IN";
  speechSynthesis.speak(u);
}

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
const mic = $("micBtn");
const hint = $("micHint");
let rec = null;
if (!SR) {
  mic.disabled = true;
  mic.title = "Voice input needs Chrome or Edge";
} else {
  mic.addEventListener("click", () => {
    if (!state.docId) { hint.hidden = false; hint.textContent = "Upload a document first."; return; }
    if (rec) { rec.stop(); return; }
    rec = new SR();
    rec.lang = SPEECH_LANG[$("language").value];
    rec.interimResults = true;
    rec.onstart = () => { mic.classList.add("live"); hint.hidden = false;
      hint.textContent = `Listening (${rec.lang})… pick the language first for Tamil, Telugu or Hindi.`; };
    rec.onresult = (e) => {
      const text = Array.from(e.results).map((r) => r[0].transcript).join("");
      $("question").value = text;
      if (e.results[e.results.length - 1].isFinal) { rec.stop(); ask(); }
    };
    rec.onerror = (e) => { hint.hidden = false;
      hint.textContent = e.error === "not-allowed" ? "Microphone blocked. Allow mic access in the browser address bar."
        : e.error === "no-speech" ? "No speech heard. Tap the mic and speak again." : `Voice input error: ${e.error}`; };
    rec.onend = () => { mic.classList.remove("live"); rec = null; };
    rec.start();
  });
}
