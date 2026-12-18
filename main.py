import base64
import html
import io
import json
import logging
import os
import re
import sqlite3
import textwrap
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import asynccontextmanager
from functools import cache, lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("noor")
logger.setLevel(logging.INFO)

MODEL_NAME = "intfloat/multilingual-e5-small"
EMBED_DIM = 384
QURAN_INDEX_VERSION = "3-uthmani-canonical"
BATCH = 64

DATA_DIR = os.environ.get("NOOR_DATA_DIR", "/config")
DB_PATH = os.path.join(DATA_DIR, "vectors.db")
CSV_PATH = os.path.join(DATA_DIR, "quran-dataset.csv")
MODELS_DIR = os.path.join(DATA_DIR, "models")

AIGW_URL = os.environ.get("AIGW_URL", "http://aigw.aigw.svc.cluster.local:5006")
AIGW_KEY = os.environ.get("AIGW_KEY", "")
AIGW_MODEL = os.environ.get("AIGW_MODEL", "sonnet")
AIGW_TIMEOUT = 120

STT_URL = os.environ.get("STT_URL", "http://stt.stt.svc.cluster.local:8000")
STT_MODEL = os.environ.get("STT_MODEL", "Systran/faster-whisper-small")

def _rate_limit(limit, window=60.0):
    visits: dict[str, tuple[int, float]] = {}

    async def check(request: Request):
        ip = request.headers.get("x-real-ip") or request.client.host
        now = time.monotonic()
        if len(visits) > 10000:
            for k in [k for k, (_, reset) in visits.items() if now > reset]:
                del visits[k]
        count, reset = visits.get(ip, (0, 0.0))
        if now > reset:
            count, reset = 0, now + window
        if count >= limit:
            raise HTTPException(status_code=429, detail="Too many requests - slow down.")
        visits[ip] = (count + 1, reset)

    return [Depends(check)]

COL_SURAH = "surah_no"
COL_AYAH = "ayah_no_surah"
COL_AR = "ayah_ar"
COL_EN = "ayah_en"
COL_PLAIN = "ayah_plain"

_ARABIC_MARKS = re.compile("[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed]")
_ALEFS = str.maketrans("ٱأإآ", "اااا")

def _plain(text):
    return _ARABIC_MARKS.sub("", text).translate(_ALEFS)

QURAN_COLS = ("surah", "ayah", "text", "translation")
HADITH_COLS = ("collection", "hadith_number", "text", "reference")

HADITH_SOURCES = (
    (
        "https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions/eng-bukhari.json",
        "Sahih Bukhari",
    ),
    (
        "https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions/eng-muslim.json",
        "Sahih Muslim",
    ),
)

THEMES = {
    "Faith & Belief": ["believe", "faith", "trust", "Allah", "Lord"],
    "Prayer & Worship": ["pray", "worship", "prostrate", "bow", "glorify"],
    "Charity & Kindness": ["give", "charity", "poor", "needy", "kindness"],
    "Justice & Truth": ["just", "fair", "judge", "right", "truth"],
    "Mercy & Forgiveness": ["mercy", "forgive", "compassion", "grace", "pardon"],
    "Guidance & Wisdom": ["guide", "wisdom", "knowledge", "understand", "reflect"],
    "Paradise & Hell": ["paradise", "garden", "hell", "fire", "punishment"],
    "Prophets & Messengers": ["prophet", "messenger", "Moses", "Jesus", "Abraham"],
}

QA_SYSTEM = (
    "You answer questions about Islam strictly from the Qur'an verses and hadith the user provides. "
    "Ground every statement in those passages and cite each with its bracketed reference, e.g. [2:255] "
    "or [Sahih Bukhari 1]. If the passages do not address the question, say so plainly. Do not issue "
    "legal rulings; report what the sources say and suggest consulting a qualified scholar for rulings. "
    "Answer in BOTH Arabic and English: give the answer in Arabic first under a line that reads "
    "'العربية', then the same answer in English under a line that reads 'English'. Keep each language to "
    "at most three short paragraphs, grounded in the same cited passages. Write in plain prose with "
    "ordinary punctuation (commas, periods, hyphens); never use em-dashes or en-dashes."
)

def serialize_f32(vector):
    return np.asarray(vector, dtype=np.float32).tobytes()

def _vec_search(db, vec_table, meta_table, id_col, columns, query_emb, limit, surah=None):
    within = f" AND rowid IN (SELECT {id_col} FROM {meta_table} WHERE surah=?)" if surah else ""
    hits = db.execute(
        f"SELECT rowid, distance FROM {vec_table} WHERE embedding MATCH ? AND k = ?{within} ORDER BY distance",
        [serialize_f32(query_emb), limit, *([surah] if surah else [])],
    ).fetchall()
    if not hits:
        return []
    ids = [h[0] for h in hits]
    score = {h[0]: max(0.0, 1.0 - h[1]) for h in hits}
    placeholders = ",".join("?" * len(ids))
    rows = db.execute(
        f"SELECT {id_col},{','.join(columns)} FROM {meta_table} WHERE {id_col} IN ({placeholders})",
        ids,
    ).fetchall()
    meta = {r[0]: r[1:] for r in rows}
    return [dict(zip(columns, meta[i]), score=score[i]) for i in ids if i in meta]

class SearchQuery(BaseModel):
    query: str
    limit: int = Field(10, ge=1, le=50)
    surah_filter: int | None = Field(None, ge=1, le=114)
    similarity_threshold: float = Field(0.3, ge=0.0, le=1.0)

class CountQuery(BaseModel):
    word: str
    case_sensitive: bool = False

class QAQuery(BaseModel):
    question: str
    limit: int = Field(5, ge=1, le=10)
    online: bool = False

class TranscribeQuery(BaseModel):
    audio: str = Field(..., max_length=2_700_000)
    content_type: str = Field("audio/webm", max_length=80, pattern=r"^[\w.+-]+/[\w.+-]+$")

def _connect():
    import sqlite_vec

    db = sqlite3.connect(DB_PATH, check_same_thread=False)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    for pragma in (
        "PRAGMA journal_mode=WAL",
        "PRAGMA synchronous=NORMAL",
        "PRAGMA cache_size=10000",
        "PRAGMA temp_store=MEMORY",
        "PRAGMA mmap_size=268435456",
    ):
        db.execute(pragma)
    return db

def _create_hadith_metadata(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS hadith_metadata "
        "(hadith_id INTEGER PRIMARY KEY AUTOINCREMENT, collection TEXT, hadith_number TEXT, text TEXT, reference TEXT)"
    )

def _init_schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    db.execute(
        "CREATE TABLE IF NOT EXISTS quran_metadata "
        "(verse_id INTEGER PRIMARY KEY, surah INTEGER, ayah INTEGER, text TEXT, translation TEXT)"
    )
    _create_hadith_metadata(db)
    db.commit()

def _ensure_model(db):
    stored = db.execute("SELECT value FROM meta WHERE key='model'").fetchone()
    if stored is None or stored[0] != MODEL_NAME:
        logger.info(
            "Model changed (%s -> %s), rebuilding",
            stored[0] if stored else "none",
            MODEL_NAME,
        )
        for table in ("quran_vec", "hadith_vec"):
            db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute("DELETE FROM quran_metadata")
        db.execute("DELETE FROM hadith_metadata")
        db.execute("DELETE FROM meta WHERE key='hadith_total'")
    for table in ("quran_vec", "hadith_vec"):
        db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0(embedding float[{EMBED_DIM}] distance_metric=cosine)"
        )
    db.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('model', ?)", [MODEL_NAME]
    )
    db.commit()

def _run_batches(state, stop, texts, label, start, persist):
    total = len(texts)
    for i in range(start, total, BATCH):
        if stop.is_set():
            return False
        embeddings = state.model.encode(texts[i : i + BATCH], batch_size=32)
        persist(i, embeddings)
        state.db.commit()
        done = min(i + BATCH, total)
        state.index_progress = f"{label}: {done}/{total}"
        if done % 256 == 0 or done == total:
            logger.info("Indexed %s %d/%d", label, done, total)
    return True

def _index_quran(state, stop, build=True):
    db = state.db
    df = state.df_verses
    total = len(df)
    ver = db.execute("SELECT value FROM meta WHERE key='quran_index_version'").fetchone()
    if ver is None or ver[0] != QURAN_INDEX_VERSION:
        logger.info("Quran embedding strategy changed -> rebuilding index")
        db.execute("DROP TABLE IF EXISTS quran_vec")
        db.execute(
            f"CREATE VIRTUAL TABLE quran_vec USING vec0(embedding float[{EMBED_DIM}] distance_metric=cosine)"
        )
        db.execute("DELETE FROM quran_metadata")
        db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('quran_index_version', ?)",
            [QURAN_INDEX_VERSION],
        )
        db.commit()
    start = db.execute("SELECT COUNT(*) FROM quran_vec").fetchone()[0]
    if start >= total:
        state.quran_ready = True
        return
    if not build:
        return

    ar = df[COL_AR].astype(str).to_numpy()
    en = df[COL_EN].astype(str).to_numpy()
    surah = df[COL_SURAH].to_numpy()
    ayah = df[COL_AYAH].to_numpy()
    uth = _data_file("quran-uthmani.json")
    ar = np.array([uth[f"{int(surah[j])}:{int(ayah[j])}"] for j in range(total)], dtype=object)
    texts = [f"passage: {a} {e}" for a, e in zip(ar, en)]

    def persist(i, embeddings):
        rows = range(i, min(i + BATCH, total))
        db.executemany(
            "INSERT OR REPLACE INTO quran_metadata VALUES (?,?,?,?,?)",
            [
                (j, int(surah[j]), int(ayah[j]), ar[j][:5000], en[j][:5000])
                for j in rows
            ],
        )
        db.executemany(
            "INSERT INTO quran_vec (rowid, embedding) VALUES (?,?)",
            [(j, serialize_f32(embeddings[j - i])) for j in rows],
        )

    logger.info("Indexing Quran (%d/%d)", start, total)
    if _run_batches(state, stop, texts, "Quran", start, persist):
        state.quran_ready = True
        logger.info("Quran index complete (%d)", total)

def _download_hadith(stop):
    records = []
    for url, name in HADITH_SOURCES:
        if stop.is_set():
            return None
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read())
        logger.info("%s: %d hadiths", name, len(data["hadiths"]))
        short = name.split()[-1]
        for h in data["hadiths"]:
            number = str(h["hadithnumber"])
            records.append(
                {
                    "collection": name,
                    "hadith_number": number,
                    "text": h.get("text", "")[:9900],
                    "reference": f"{short} {number}",
                }
            )
    return records

def _index_hadith(state, stop, build=True):
    db = state.db
    target = db.execute("SELECT value FROM meta WHERE key='hadith_total'").fetchone()
    count = db.execute("SELECT COUNT(*) FROM hadith_vec").fetchone()[0]
    if target and count >= int(target[0]):
        state.hadith_ready = True
        return
    if not build:
        return

    logger.info("Downloading hadith collections")
    records = _download_hadith(stop)
    if records is None:
        return
    total = len(records)

    if not target:
        db.execute("DELETE FROM hadith_vec")
        db.execute("DROP TABLE IF EXISTS hadith_metadata")
        _create_hadith_metadata(db)
        db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('hadith_total', ?)",
            [str(total)],
        )
        db.commit()
        count = 0

    texts = ["passage: " + (r["text"].strip()[:2000] or "[No text]") for r in records]

    def persist(i, embeddings):
        batch = records[i : i + BATCH]
        db.executemany(
            "INSERT INTO hadith_metadata (collection, hadith_number, text, reference) VALUES (?,?,?,?)",
            [
                (r["collection"], r["hadith_number"], r["text"], r["reference"])
                for r in batch
            ],
        )
        last = db.execute("SELECT last_insert_rowid()").fetchone()[0]
        first = last - len(batch) + 1
        db.executemany(
            "INSERT INTO hadith_vec (rowid, embedding) VALUES (?,?)",
            [(first + k, serialize_f32(embeddings[k])) for k in range(len(batch))],
        )

    logger.info("Indexing Hadith (%d/%d)", count, total)
    if _run_batches(state, stop, texts, "Hadith", count, persist):
        state.hadith_ready = True
        logger.info("Hadith index complete (%d)", total)

@cache
def _data_file(name):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name), encoding="utf-8") as f:
        return json.load(f)

def _index_all(state, stop):
    try:
        _index_quran(state, stop)
        if stop.is_set():
            return
        _index_hadith(state, stop)
        if not stop.is_set():
            state.index_progress = "Ready"
            logger.info("Indexing complete")
    except Exception:
        if not stop.is_set():
            logger.exception("Indexing failed")
            state.index_progress = "Error"

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Noor")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.environ.setdefault("HF_HUB_CACHE", MODELS_DIR)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
        model = SentenceTransformer(MODEL_NAME)
    logger.info("Model loaded (%dd)", EMBED_DIM)

    db = _connect()
    _init_schema(db)
    _ensure_model(db)

    df = pd.read_csv(CSV_PATH)
    df[COL_EN] = df[COL_EN].fillna("")
    uth = _data_file("quran-uthmani.json")
    df[COL_AR] = [uth[f"{int(sv)}:{int(av)}"] for sv, av in zip(df[COL_SURAH], df[COL_AYAH])]
    df[COL_PLAIN] = df[COL_AR].map(_plain)
    logger.info("%d verses loaded", len(df))

    @lru_cache(maxsize=2048)
    def embed(text):
        return np.asarray(model.encode("query: " + text), dtype=np.float32)

    s = app.state
    s.model = model
    s.db = db
    s.df_verses = df
    s.embed = embed
    s.quran_ready = False
    s.hadith_ready = False
    s.index_progress = "Starting"
    s.cache = {}

    def _warm_and_index(state, ev):
        _index_all(state, ev)
        try:
            _vec_search(
                state.db, "quran_vec", "quran_metadata", "verse_id", QURAN_COLS,
                state.embed("نور"), 1,
            )
        except Exception:
            logger.exception("search warm-up failed")

    stop = threading.Event()
    _index_quran(s, stop, build=False)
    _index_hadith(s, stop, build=False)
    indexed = s.quran_ready and s.hadith_ready
    thread = threading.Thread(target=_warm_and_index, args=(s, stop), daemon=True)
    thread.start()
    if indexed:
        thread.join()
    logger.info("API ready" if indexed else "API ready, indexing in background")

    yield

    stop.set()
    thread.join(timeout=5)
    db.close()

app = FastAPI(title="Noor", lifespan=lifespan)

def _indexing(progress):
    return {"results": [], "total": 0, "indexing": True, "progress": progress}

def _format_context(verses, hadith):
    lines = [f"[{v['surah']}:{v['ayah']}] {v['translation']}" for v in verses]
    lines += [
        f"[{h['collection']} {h['hadith_number']}] {h['text'][:600]}" for h in hadith
    ]
    return "\n".join(lines)

def _aigw_chat(messages):
    body = json.dumps(
        {"model": AIGW_MODEL, "messages": messages, "stream": False}
    ).encode()
    req = urllib.request.Request(
        f"{AIGW_URL}/v1/chat/completions",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {AIGW_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=AIGW_TIMEOUT) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as e:
        logger.error("aigw call failed: %s", e)
        raise HTTPException(status_code=502, detail="Q&A backend unavailable")

def _stt(audio, filename, content_type):
    boundary = "----noortranscribe"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{STT_MODEL}\r\n'.encode()
        + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'.encode()
        + audio
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        f"{STT_URL}/v1/audio/transcriptions",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read()).get("text", "").strip()
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        logger.error("stt call failed: %s", e)
        raise HTTPException(status_code=502, detail="Transcription unavailable")

@app.get("/api/health")
async def health(request: Request):
    s = request.app.state
    return {
        "status": "ready" if s.quran_ready else "indexing",
        "quran_ready": s.quran_ready,
        "hadith_ready": s.hadith_ready,
        "progress": s.index_progress,
    }

@app.get("/api/stats", dependencies=_rate_limit(60))
def stats(request: Request):
    s = request.app.state
    return {
        "total_verses": len(s.df_verses),
        "status": "Ready" if s.quran_ready else "Loading",
        "quran_ready": s.quran_ready,
        "hadith_ready": s.hadith_ready,
        "indexed_verses": s.db.execute("SELECT COUNT(*) FROM quran_vec").fetchone()[0],
        "total_hadiths": s.db.execute("SELECT COUNT(*) FROM hadith_vec").fetchone()[0],
    }

def _verse_by_ref(state, q):
    ref = re.match(r"^(\d+)[:\s]+(\d+)$", q)
    if not ref:
        return None
    surah, ayah = int(ref.group(1)), int(ref.group(2))
    df = state.df_verses
    row = df[(df[COL_SURAH] == surah) & (df[COL_AYAH] == ayah)]
    if row.empty:
        return None
    r = row.iloc[0]
    return {"surah": surah, "ayah": ayah, "text": r[COL_AR], "translation": r[COL_EN], "score": 1.0}

def _hadith_by_ref(state, q):
    ref = re.match(r"^(?:sahih\s+)?(bukhari|muslim)[:#\s]+(\d+(?:\.\d+)?)$", q, re.IGNORECASE)
    if not ref:
        return None
    row = state.db.execute(
        f"SELECT {','.join(HADITH_COLS)} FROM hadith_metadata WHERE reference=?",
        [f"{ref.group(1).capitalize()} {ref.group(2)}"],
    ).fetchone()
    return dict(zip(HADITH_COLS, row), score=1.0) if row else None

def _shared(state, quran, hadith, lang="en"):
    if verse := _verse_by_ref(state, quran.strip()):
        name = _data_file("chapters.json")[verse["surah"] - 1][lang]
        return f"{name} {verse['surah']}:{verse['ayah']}", verse["text"], verse["translation"]
    if found := _hadith_by_ref(state, hadith.strip()):
        return f"{found['collection']} #{found['hadith_number']}", "", found["text"]
    return None

@app.get("/api/preview", response_class=HTMLResponse)
def preview(request: Request, quran: str = "", hadith: str = ""):
    """Link-preview tags for a shared verse or hadith, which nginx inserts into the page head."""
    shared = _shared(request.app.state, quran, hadith)
    if not shared:
        return ""
    title, _, english = shared
    tags = {
        "og:site_name": "Noor",
        "og:title": title,
        "og:description": textwrap.shorten(english, 300, placeholder="…"),
        "og:image": str(request.url.replace(path=f"{request.url.path}.png")),
        "og:image:type": "image/png",
        "og:image:width": "1200",
        "og:image:height": "630",
    }
    return '<meta name="twitter:card" content="summary_large_image" />' + "".join(
        f'<meta property="{k}" content="{html.escape(v)}" />' for k, v in tags.items()
    )

_card_lock = threading.Lock()

@cache
def _card_compiler():
    import typst

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview")
    return typst.Compiler(os.path.join(folder, "card.typ"), font_paths=[os.path.join(folder, "fonts")], ignore_system_fonts=True)

@lru_cache(maxsize=32)
def _card(title, arabic, english, shape, theme):
    with _card_lock:
        return _card_compiler().compile(
            format="png",
            ppi=72,
            sys_inputs={"title": title, "arabic": arabic, "english": english, "shape": shape, "theme": theme},
        )

def _picture(shared, shape, theme):
    if not shared:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(
        _card(*shared, shape, theme), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"}
    )

@app.get("/api/preview.png", dependencies=_rate_limit(60))
def preview_image(request: Request, quran: str = "", hadith: str = ""):
    """The wide picture of a shared verse or hadith that chat apps show with its link."""
    return _picture(_shared(request.app.state, quran, hadith), "wide", "light")

@app.get("/api/picture.png", dependencies=_rate_limit(60))
def picture(
    request: Request,
    quran: str = "",
    hadith: str = "",
    lang: Literal["en", "ar"] = "en",
    theme: Literal["light", "dark"] = "light",
):
    """The same picture with the complete text, to copy, save or send."""
    return _picture(_shared(request.app.state, quran, hadith, lang), "full", theme)

@app.post("/api/search", dependencies=_rate_limit(60))
def search_verses(query: SearchQuery, request: Request):
    s = request.app.state
    if not s.quran_ready:
        return _indexing(s.index_progress)
    q = query.query.strip()
    if not q:
        return {"results": [], "total": 0}

    if verse := _verse_by_ref(s, q):
        return {"results": [verse], "total": 1}

    hits = _vec_search(
        s.db,
        "quran_vec",
        "quran_metadata",
        "verse_id",
        QURAN_COLS,
        s.embed(q),
        query.limit,
        query.surah_filter,
    )
    results = [r for r in hits if r["score"] >= query.similarity_threshold]
    return {"results": results, "total": len(results)}

@app.post("/api/hadith/search", dependencies=_rate_limit(60))
def search_hadith(query: SearchQuery, request: Request):
    s = request.app.state
    if not s.hadith_ready:
        return _indexing(s.index_progress)
    q = query.query.strip()
    if not q:
        return {"results": [], "total": 0}

    if hadith := _hadith_by_ref(s, q):
        return {"results": [hadith], "total": 1}

    hits = _vec_search(
        s.db,
        "hadith_vec",
        "hadith_metadata",
        "hadith_id",
        HADITH_COLS,
        s.embed(q),
        query.limit,
    )
    results = [r for r in hits if r["score"] >= query.similarity_threshold]
    return {"results": results, "total": len(results)}

TAFSIR_ID = 169
_QURAN_UA = "noor/1.0 (+https://noor.pyxis3.ai)"

def _quran_api(path):
    req = urllib.request.Request(f"https://api.quran.com/api/v4/{path}", headers={"User-Agent": _QURAN_UA})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except (OSError, ValueError) as e:
        logger.error("quran.com %s: %s", path, e)
        return None

def _strip_html(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()

def _fetch_tafsir(verse_key):
    data = _quran_api(f"tafsirs/{TAFSIR_ID}/by_ayah/{verse_key}")
    return _strip_html((data.get("tafsir") or {}).get("text", ""))[:1400] if data else ""

@app.post("/api/qa", dependencies=_rate_limit(20))
def qa(query: QAQuery, request: Request):
    s = request.app.state
    if not s.quran_ready:
        return {
            "answer": "",
            "citations": [],
            "indexing": True,
            "progress": s.index_progress,
        }
    q = query.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    embedding = s.embed(q)
    verses = _vec_search(
        s.db,
        "quran_vec",
        "quran_metadata",
        "verse_id",
        QURAN_COLS,
        embedding,
        query.limit,
    )
    hadith = (
        _vec_search(
            s.db,
            "hadith_vec",
            "hadith_metadata",
            "hadith_id",
            HADITH_COLS,
            embedding,
            3,
        )
        if s.hadith_ready
        else []
    )
    if not verses and not hadith:
        return {
            "answer": "No relevant passages were found for that question.",
            "citations": [],
        }
    context = _format_context(verses, hadith)
    online = None
    if query.online and verses:
        vk = f"{verses[0]['surah']}:{verses[0]['ayah']}"
        tafsir = _fetch_tafsir(vk)
        if tafsir:
            context += (
                f"\n\nClassical commentary (Tafsir Ibn Kathir, retrieved online from Quran.com) "
                f"on {vk}:\n{tafsir}"
            )
            online = {"label": "Tafsir Ibn Kathir", "via": "Quran.com", "verse": vk}
    messages = [
        {"role": "system", "content": QA_SYSTEM},
        {"role": "user", "content": f"Question: {q}\n\nPassages:\n{context}"},
    ]
    return {"answer": _aigw_chat(messages), "citations": verses + hadith, "online": online}

@app.post("/api/transcribe", dependencies=_rate_limit(15))
def transcribe(query: TranscribeQuery):
    try:
        audio = base64.b64decode(query.audio, validate=True)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid audio")
    return {"text": _stt(audio, f"audio.{query.content_type.split('/')[1]}", query.content_type)}

@app.post("/api/count", dependencies=_rate_limit(60))
def count_word(query: CountQuery, request: Request):
    df = request.app.state.df_verses
    word = query.word.strip()
    if not word:
        raise HTTPException(status_code=400, detail="Word cannot be empty")

    combined = df[COL_PLAIN] + " " + df[COL_EN]
    counts = combined.str.count(
        re.escape(_plain(word)), flags=0 if query.case_sensitive else re.IGNORECASE
    )
    mask = counts > 0
    examples = [
        {
            "surah": int(df.at[idx, COL_SURAH]),
            "ayah": int(df.at[idx, COL_AYAH]),
            "text": df.at[idx, COL_AR],
            "translation": df.at[idx, COL_EN],
            "matches": int(counts[idx]),
        }
        for idx in df.index[mask][:10]
    ]
    return {
        "word": word,
        "count": int(counts.sum()),
        "examples": examples,
        "total_verses_with_word": int(mask.sum()),
    }

@app.get("/api/related/{surah}/{ayah}", dependencies=_rate_limit(30))
def related(surah: int, ayah: int, request: Request, limit: int = Query(6, ge=1, le=20)):
    """Verses semantically nearest to a given verse, using its own stored embedding."""
    s = request.app.state
    if not s.quran_ready:
        return {"results": [], "indexing": True, "progress": s.index_progress}
    db = s.db
    row = db.execute(
        "SELECT verse_id FROM quran_metadata WHERE surah=? AND ayah=?", [surah, ayah]
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Verse not found")
    vid = row[0]
    emb = db.execute("SELECT embedding FROM quran_vec WHERE rowid=?", [vid]).fetchone()
    if not emb:
        return {"results": []}
    hits = db.execute(
        "SELECT rowid, distance FROM quran_vec WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
        [emb[0], limit + 1],
    ).fetchall()
    score = {h[0]: max(0.0, 1.0 - h[1]) for h in hits}
    ids = [h[0] for h in hits if h[0] != vid][:limit]
    if not ids:
        return {"results": []}
    ph = ",".join("?" * len(ids))
    rows = db.execute(
        f"SELECT verse_id,{','.join(QURAN_COLS)} FROM quran_metadata WHERE verse_id IN ({ph})", ids
    ).fetchall()
    meta = {r[0]: r[1:] for r in rows}
    return {"results": [dict(zip(QURAN_COLS, meta[i]), score=score[i]) for i in ids if i in meta]}

@app.get("/api/words/{surah}/{ayah}", dependencies=_rate_limit(40))
def words(surah: int, ayah: int):
    data = _quran_api(f"verses/by_key/{surah}:{ayah}?words=true&word_fields=text_uthmani,char_type_name")
    if not data:
        return {"words": []}
    return {"words": [
        {"ar": w.get("text_uthmani", ""), "en": (w.get("translation") or {}).get("text", "")}
        for w in data.get("verse", {}).get("words", [])
        if w.get("char_type_name") == "word"
    ]}

@lru_cache(maxsize=256)
def _timings(recitation, surah):
    data = _quran_api(f"recitations/{recitation}/by_chapter/{surah}?fields=segments&per_page=300")
    if not data:
        raise HTTPException(status_code=502, detail="Timings unavailable")
    return {
        f["verse_key"]: [[int(x) for x in seg[1:4]] for seg in f.get("segments") or [] if len(seg) >= 4]
        for f in data.get("audio_files", [])
    }

@app.get("/api/timings/{recitation}/{surah}", dependencies=_rate_limit(30))
def timings(response: Response, recitation: int = Path(ge=1, le=12), surah: int = Path(ge=1, le=114)):
    response.headers["Cache-Control"] = "public, max-age=86400"
    return {"timings": _timings(recitation, surah)}

@app.get("/api/tafsir/{surah}/{ayah}", dependencies=_rate_limit(40))
def tafsir(surah: int, ayah: int):
    return {"tafsir": _fetch_tafsir(f"{surah}:{ayah}")}

TRANSLATIONS = {20: "Saheeh International", 19: "Pickthall", 22: "Yusuf Ali", 85: "Abdel Haleem"}

@app.get("/api/translations/{surah}/{ayah}", dependencies=_rate_limit(40))
def translations(surah: int, ayah: int):
    ids = ",".join(map(str, TRANSLATIONS))
    data = _quran_api(f"verses/by_key/{surah}:{ayah}?translations={ids}")
    if not data:
        return {"translations": []}
    return {"translations": [
        {"name": TRANSLATIONS.get(t.get("resource_id"), "Translation"), "text": _strip_html(t.get("text"))}
        for t in data.get("verse", {}).get("translations", [])
    ]}

@app.get("/api/chapters", dependencies=_rate_limit(40))
def chapters():
    return {"chapters": _data_file("chapters.json")}

@app.get("/api/daily", dependencies=_rate_limit(30))
def daily(request: Request):
    """Verse of the day: one verse picked deterministically by date from the indexed Quran."""
    s = request.app.state
    if not s.quran_ready:
        return {"verse": None}
    n = s.db.execute("SELECT COUNT(*) FROM quran_metadata").fetchone()[0]
    if not n:
        return {"verse": None}
    offset = int(time.time() // 86400) % n
    row = s.db.execute(
        f"SELECT {','.join(QURAN_COLS)} FROM quran_metadata ORDER BY verse_id LIMIT 1 OFFSET ?",
        [offset],
    ).fetchone()
    return {"verse": dict(zip(QURAN_COLS, row)) if row else None}

JUZ_STARTS = [(1, 1), (2, 142), (2, 253), (3, 93), (4, 24), (4, 148), (5, 82), (6, 111), (7, 88),
              (8, 41), (9, 93), (11, 6), (12, 53), (15, 1), (17, 1), (18, 75), (21, 1), (23, 1),
              (25, 21), (27, 56), (29, 46), (33, 31), (36, 28), (39, 32), (41, 47), (46, 1),
              (51, 31), (58, 1), (67, 1), (78, 1)]

@app.get("/api/juz/{n}", dependencies=_rate_limit(30))
def juz(n: int, request: Request):
    """All verses of juz n (1-30), sliced from the indexed Quran by the standard juz boundaries."""
    if n < 1 or n > 30:
        raise HTTPException(status_code=400, detail="Juz must be 1-30")
    s = request.app.state
    if not s.quran_ready:
        return {"verses": [], "indexing": True}
    db = s.db

    def _vid(surah, ayah):
        r = db.execute("SELECT verse_id FROM quran_metadata WHERE surah=? AND ayah=?", [surah, ayah]).fetchone()
        return r[0] if r else None

    start = _vid(*JUZ_STARTS[n - 1])
    if start is None:
        return {"juz": n, "verses": []}
    end = _vid(*JUZ_STARTS[n]) if n < 30 else None
    cols = ",".join(QURAN_COLS)
    if end is None:
        rows = db.execute(f"SELECT {cols} FROM quran_metadata WHERE verse_id>=? ORDER BY verse_id", [start]).fetchall()
    else:
        rows = db.execute(f"SELECT {cols} FROM quran_metadata WHERE verse_id>=? AND verse_id<? ORDER BY verse_id", [start, end]).fetchall()
    return {"juz": n, "verses": [dict(zip(QURAN_COLS, r)) for r in rows]}

@app.get("/api/analytics/surah", dependencies=_rate_limit(30))
def surah_analytics(request: Request):
    df = request.app.state.df_verses
    sizes = df.groupby(COL_SURAH).size()
    return {
        "total_surahs": int(sizes.size),
        "total_verses": len(df),
        "average_verses_per_surah": round(len(df) / sizes.size, 1),
        "longest_surah": {"number": int(sizes.idxmax()), "verses": int(sizes.max())},
    }

@app.get("/api/analytics/frequency", dependencies=_rate_limit(30))
def word_frequency(request: Request):
    df = request.app.state.df_verses
    words = " ".join(df[COL_PLAIN]).split()
    return {
        "words": dict(Counter(words).most_common(20)),
        "total_unique_words": len(set(words)),
    }

@app.get("/api/analytics/distribution", dependencies=_rate_limit(30))
def theme_distribution(request: Request):
    en = request.app.state.df_verses[COL_EN]
    distribution = {
        theme: int(en.str.contains(rf"\b(?:{'|'.join(keywords)})", case=False).sum())
        for theme, keywords in THEMES.items()
    }
    return {"themes": distribution}

@app.get("/api/analytics/themes", dependencies=_rate_limit(30))
def theme_clusters(request: Request):
    s = request.app.state
    if "themes" not in s.cache:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        sample = s.df_verses.sample(n=min(400, len(s.df_verses)), random_state=42)
        texts = ["passage: " + e for e in sample[COL_EN].astype(str)]
        embeddings = np.asarray(s.model.encode(texts, batch_size=32), dtype=np.float32)
        labels = KMeans(n_clusters=15, random_state=42, n_init=10).fit_predict(
            embeddings
        )

        themes = {}
        for cid in np.unique(labels):
            members = sample[labels == cid]
            try:
                vec = TfidfVectorizer(max_features=10, stop_words="english").fit(
                    members[COL_EN]
                )
                keywords = list(vec.get_feature_names_out()[:5])
            except ValueError:
                keywords = ["mixed"]
            themes[int(cid)] = {"keywords": keywords, "size": len(members)}
        s.cache["themes"] = themes
    return {"themes": s.cache["themes"]}

@app.get("/api/analytics/wordcloud", dependencies=_rate_limit(30))
def wordcloud(request: Request):
    s = request.app.state
    if "wordcloud" not in s.cache:
        from wordcloud import WordCloud

        image = (
            WordCloud(
                width=800,
                height=400,
                background_color="white",
                colormap="viridis",
                max_words=100,
            )
            .generate(" ".join(s.df_verses[COL_EN]))
            .to_image()
        )
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        s.cache["wordcloud"] = (
            "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        )
    return {"wordcloud_image": s.cache["wordcloud"]}

@app.get("/api/search/surah/{surah_no}", dependencies=_rate_limit(60))
def get_surah(surah_no: int, request: Request):
    df = request.app.state.df_verses
    verses = df[df[COL_SURAH] == surah_no]
    if verses.empty:
        raise HTTPException(status_code=404, detail=f"Surah {surah_no} not found")
    return {
        "surah": surah_no,
        "total_verses": len(verses),
        "verses": [
            {"ayah": int(r[COL_AYAH]), "text": r[COL_AR], "translation": r[COL_EN]}
            for _, r in verses.iterrows()
        ],
    }

if __name__ == "__main__":
    import signal
    import socket
    import sys

    import uvicorn

    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind(("0.0.0.0", 8000))
    uvicorn.Server(uvicorn.Config(app)).run(sockets=[sock])
