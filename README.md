# Noor

AI-powered semantic search over the Quran and Hadith corpora. Multilingual (Arabic + English) embeddings with sub-second response on a single-node deployment.

نُور - _"light"_ in Arabic.

**Try it: [app.noor.pyxis3.ai](https://app.noor.pyxis3.ai)** - type a question in Arabic or English ("verses about patience in adversity", "حديث عن حقوق الجار") and get matches by meaning, not keyword. ([noor.pyxis3.ai](https://noor.pyxis3.ai) is the project landing.)

<p align="center">
  <img src="docs/screenshot-light.png" alt="Noor - search, light" width="49%">
  <img src="docs/screenshot-dark.png" alt="Noor - search, dark" width="49%">
</p>

**Grounded Q&A** - a real answer synthesised from the retrieved verses and hadith, every claim cited inline:

<p align="center"><img src="docs/screenshot-qa.png" alt="Noor - grounded Q&A with citations" width="80%"></p>

## What it does

- **Semantic search** in either Arabic or English; returns top matches across the Quran + Sahih Bukhari & Sahih Muslim
- **Reference lookup** - `2:255` opens the verse in its surah; `Bukhari 6018` finds the hadith
- **Bookmarks** - saved verses and hadith, each with a private note, listed as full cards you can play straight through
- **Sharing** - every verse and hadith has its own link (`/?quran=2:255`, `/?hadith=bukhari:6018`) whose preview in chat apps shows it as a picture, and can be copied as a link, text or image, saved as an image, or straight to WhatsApp, Telegram, Facebook, X, Threads, Bluesky, Reddit, LinkedIn, text message and email
- **Grounded Q&A (RAG)** - retrieves the most relevant verses and hadith, then an LLM writes a cited answer from _only_ those passages
- **Voice search** - speak a question; it's transcribed and run through whichever mode you're in
- **Vector store** backed by `sqlite-vec` - embeddings live in a single SQLite file, no separate DB to operate
- **TF-IDF + KMeans clustering** for topic discovery and concept maps
- **Word-cloud generation** over the corpus
- **Light & dark**, Arabic and English single-file Vue 3 frontend, FastAPI backend, nginx edge

## Stack

| Layer        | Choice                                     | Why                                                      |
| ------------ | ------------------------------------------ | -------------------------------------------------------- |
| Embeddings   | `intfloat/multilingual-e5-small` (384-dim) | Strong multilingual baseline; small enough to run on CPU |
| Vector store | `sqlite-vec`                               | Zero-ops, file-backed, deployable on any host            |
| API          | FastAPI + Pydantic v2                      | Validated requests + automatic schema                    |
| Frontend     | Vue 3, vendored in `assets/` (no bundler)  | One HTML file, fastest possible iteration                |
| Edge         | nginx                                      | Static + reverse proxy to `/api/`                        |

## Run locally

```sh
pip install -r requirements.txt
export NOOR_DATA_DIR=./data   # holds quran-dataset.csv; models and vectors.db are created here
python prepare_dataset.py     # one-time: builds quran-dataset.csv (6,236 verses)
python main.py               # API on http://localhost:8000
```

For the frontend on http://localhost:3000, run nginx with `nginx.conf` after pointing its `root` at this folder; it serves `index.html` and passes `/api/` to port 8000.

`NOOR_DATA_DIR` defaults to `/config`. The embedding model downloads into its `models/` on the first start and loads from there afterwards without contacting Hugging Face. `prepare_dataset.py` builds the Quran CSV there from [quran-json](https://github.com/risan/quran-json) (Saheeh International translation, CC-BY-SA 4.0); Hadith collections are fetched from a CDN on first run. Word counts use the [Tanzil Project](https://tanzil.net) Simple Clean text, kept verbatim with its notice in `data/quran-simple-clean.txt`.

## Architecture notes

The encoder loads at startup; the corpus is indexed in a background thread so the API serves immediately and reports progress via `/api/health`. `sklearn` (clustering) and `wordcloud` are imported lazily inside the analytics endpoints that use them, keeping their import cost off the main request path.

Indexing is idempotent: re-running skips already-indexed rows via a count-based resume, and changing the embedding model triggers a full rebuild. Storage paths are rooted at `NOOR_DATA_DIR`.

Q&A and voice are backed by two optional services, called server-side so no model keys reach the browser: a Claude-compatible gateway (`AIGW_URL`, `AIGW_KEY`, `AIGW_MODEL`) for grounded answers, and a Whisper transcription service (`STT_URL`, `STT_MODEL`) for voice. If either is unset or unreachable, only its endpoint returns 502 - the rest of the app is unaffected.

## Why

Modern Quran/Hadith study tools are mostly keyword search. I wanted a tool that answers _intent_ questions - _"verses about patience in adversity"_, _"hadith on neighbours' rights"_ - and surfaces matches by meaning, not surface form. Multilingual embeddings make this practical; `sqlite-vec` makes it deployable on a Raspberry Pi.

## Contributing

Issues, ideas, and PRs are welcome - keep PRs focused on a single concern and follow the existing conventions.

## Support & sponsors

Noor is free, open-source, and has no tracking or ads. If it's useful to you, you can support continued development - pay what you like, once or monthly:

<p align="center">
  <a href="https://donate.stripe.com/3cI6oI7Gh1PG0eV8MJ5kk00"><img src="https://img.shields.io/badge/%20Donate%20once-pay%20what%20you%20like-635bff?logo=stripe&logoColor=white" alt="Donate once via Stripe" height="30" /></a>
  &nbsp;
  <a href="https://buy.stripe.com/00wbJ2f8J51S9Pv1kh5kk01"><img src="https://img.shields.io/badge/%20Sponsor%20monthly-recurring-56c4e6?logo=stripe&logoColor=white" alt="Sponsor monthly via Stripe" height="30" /></a>
</p>

## License

[MIT](LICENSE) © 2026 Omar A.
