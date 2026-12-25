# Retrieval eval

Measures search quality against a small gold set plus a self-retrieval probe.

```sh
NOOR_URL=https://noor.pyxis3.ai python3 eval/run.py   # or http://localhost:8000
```

- **curated** - known query → expected verse (`gold.json`, `gold-ar.json`) or hadith (`gold-hadith.json`, `gold-hadith-ar.json`), in English and Arabic (Recall@1/5/10, MRR)
- **self-retrieval** - a verse's own translation should retrieve it (sanity probe; healthy ≈ 90%+ Recall@10)

Run before and after any embedding or indexing change to prove it helped, not just changed.

## Results (e5-small)

| set                    | Recall@1 | Recall@10 | MRR  | by meaning alone, Recall@10 |
| ---------------------- | -------- | --------- | ---- | --------------------------- |
| Quran, English (n=18)  | 89%      | 100%      | 0.91 | 89%                         |
| Quran, Arabic (n=27)   | 74%      | 93%       | 0.79 | 59%                         |
| hadith, English (n=20) | 85%      | 100%      | 0.91 | 85%                         |
| hadith, Arabic (n=20)  | 80%      | 90%       | 0.83 | 30%                         |
| self-retrieval (n=40)  | 98%      | 100%      | 0.99 | 100%                        |

How a search ranks: a keyword (BM25) ranking and an embedding ranking are merged by reciprocal rank, the embedding one weighing 0.5 for English and 0.2 for Arabic. Arabic words are compared without diacritics, attached prefixes and endings; a final ة is kept, since without it الصدق (truthfulness) also matches الصدقة (charity). In Arabic hadith the quoted words count more than the chain of narrators. A word-for-word Quran quotation in Arabic comes first.

What still misses are Arabic topic names whose words the text never uses, such as الوضوء (ablution) for 5:6, which describes it without naming it.

Each language of the Quran has its own vector: one vector per verse built from Arabic and English together, or from Uthmani script, retrieved worse. Hadith vectors are English. Similarity scores cannot filter irrelevant results: nonsense queries score 0.78-0.87 and genuine ones from 0.83, so every result is returned ranked.
