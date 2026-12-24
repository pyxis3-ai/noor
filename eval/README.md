# Retrieval eval

Measures search quality against a small gold set plus a self-retrieval probe.

```sh
NOOR_URL=https://app.noor.pyxis3.ai python3 eval/run.py   # or http://localhost:8000
```

- **curated** - known query → expected verse, in English (`gold.json`) and Arabic (`gold-ar.json`) (Recall@1/5/10, MRR)
- **self-retrieval** - a verse's own translation should retrieve it (sanity probe; healthy ≈ 90%+ Recall@10)

Run before and after any embedding or indexing change to prove it helped, not just changed.

## Results (e5-small; English queries search translation vectors, Arabic queries search Simple Clean Arabic vectors with word-for-word quotations first)

| set                    | Recall@1 | Recall@10 | MRR  |
| ---------------------- | -------- | --------- | ---- |
| curated English (n=18) | 67%      | 89%       | 0.74 |
| curated Arabic (n=16)  | 81%      | 88%       | 0.84 |
| self-retrieval (n=40)  | 100%     | 100%      | 1.00 |

Why each language has its own vector: on the same sets, one vector per verse built from Arabic and English together reached 61% (English) and 31% (Arabic) Recall@10, and Uthmani-script Arabic vectors reached 19% on Arabic queries against 56% for Simple Clean ones. Similarity scores cannot filter irrelevant results: nonsense queries score 0.78-0.87 and genuine ones from 0.83, so every result is returned ranked.
