# Information Diet Manager — Retrieval, Classification & 10k-Scale Benchmarks

> All metrics in this document are deterministic, reproducible locally without network access or personal browsing data, and verified in CI via [`scripts/tests/test_benchmarks.py`](../scripts/tests/test_benchmarks.py).
>
> Reproduce full 10,000-item / 40,000-visit report:
> ```powershell
> .\.venv\Scripts\python.exe scripts/run_benchmarks.py --scale 10000 --iterations 50
> ```

---

## 1. Golden Bilingual Retrieval Evaluation (`48` Docs / `24` Queries)

Evaluated over a balanced 48-document bilingual (`ZH` / `EN`) corpus spanning all 7 canonical categories (systems engineering, cinema & film aesthetics, specialty coffee & culinary science, cognitive psychology, circadian health, architecture, outdoor hiking, macroeconomics, hardware reviews, productivity workflows, and boundary edge cases), queried with **12 strict cross-script `ZH ↔ EN` queries** (zero shared surface tokens) and **12 monolingual/synonym queries**.

| Retrieval Engine | `Recall@5` | `Recall@10` | `MRR@10` | `Cross-Lingual Recall@5` (`ZH ↔ EN`) | `Monolingual Recall@5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fts`** (SQLite FTS5 BM25 `fts_lexical` + `fts_trigram`) | `0.5417` | `0.5417` | `0.5104` | `0.0833` | `1.0000` |
| **`chargram-v1`** (Legacy 128-D hashed chargram cosine) | `0.5417` | `0.6250` | `0.4997` | `0.0833` | `1.0000` |
| **`semantic`** (`hybrid-concept-v2` 256-D: 64 bilingual concepts + 192 lexical projections) | **`1.0000`** | **`1.0000`** | **`0.9583`** | **`1.0000`** | **`1.0000`** |
| **`hybrid`** (Calibrated RRF: `FTS5 BM25` + `256-D Vector`) | **`1.0000`** | **`1.0000`** | **`0.8646`** | **`1.0000`** | **`1.0000`** |

### Architectural Takeaways
- **Why `hybrid-concept-v2` (256-D) solves cold-start cross-lingual recall**: Pure lexical FTS5 (`8.33%`) and character n-gram hashing (`8.33%`) fail when a user searches in Chinese (`"电影长镜头蒙太奇与配乐声学设计"` or `"大模型量化与端侧低延迟推理"`) for an English essay (`"Auteur Cinematography..."` or `"INT8 Quantization..."`), or vice versa. Projecting 64 curated bilingual (`ZH ↔ EN`) concept dimensions (`dims 0..63`, scaled `0.60`) orthogonally alongside 192 sublinear-TF word/CJK-bigram projections (`dims 64..255`, scaled `0.80`) delivers out-of-the-box cross-lingual recall with zero model download.
- **Calibrated RRF Fusion (`src/hyh/search_engine.py`)**: Standard unweighted RRF gives equal rank-1 credit to weak single-token `OR` lexical matches and strong semantic matches. Attenuating partial `OR`-only FTS hits (`0.65x`) relative to exact `AND` lexical matches (`1.08x`) and high-confidence semantic matches (`1.05x`) prevents incidental stopword/bigram overlap from displacing cross-lingual hits.

---

## 2. Zero-Download 7-Category Classification & Sentiment (`48` Docs, Blind Channel)

Evaluated with `channel="unknown"` (preventing ingestion channel metadata from leaking ground-truth labels) across 42 canonical documents + 6 intentionally ambiguous real-world boundary cases (e.g., domain-agnostic newsletters, enthusiast forum threads without ecommerce URLs, GitHub maintainer burnout discussions, and mixed-praise ironic film criticism).

### 7-Category Classification (`Accuracy = 89.58%`, `Macro-F1 = 0.8999`)

| Category | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Learning` | `0.8571` | `0.8571` | `0.8571` | 7 |
| `Entertainment` | `1.0000` | `1.0000` | `1.0000` | 7 |
| `News` | `1.0000` | `0.8571` | `0.9231` | 7 |
| `Social` | `1.0000` | `0.8571` | `0.9231` | 7 |
| `Shopping` | `1.0000` | `0.8571` | `0.9231` | 7 |
| `Tools` | `1.0000` | `0.8571` | `0.9231` | 7 |
| `Other` | `0.6000` | `1.0000` | `0.7500` | 6 |
| **Overall (`Macro`)** | — | — | **`0.8999`** | **48** |

### Bilingual Sentiment Polarity (`Accuracy = 93.75%`, `Macro-F1 = 0.9351`)

| Polarity | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Positive` | `1.0000` | `0.8667` | `0.9286` | 15 |
| `Neutral` | `0.8929` | `1.0000` | `0.9434` | 25 |
| `Negative` | `1.0000` | `0.8750` | `0.9333` | 8 |
| **Overall (`Macro`)** | — | — | **`0.9351`** | **48** |

### Known Failure Modes & Layered Defense
1. **Conservative `Other` fallback (`Precision = 0.60` on `Other`)**: Domain-agnostic essays without explicit category markers (e.g., an independent shipping memo or minimalist shell dotfile note) conservatively fall back to `Other` rather than guessing false categories.
2. **URL-vs-Intent conflict**: A social burnout discussion hosted on `github.com/.../discussions` matches the `github.com -> Learning` rule before body inspection.
3. **Closed-loop resolution**:
   - **Priority 0 Human Taste Curation (`POST /curation/item`)**: 1-click inline category calibration in `RecordsDrawer` overrides rule/model predictions across `/dashboard/visualization`, 256-D Constellation, and `GET /export/lsj/training?label_field=curated` gold training exports.
   - **Tier 1 Local ONNX / Optional Ollama Nutritionist Sidecar**: Drops in quantized sequence classifiers (`<db_dir>/models/classifier/`) or local LLM nutrition analysis without changing API contracts.

---

## 3. Scale & Latency Benchmark (`10,000` Items / `40,000` Attention Visits)

Measured on Windows 11 (`Windows-11-10.0.26300-SP0`, CPython `3.12.5` AMD64, SQLite WAL mode + disposable `.fts5` sidecar + warm float32 `10,000 × 256` vector cache, `50` diverse bilingual query iterations):

### Throughput & Resource Footprint
- **Bulk Archive Write (`10,000` items + `10,000` 256-D vectors + `40,000` visits)**: `379.1 ms` (`26,380 items/s`)
- **Cold FTS5 Sidecar Index Build (`fts_lexical` + `fts_trigram`)**: `1,469.9 ms` (one-time build; subsequent single-item deletes use `O(1)` surgical eviction without full rebuild)
- **7-Day Cognitive Metabolism + 120-Node Constellation Projection**: `96.7 ms`
- **Total Disk Footprint (`.sqlite3` + `.fts5` sidecar)**: `52.52 MiB`
- **Warm Vector Cache RSS Delta**: `+63.28 MiB` (`94.06 MiB` baseline → `157.34 MiB` warm)

### Steady-State Query Latency (`ms`)

| Operation (`10,000` items / `40,000` visits) | `P50` | `P95` | `P99` |
| :--- | :---: | :---: | :---: |
| **Keyset Cursor Page (`50` items + `page_visits` aggregate join)** | **`0.10 ms`** | **`0.11 ms`** | **`0.18 ms`** |
| **FTS5 BM25 Lexical Search (`mode=fts`, top-20)** | **`2.06 ms`** | **`2.72 ms`** | **`2.76 ms`** |
| **256-D Semantic Vector Search (`mode=semantic`, top-20)** | **`1.77 ms`** | **`2.13 ms`** | **`2.20 ms`** |
| **Calibrated Hybrid RRF Search (`mode=hybrid`, top-20)** | **`3.61 ms`** | **`4.32 ms`** | **`4.45 ms`** |
