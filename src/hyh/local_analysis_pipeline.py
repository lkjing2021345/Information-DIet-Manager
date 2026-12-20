"""Zero-heavy-dependency local experimental analysis pipeline (ONNX + Rule/Lexicon).

Used automatically when legacy optional packages (``jieba`` / ``scikit-learn`` /
``cntext``) are absent from the minimal runtime environment, while preserving:
1. First-class ONNX Runtime classification & sentiment inference when local
   ``.onnx`` models are configured or placed in ``<db_dir>/models/``;
2. Exact rule-priority compatibility with ``default_classify_rules.json``;
3. Explicit ``experimental=True`` labeling and truthful missing-data semantics;
4. Strict failure propagation when an explicitly configured model path cannot load.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

from .ingestion_parsers import _embedding_input_text
from .local_inference import (
    OnnxSequenceClassifier,
    _default_models_root,
    embed_texts,
    resolve_onnx_file,
)
from .taste_curation import get_curated_category_map

try:
    import pandas as _pd  # type: ignore
except ImportError:
    _pd = None

_SHORT_ASCII_TOKEN_RE = re.compile(r"^[a-z0-9]{1,4}$")
_WORD_SPLIT_RE = re.compile(r"[a-z]+|[\u4e00-\u9fff]")

_CHANNEL_CATEGORY_FALLBACK = {
    "edu": "Learning",
    "learning": "Learning",
    "学习": "Learning",
    "ent": "Entertainment",
    "entertainment": "Entertainment",
    "娱乐": "Entertainment",
    "news": "News",
    "新闻": "News",
    "soc": "Social",
    "social": "Social",
    "社交": "Social",
    "shopping": "Shopping",
    "tools": "Tools",
}

_POS_TERMS = (
    "突破", "优化", "提升", "高效", "严谨", "可靠", "清晰", "深入", "创新", "成功",
    "优秀", "出色", "完善", "稳定", "流畅", "精准", "治愈", "干货", "推荐", "受益",
    "开源", "安全", "提速", "实用", "精读", "解决", "进步", "高质量", "喜悦", "认可",
    "breakthrough", "improved", "efficient", "reliable", "robust", "clear", "innovative",
    "excellent", "accurate", "helpful", "solved", "fast", "clean", "secure", "effective",
    "success", "great", " insightful", "recommended", "optimal",
)
_NEG_TERMS = (
    "焦虑", "崩溃", "愤怒", "谣言", "震惊", "骂战", "骗局", "灾难", "恶化", "暴跌",
    "失败", "漏洞", "故障", "瘫痪", "泄露", "违规", "槽点", "垃圾", "坑人", "窒息",
    "绝望", "恐慌", "低俗", "标题党", "翻车", "烂尾", "维权", "虚假", "毒性", "疲劳",
    "crisis", "outage", "vulnerability", "crash", "leak", "fraud", "scam", "toxic",
    "anxiety", "outrage", "panic", "failure", "broken", "harmful", "worst", "angry",
    "disaster", "corrupt", "misleading", "fatal",
)
_NEGATIONS = ("不", "没", "未", "无", "并非", "毫无", "not ", "never ", "no ", "without ")

_COMPILED_DEFAULT_RULES: Optional[List[Tuple[str, Pattern[str]]]] = None


def _keyword_regex_fragment(keyword: str) -> str:
    lowered = keyword.strip().lower()
    if not lowered:
        return ""
    escaped = re.escape(lowered)
    if _SHORT_ASCII_TOKEN_RE.fullmatch(lowered):
        return rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return escaped


def _load_compiled_default_rules() -> List[Tuple[str, Pattern[str]]]:
    global _COMPILED_DEFAULT_RULES
    if _COMPILED_DEFAULT_RULES is not None:
        return _COMPILED_DEFAULT_RULES

    rules_path = (
        Path(__file__).resolve().parents[1]
        / "lsj"
        / "src"
        / "algorithms"
        / "rules"
        / "default_classify_rules.json"
    )
    ordered_keys = ("Social", "Learning", "Shopping", "Entertainment", "News", "Tools", "Other")
    compiled: List[Tuple[str, Pattern[str]]] = []
    if rules_path.is_file():
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
        for cat in ordered_keys:
            kws = raw.get(cat) or []
            frags = [_keyword_regex_fragment(str(k)) for k in kws if k and str(k).strip()]
            frags = [f for f in frags if f]
            if frags:
                compiled.append((cat, re.compile("|".join(frags), re.IGNORECASE)))
    _COMPILED_DEFAULT_RULES = compiled
    return compiled


def _classify_by_rules(url: str, title: str, body: str) -> Optional[str]:
    rules = _load_compiled_default_rules()
    for field_val in (url.lower(), title.lower(), body.lower()):
        if not field_val:
            continue
        for category, pattern in rules:
            if pattern.search(field_val):
                return category
    return None


def _score_bilingual_sentiment(text: str) -> Tuple[Optional[str], Optional[float], bool]:
    cleaned = (text or "").strip()
    if not cleaned:
        return (None, None, False)
    lowered = cleaned.lower()
    pos_score = 0.0
    neg_score = 0.0

    for term in _POS_TERMS:
        idx = lowered.find(term)
        while idx != -1:
            prefix = lowered[max(0, idx - 6) : idx]
            inverted = any(neg in prefix for neg in _NEGATIONS)
            if inverted:
                neg_score += 1.0
            else:
                pos_score += 1.0
            idx = lowered.find(term, idx + len(term))

    for term in _NEG_TERMS:
        idx = lowered.find(term)
        while idx != -1:
            prefix = lowered[max(0, idx - 6) : idx]
            inverted = any(neg in prefix for neg in _NEGATIONS)
            if inverted:
                pos_score += 0.7
            else:
                neg_score += 1.0
            idx = lowered.find(term, idx + len(term))

    total = pos_score + neg_score
    if total == 0.0:
        return ("Neutral", 0.0, True)
    polarity = round(max(-1.0, min(1.0, (pos_score - neg_score) / (total + 1.0))), 6)
    if polarity > 0.12:
        return ("Positive", polarity, True)
    if polarity < -0.12:
        return ("Negative", polarity, True)
    return ("Neutral", polarity, True)


class _ColumnView:
    """Minimal pandas.Series stand-in when running in minimal runtime without pandas."""

    def __init__(self, values: List[Any]):
        self._values = values

    def tolist(self) -> List[Any]:
        return list(self._values)

    def fillna(self, default: Any) -> "_ColumnView":
        return _ColumnView([default if v is None else v for v in self._values])

    def astype(self, tp: Any) -> "_ColumnView":
        return _ColumnView([tp(v) for v in self._values])

    def value_counts(self) -> "_CountsView":
        return _CountsView(Counter(self._values))


class _CountsView:
    def __init__(self, counts: Counter[Any]):
        self._counts = dict(counts)

    def to_dict(self) -> Dict[Any, int]:
        return dict(self._counts)


class _LightweightFrame:
    """Zero-dependency DataFrame adapter satisfying _run_lsj_pipeline & visualization_metrics."""

    def __init__(self, records: List[Dict[str, Any]]):
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, key: str) -> _ColumnView:
        return _ColumnView([r.get(key) for r in self._records])

    def to_dict(self, orient: str = "records") -> Any:
        if orient != "records":
            raise ValueError("Only orient='records' is supported")
        return [dict(r) for r in self._records]


class _LocalReportWrapper:
    def __init__(self, payload: Dict[str, Any]):
        self._payload = payload

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._payload)


class _LocalDietEvaluator:
    """Deterministic experimental diet quality evaluator without scipy/sklearn/cntext."""

    def __init__(self, *, classifier_engine: str, sentiment_engine: str, embedding_model: str):
        self.classifier_engine = classifier_engine
        self.sentiment_engine = sentiment_engine
        self.embedding_model = embedding_model

    def _compute(self, frame: Any) -> Dict[str, Any]:
        records = frame.to_dict("records")
        n = len(records)
        cat_counts = Counter(str(r.get("category") or "Other") for r in records)
        entropy = 0.0
        if n > 0 and len(cat_counts) > 1:
            for cnt in cat_counts.values():
                p = cnt / n
                if p > 0:
                    entropy -= p * math.log2(p)
            max_ent = math.log2(7.0)
            cat_div = round(min(1.0, entropy / max_ent), 4)
        else:
            cat_div = 0.0

        sims = [
            float(r["similarity"])
            for idx, r in enumerate(records)
            if idx > 0 and r.get("similarity_valid") is True and isinstance(r.get("similarity"), (int, float))
        ]
        avg_sim = round(math.fsum(sims) / len(sims), 4) if sims else 0.0
        dup_ratio = round(sum(1 for s in sims if s >= 0.85) / len(sims), 4) if sims else 0.0
        content_div = round(max(0.0, min(1.0, 1.0 - avg_sim)), 4)

        valid_sents = [r for r in records if r.get("sentiment_valid") is True and r.get("sentiment")]
        if not valid_sents:
            raise ValueError("Incomplete valid sentiment measurements")
        neg_cnt = sum(1 for r in valid_sents if str(r["sentiment"]).lower() == "negative")
        pos_cnt = sum(1 for r in valid_sents if str(r["sentiment"]).lower() == "positive")
        neu_cnt = len(valid_sents) - neg_cnt - pos_cnt
        neg_ratio = round(neg_cnt / len(valid_sents), 4)
        sent_health = round(max(0.0, min(1.0, 1.0 - neg_ratio * 0.8)), 4)

        learn_tools = (cat_counts.get("Learning", 0) + cat_counts.get("Tools", 0) + cat_counts.get("News", 0)) / max(1, n)
        quality_score = round(min(1.0, 0.45 + 0.55 * learn_tools), 4)
        overall_score = round(
            100.0 * (0.30 * ((cat_div + content_div) / 2.0) + 0.30 * sent_health + 0.40 * quality_score),
            2,
        )
        level = (
            "优秀" if overall_score >= 85
            else ("良好" if overall_score >= 70 else ("一般" if overall_score >= 55 else "警告"))
        )
        return {
            "overall_score": overall_score,
            "health_level": level,
            "engine": {
                "classifier": self.classifier_engine,
                "sentiment": self.sentiment_engine,
                "embedding": self.embedding_model,
                "experimental": True,
            },
            "diversity": {
                "category_diversity_score": cat_div,
                "category_entropy": round(entropy, 4),
                "content_diversity_score": content_div,
                "avg_similarity": avg_sim,
                "duplicate_ratio": dup_ratio,
            },
            "sentiment": {
                "sentiment_health_score": sent_health,
                "positive_count": pos_cnt,
                "neutral_count": neu_cnt,
                "negative_count": neg_cnt,
                "negative_ratio": neg_ratio,
            },
            "content_quality": {
                "content_quality_score": quality_score,
                "category_distribution": dict(cat_counts),
            },
        }

    def quick_evaluate(self, frame: Any) -> Dict[str, Any]:
        summary = self._compute(frame)
        return {
            "overall_score": summary["overall_score"],
            "health_level": summary["health_level"],
            "engine": summary["engine"],
        }

    def evaluate(self, frame: Any, detailed: bool = False) -> _LocalReportWrapper:
        return _LocalReportWrapper(self._compute(frame))


def _load_optional_onnx_classifier(
    env_var: str, default_subdir: str, default_labels: Dict[int, str], db_path: Path
) -> Optional[OnnxSequenceClassifier]:
    explicit = (os.environ.get(env_var) or "").strip()
    if explicit:
        target = Path(explicit).expanduser()
        if resolve_onnx_file(target) is None:
            raise RuntimeError(f"Configured {default_subdir} model could not be loaded")
        return OnnxSequenceClassifier(target, default_id2label=default_labels)

    candidate = _default_models_root(db_path) / default_subdir
    if resolve_onnx_file(candidate) is not None:
        try:
            return OnnxSequenceClassifier(candidate, default_id2label=default_labels)
        except Exception:
            return None
    return None


_CANONICAL_CATEGORY_KEYS = {
    "news": "news",
    "entertainment": "entertainment",
    "learning": "learning",
    "social": "social",
    "shopping": "shopping",
    "tools": "tools",
    "other": "other",
    "ent": "entertainment",
    "edu": "learning",
    "soc": "social",
}


def classify_items_categories(rows: Sequence[Dict[str, Any]], *, db_path: Path) -> List[str]:
    """Classify item rows into the 7 canonical lowercase dashboard category keys."""
    if not rows:
        return []
    try:
        cls_onnx = _load_optional_onnx_classifier(
            "IDM_CLASSIFIER_MODEL_PATH",
            "classifier",
            {
                0: "News",
                1: "Entertainment",
                2: "Learning",
                3: "Social",
                4: "Shopping",
                5: "Tools",
                6: "Other",
            },
            db_path,
        )
    except Exception:
        cls_onnx = None

    curated_cats = get_curated_category_map(
        db_path,
        [int(r["id"]) for r in rows if r.get("id") is not None],
    )
    results: List[str] = []
    unmatched_indices: List[int] = []
    unmatched_inputs: List[str] = []

    for idx, r in enumerate(rows):
        row_id = int(r["id"]) if r.get("id") is not None else -1
        if row_id in curated_cats:
            results.append(_CANONICAL_CATEGORY_KEYS.get(curated_cats[row_id].lower(), "other"))
            continue
        title = str(r.get("title") or "")
        raw_text = r.get("text")
        text = str(raw_text) if raw_text is not None else title
        analysis_text = text if text.strip() else title
        url = str(r.get("url") or "")
        channel = str(r.get("channel") or "other")

        rule_cat = _classify_by_rules(url, title, analysis_text)
        if rule_cat is None and cls_onnx is not None:
            unmatched_indices.append(idx)
            unmatched_inputs.append(
                f"标题: {title.strip()} [SEP] URL: {url.strip()}" if url.strip() else title.strip()
            )
        fallback_cat = rule_cat or _CHANNEL_CATEGORY_FALLBACK.get(channel.strip().lower(), "Other")
        results.append(_CANONICAL_CATEGORY_KEYS.get(fallback_cat.strip().lower(), "other"))

    if cls_onnx is not None and unmatched_indices:
        try:
            preds = cls_onnx.predict_batch(unmatched_inputs)
            for row_idx, (pred_label, _pred_conf, _dist) in zip(unmatched_indices, preds):
                results[row_idx] = _CANONICAL_CATEGORY_KEYS.get(
                    str(pred_label or "").strip().lower(), "other"
                )
        except Exception:
            pass

    return results


def execute_local_lightweight_pipeline(
    rows: Sequence[Dict[str, Any]], *, db_path: Path
) -> Dict[str, Any]:
    """Run ONNX-enabled or zero-dependency experimental pipeline over ordered item rows."""
    if not rows:
        return {"ok": True, "input_count": 0}

    cls_onnx = _load_optional_onnx_classifier(
        "IDM_CLASSIFIER_MODEL_PATH",
        "classifier",
        {
            0: "News",
            1: "Entertainment",
            2: "Learning",
            3: "Social",
            4: "Shopping",
            5: "Tools",
            6: "Other",
        },
        db_path,
    )
    sent_onnx = _load_optional_onnx_classifier(
        "IDM_SENTIMENT_MODEL_PATH",
        "sentiment",
        {0: "Negative", 1: "Neutral", 2: "Positive"},
        db_path,
    )

    curated_cats = get_curated_category_map(
        db_path,
        [int(r["id"]) for r in rows if r.get("id") is not None],
    )
    prepared: List[Dict[str, Any]] = []
    unmatched_indices: List[int] = []
    unmatched_inputs: List[str] = []
    analysis_texts: List[str] = []
    embed_inputs: List[str] = []

    for idx, r in enumerate(rows):
        row_id = int(r["id"]) if r.get("id") is not None else -1
        human_cat = curated_cats.get(row_id)
        title = str(r.get("title") or "")
        raw_text = r.get("text")
        text = str(raw_text) if raw_text is not None else title
        analysis_text = text if text.strip() else title
        url = str(r.get("url") or "")
        channel = str(r.get("channel") or "unknown")

        rule_cat = human_cat or _classify_by_rules(url, title, analysis_text)
        if rule_cat is None and cls_onnx is not None:
            unmatched_indices.append(idx)
            unmatched_inputs.append(f"标题: {title.strip()} [SEP] URL: {url.strip()}" if url.strip() else title.strip())

        fallback_cat = rule_cat or _CHANNEL_CATEGORY_FALLBACK.get(channel.strip().lower(), "Other")
        analysis_texts.append(analysis_text)
        embed_inputs.append(_embedding_input_text(title, analysis_text))
        prepared.append({
            "id": r["id"],
            "ts": r["ts"],
            "title": title,
            "url": url,
            "channel": channel,
            "analysis_text": analysis_text,
            "category": fallback_cat,
            "confidence": 1.0 if rule_cat else 0.6,
        })

    if cls_onnx is not None and unmatched_indices:
        canonical_map = {
            "news": "News",
            "entertainment": "Entertainment",
            "learning": "Learning",
            "social": "Social",
            "shopping": "Shopping",
            "tools": "Tools",
            "other": "Other",
            "ent": "Entertainment",
            "edu": "Learning",
            "soc": "Social",
        }
        preds = cls_onnx.predict_batch(unmatched_inputs)
        for row_idx, (pred_label, pred_conf, _dist) in zip(unmatched_indices, preds):
            norm_cat = canonical_map.get(str(pred_label or "").strip().lower(), str(pred_label or "Other"))
            prepared[row_idx]["category"] = norm_cat
            prepared[row_idx]["confidence"] = float(pred_conf)

    if sent_onnx is not None:
        non_empty_indices = [i for i, t in enumerate(analysis_texts) if t.strip()]
        non_empty_texts = [analysis_texts[i] for i in non_empty_indices]
        sent_preds = sent_onnx.predict_batch(non_empty_texts) if non_empty_texts else []
        by_idx = dict(zip(non_empty_indices, sent_preds))
        for i in range(len(prepared)):
            if i not in by_idx:
                prepared[i]["sentiment"] = None
                prepared[i]["polarity"] = None
                prepared[i]["sentiment_valid"] = False
            else:
                lbl, _conf, dist = by_idx[i]
                norm_lbl = str(lbl).strip().capitalize()
                if norm_lbl not in {"Positive", "Neutral", "Negative"}:
                    norm_lbl = "Neutral"
                p_pos = float(dist.get("Positive", dist.get("positive", 0.0)))
                p_neg = float(dist.get("Negative", dist.get("negative", 0.0)))
                prepared[i]["sentiment"] = norm_lbl
                prepared[i]["polarity"] = round(max(-1.0, min(1.0, p_pos - p_neg)), 6)
                prepared[i]["sentiment_valid"] = True
    else:
        for i, txt in enumerate(analysis_texts):
            lbl, pol, is_valid = _score_bilingual_sentiment(txt)
            prepared[i]["sentiment"] = lbl
            prepared[i]["polarity"] = pol
            prepared[i]["sentiment_valid"] = is_valid

    vectors, embed_model_id, _dim = embed_texts(embed_inputs, db_path=db_path)
    for i in range(len(prepared)):
        if i == 0:
            prepared[i]["similarity"] = 0.0
            prepared[i]["similarity_valid"] = False
            continue
        prev_vec = vectors[i - 1]
        curr_vec = vectors[i]
        prev_has_norm = any(v != 0.0 for v in prev_vec)
        curr_has_norm = any(v != 0.0 for v in curr_vec)
        if not prev_has_norm or not curr_has_norm:
            prepared[i]["similarity"] = None
            prepared[i]["similarity_valid"] = False
        else:
            dot = math.fsum(a * b for a, b in zip(prev_vec, curr_vec))
            prepared[i]["similarity"] = round(max(0.0, min(1.0, dot)), 6)
            prepared[i]["similarity_valid"] = True

    frame = _pd.DataFrame(prepared) if _pd is not None else _LightweightFrame(prepared)
    evaluator = _LocalDietEvaluator(
        classifier_engine="onnxruntime" if cls_onnx is not None else "rules-domain-v2",
        sentiment_engine="onnxruntime" if sent_onnx is not None else "bilingual-lexicon-v2",
        embedding_model=embed_model_id,
    )
    return {
        "ok": True,
        "input_count": int(len(prepared)),
        "evaluator": evaluator,
        "df3": frame,
    }
