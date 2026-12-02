"""Classifier output contracts without loading an optional Transformer model."""
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pandas as pd


def _load_classifier(monkeypatch, *, with_torch: bool = True):
    """Load classifier.py with tiny ML stubs or completely absent ML packages."""
    if with_torch:
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.device = lambda value: value

        def no_grad():
            def decorate(function):
                return function
            return decorate

        torch.no_grad = no_grad
        transformers = types.ModuleType("transformers")
        transformers.AutoModelForSequenceClassification = object
        transformers.AutoTokenizer = object
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "transformers", transformers)
    else:
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setitem(sys.modules, "transformers", None)

    logger = types.ModuleType("utils.logger")
    logger.setup_logger = lambda *_args: logging.getLogger("classifier-contract")
    utils = types.ModuleType("utils")
    utils.logger = logger
    monkeypatch.setitem(sys.modules, "utils", utils)
    monkeypatch.setitem(sys.modules, "utils.logger", logger)

    path = Path(__file__).resolve().parents[1] / "src" / "algorithms" / "classifier.py"
    spec = importlib.util.spec_from_file_location(f"classifier_contract_fixture_{with_torch}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batch_classifier_normalizes_object_confidence_without_future_warning(monkeypatch):
    module = _load_classifier(monkeypatch)
    classifier = module.ContentClassifier.__new__(module.ContentClassifier)
    classifier.CATEGORY_OTHER = "Other"

    def prepared(frame):
        result = frame.copy()
        result["category"] = ["News", "Other", "Other"]
        result["confidence"] = ["0.7", None, "invalid"]
        return result

    classifier._batch_predict_by_rules_vectorized = prepared
    result = classifier.batch_predict(pd.DataFrame({"title": ["a", "b", "c"]}))

    assert result["confidence"].dtype.kind == "f"
    assert result["confidence"].tolist() == [0.7, 0.0, 0.0]


def test_classifier_runs_rule_path_when_torch_and_transformers_are_absent(monkeypatch):
    module = _load_classifier(monkeypatch, with_torch=False)
    assert module.TRANSFORMERS_AVAILABLE is False
    classifier = module.ContentClassifier()
    assert classifier.device == "cpu"
    assert classifier.load_model("nonexistent-model-dir") is False

    df = pd.DataFrame({
        "title": [
            "小红书穿搭合集",  # URL is bilibili -> Entertainment wins over Social in title
            "OpenJDK 21 GC 调优指南",  # "jdk" must not falsely match short "jd" Shopping token
            "京东自营数码旗舰店",
            "收件箱 - 工作邮件",
            "未知独立博客随笔",
        ],
        "url": [
            "https://www.bilibili.com/video/BV1xx411c7mD",
            "https://openjdk.org/projects/jdk/21/",
            "https://item.jd.com/10001234.html",
            "https://mail.google.com/mail/u/0/",
            "https://example.invalid/post/ajda-notes",
        ],
        "analysis_text": [
            "视频简介",
            "编译器与虚拟机文档",
            "商品详情",
            "邮件正文",
            "这是一篇关于 Python 算法练习的详细笔记",
        ],
    })
    batch = classifier.batch_predict(df)
    expected = ["Entertainment", "Learning", "Shopping", "Tools", "Learning"]
    assert batch["category"].tolist() == expected

    # Single-item rule prediction must match batch prediction row for row.
    single = [
        classifier.predict_by_rules(row["title"], row["url"], row["analysis_text"]) or "Other"
        for _, row in df.iterrows()
    ]
    assert single == expected
