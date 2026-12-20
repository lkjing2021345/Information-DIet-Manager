"""Export & INT8-quantize HuggingFace models to local ONNX Runtime bundles,
plus pure-stdlib ONNX IR v8 builders for deterministic offline verification.

Usage (when torch + transformers + onnxruntime are installed in an offline-export venv):
  python scripts/export_onnx_models.py --task embedding --model-id BAAI/bge-small-zh-v1.5 --output-dir models/embedding --quantize-int8
  python scripts/export_onnx_models.py --task classifier --model-id ./trained_classifier --output-dir models/classifier --quantize-int8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Pure-stdlib ONNX IR v8 (opset 13) Protobuf wire builders (zero external deps)
# ---------------------------------------------------------------------------

def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _tag(field_num: int, wire_type: int) -> bytes:
    return _varint((field_num << 3) | wire_type)


def _pb_int(field_num: int, value: int) -> bytes:
    return _tag(field_num, 0) + _varint(value)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _tag(field_num, 2) + _varint(len(data)) + data


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _onnx_shape(dims: Sequence[int | str]) -> bytes:
    parts = bytearray()
    for d in dims:
        if isinstance(d, str):
            dim_msg = _pb_str(2, d)
        else:
            dim_msg = _pb_int(1, int(d))
        parts.extend(_pb_bytes(1, dim_msg))
    return bytes(parts)


def _onnx_value_info(name: str, elem_type: int, dims: Sequence[int | str]) -> bytes:
    tensor_type = _pb_int(1, elem_type) + _pb_bytes(2, _onnx_shape(dims))
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _onnx_tensor_float(name: str, dims: Sequence[int], values: Sequence[float]) -> bytes:
    parts = bytearray()
    for d in dims:
        parts.extend(_pb_int(1, int(d)))
    parts.extend(_pb_int(2, 1))  # TensorProto.FLOAT = 1
    parts.extend(_pb_str(8, name))
    raw = struct.pack(f"<{len(values)}f", *values)
    parts.extend(_pb_bytes(9, raw))
    return bytes(parts)


def _onnx_attr_int(name: str, value: int) -> bytes:
    # AttributeProto.INT = 2 (field 20)
    return _pb_str(1, name) + _pb_int(3, value) + _pb_int(20, 2)


def _onnx_attr_ints(name: str, values: Sequence[int]) -> bytes:
    # AttributeProto.INTS = 7 (field 20)
    parts = bytearray(_pb_str(1, name))
    for v in values:
        parts.extend(_pb_int(8, int(v)))
    parts.extend(_pb_int(20, 7))
    return bytes(parts)


def _onnx_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    *,
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    parts = bytearray()
    for inp in inputs:
        parts.extend(_pb_str(1, inp))
    for out in outputs:
        parts.extend(_pb_str(2, out))
    parts.extend(_pb_str(3, name))
    parts.extend(_pb_str(4, op_type))
    for attr in attrs:
        parts.extend(_pb_bytes(5, attr))
    return bytes(parts)


def _onnx_model(graph_bytes: bytes, *, opset: int = 13) -> bytes:
    opset_proto = _pb_str(1, "") + _pb_int(2, opset)
    return (
        _pb_int(1, 8)  # ir_version = 8
        + _pb_str(2, "idm-onnx-exporter")
        + _pb_bytes(7, graph_bytes)
        + _pb_bytes(8, opset_proto)
    )


def write_synthetic_onnx_embedder_bundle(
    output_dir: Path,
    *,
    vocab_tokens: Optional[Sequence[str]] = None,
    dim: int = 64,
    quantized_name: bool = True,
) -> Path:
    """Emit a spec-valid ONNX IR v8 Gather embedding bundle for real ORT verification."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_vocab = list(
        vocab_tokens
        or [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]",
            "rust", "tokio", "async", "llm", "transformer", "onnx", "sqlite", "fts5",
            "大", "模", "型", "推", "理", "量", "化", "注", "意", "力", "检", "索",
            "游", "戏", "音", "乐", "电", "影", "新", "闻", "购", "物", "工", "具",
        ]
    )
    vocab_size = len(base_vocab)

    # Orthogonal-like structured token embeddings so related tokens align semantically
    weights: List[float] = []
    for tok_idx, tok in enumerate(base_vocab):
        row = [0.0] * dim
        if tok not in {"[PAD]", "[CLS]", "[SEP]"}:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
            # Cluster AI/systems tokens onto dims 0..7 for semantic similarity tests
            if tok in {"llm", "transformer", "onnx", "大", "模", "型", "推", "理", "量", "化", "注", "意", "力"}:
                row[0] = 0.85
                row[1] = 0.45
            elif tok in {"rust", "tokio", "async", "sqlite", "fts5", "检", "索"}:
                row[2] = 0.85
                row[3] = 0.45
            for k in range(4, min(dim, 12)):
                row[k] = ((digest[k % 16] / 127.5) - 1.0) * 0.35
            norm = math.sqrt(sum(v * v for v in row)) or 1.0
            row = [v / norm for v in row]
        weights.extend(row)

    init_tensor = _onnx_tensor_float("embed_table", [vocab_size, dim], weights)
    gather_node = _onnx_node(
        "Gather",
        ["embed_table", "input_ids"],
        ["last_hidden_state"],
        name="token_gather",
        attrs=[_onnx_attr_int("axis", 0)],
    )
    # FLOAT = 1, INT64 = 7
    inp_vi = _onnx_value_info("input_ids", 7, ["batch", "seq"])
    out_vi = _onnx_value_info("last_hidden_state", 1, ["batch", "seq", dim])

    graph = (
        _pb_bytes(1, gather_node)
        + _pb_str(2, "idm_embedder_graph")
        + _pb_bytes(5, init_tensor)
        + _pb_bytes(11, inp_vi)
        + _pb_bytes(12, out_vi)
    )
    onnx_bytes = _onnx_model(graph, opset=13)
    filename = "model_quantized.onnx" if quantized_name else "model.onnx"
    onnx_path = output_dir / filename
    onnx_path.write_bytes(onnx_bytes)
    (output_dir / "vocab.txt").write_text("\n".join(base_vocab) + "\n", encoding="utf-8")
    (output_dir / "idm_model_meta.json").write_text(
        json.dumps(
            {
                "model_name": "bge-micro-zh",
                "pooling": "mean",
                "embedding_dim": dim,
                "sha256": hashlib.sha256(onnx_bytes).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path


def write_synthetic_onnx_classifier_bundle(
    output_dir: Path,
    *,
    id2label: Dict[int, str],
    positive_tokens_by_class: Optional[Dict[int, Sequence[str]]] = None,
    hidden_dim: int = 16,
) -> Path:
    """Emit a spec-valid ONNX IR v8 Gather+ReduceMean+MatMul+Add classifier bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    num_labels = len(id2label)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    token_class_map: Dict[str, int] = {}
    for cls_idx, toks in (positive_tokens_by_class or {}).items():
        for t in toks:
            tl = t.lower()
            if tl not in vocab:
                vocab.append(tl)
            token_class_map[tl] = int(cls_idx)

    vocab_size = len(vocab)
    emb_weights: List[float] = []
    for tok in vocab:
        row = [0.0] * hidden_dim
        if tok in token_class_map:
            target_cls = token_class_map[tok] % hidden_dim
            row[target_cls] = 4.0
        emb_weights.extend(row)

    cls_weights: List[float] = []
    for h in range(hidden_dim):
        for c in range(num_labels):
            cls_weights.append(3.0 if (h == (c % hidden_dim)) else 0.0)
    cls_bias = [0.0] * num_labels

    n_gather = _onnx_node(
        "Gather", ["embed_table", "input_ids"], ["tok_emb"],
        name="cls_gather", attrs=[_onnx_attr_int("axis", 0)],
    )
    n_pool = _onnx_node(
        "ReduceMean", ["tok_emb"], ["pooled"],
        name="cls_pool", attrs=[_onnx_attr_ints("axes", [1]), _onnx_attr_int("keepdims", 0)],
    )
    n_matmul = _onnx_node("MatMul", ["pooled", "cls_weight"], ["proj"], name="cls_matmul")
    n_add = _onnx_node("Add", ["proj", "cls_bias"], ["logits"], name="cls_add")

    graph = (
        _pb_bytes(1, n_gather)
        + _pb_bytes(1, n_pool)
        + _pb_bytes(1, n_matmul)
        + _pb_bytes(1, n_add)
        + _pb_str(2, "idm_classifier_graph")
        + _pb_bytes(5, _onnx_tensor_float("embed_table", [vocab_size, hidden_dim], emb_weights))
        + _pb_bytes(5, _onnx_tensor_float("cls_weight", [hidden_dim, num_labels], cls_weights))
        + _pb_bytes(5, _onnx_tensor_float("cls_bias", [num_labels], cls_bias))
        + _pb_bytes(11, _onnx_value_info("input_ids", 7, ["batch", "seq"]))
        + _pb_bytes(12, _onnx_value_info("logits", 1, ["batch", num_labels]))
    )
    onnx_bytes = _onnx_model(graph, opset=13)
    onnx_path = output_dir / "model_quantized.onnx"
    onnx_path.write_bytes(onnx_bytes)
    (output_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "id2label": {str(k): v for k, v in id2label.items()},
                "label2id": {v: int(k) for k, v in id2label.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path


# ---------------------------------------------------------------------------
# Offline HuggingFace -> ONNX FP32 / INT8 Quantization CLI
# ---------------------------------------------------------------------------

def export_huggingface_to_onnx(
    *,
    task: str,
    model_id: str,
    output_dir: Path,
    quantize_int8: bool = True,
    max_length: int = 256,
) -> Path:
    import torch  # type: ignore
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(output_dir)

    if task == "embedding":
        model = AutoModel.from_pretrained(model_id)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        model.config.save_pretrained(output_dir)
    model.eval()

    dummy = tokenizer(
        ["Information Diet Manager ONNX export warmup"],
        padding="max_length",
        truncation=True,
        max_length=min(32, max_length),
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask"]
    args: Tuple[object, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
    }
    if "token_type_ids" in dummy:
        input_names.append("token_type_ids")
        args = (*args, dummy["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    output_name = "last_hidden_state" if task == "embedding" else "logits"
    dynamic_axes[output_name] = {0: "batch"}

    fp32_path = output_dir / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            args,
            str(fp32_path),
            input_names=input_names,
            output_names=[output_name],
            dynamic_axes=dynamic_axes,
            opset_version=14,
            do_constant_folding=True,
        )

    final_path = fp32_path
    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        int8_path = output_dir / "model_quantized.onnx"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
        fp32_path.unlink(missing_ok=True)
        final_path = int8_path

    digest = hashlib.sha256(final_path.read_bytes()).hexdigest()
    (output_dir / "idm_model_meta.json").write_text(
        json.dumps(
            {
                "task": task,
                "model_name": Path(model_id).name,
                "quantized_int8": quantize_int8,
                "pooling": "mean" if task == "embedding" else None,
                "sha256": digest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & INT8-quantize models for IDM ONNX Runtime")
    parser.add_argument("--task", choices=("embedding", "classifier", "sentiment"), required=True)
    parser.add_argument("--model-id", required=True, help="Local directory or HuggingFace model ID")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--no-quantize", action="store_true", help="Keep FP32 weights instead of INT8")
    args = parser.parse_args()
    out = export_huggingface_to_onnx(
        task=args.task,
        model_id=args.model_id,
        output_dir=args.output_dir,
        quantize_int8=not args.no_quantize,
    )
    print(f"Exported ONNX bundle: {out}")


if __name__ == "__main__":
    main()
