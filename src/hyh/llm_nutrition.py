"""Optional Async AI Nutritionist Sidecar (Local Ollama or Opt-in OpenAI-Compatible BYOK).

Design & Security Invariants:
1. Default ``disabled``: zero network calls leave the process out of the box.
2. ``ollama`` provider strictly enforces loopback-only URLs (``127.0.0.1`` / ``localhost`` / ``[::1]``).
3. ``openai_compatible`` provider requires explicit ``allow_remote_api=True`` + ``https://`` for
   any non-loopback host, blocks private/link-local/metadata IP literals (SSRF protection),
   and disables HTTP redirects so Bearer keys can never be redirected to third-party origins.
4. Stores config in ``<db>.llm_config.json`` and cached Nutrition Facts Labels in
   ``<db>.nutrition.sqlite3`` (both NTFS-ACL-protected on Windows), keeping ``idm.sqlite3``
   100% pure for portable backups and cursor pagination stability.
5. Never echoes API keys in GET responses, error messages, or logs. All outputs carry
   ``experimental: True``.
"""
from __future__ import annotations

import atexit
import ipaddress
import json
import os
from pathlib import Path
import re
import sqlite3
import ssl
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request

from .security import protect_credential_file
from .utils import sha256_hex

VALID_PROVIDERS = ("disabled", "ollama", "openai_compatible")
VALID_DIET_QUALITIES = ("whole_food", "light_snack", "high_sodium")
VALID_CATEGORIES = ("Learning", "Entertainment", "News", "Social", "Tools", "Shopping", "Other")

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_OPENAI_URL = "https://api.deepseek.com/v1"
DEFAULT_OPENAI_MODEL = "deepseek-chat"

_CONFIG_LOCK = threading.RLock()
_DB_LOCK = threading.RLock()
_NUTRITION_CONNS: Dict[str, sqlite3.Connection] = {}

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_QUALITY_ALIASES = {
    "whole_food": "whole_food",
    "wholefood": "whole_food",
    "whole": "whole_food",
    "nourishing": "whole_food",
    "原切全食": "whole_food",
    "light_snack": "light_snack",
    "lightsnack": "light_snack",
    "snack": "light_snack",
    "轻食点心": "light_snack",
    "high_sodium": "high_sodium",
    "highsodium": "high_sodium",
    "ultra_processed": "high_sodium",
    "junk": "high_sodium",
    "高钠超加工": "high_sodium",
}

_CATEGORY_ALIASES = {
    "learning": "Learning",
    "edu": "Learning",
    "学习": "Learning",
    "entertainment": "Entertainment",
    "ent": "Entertainment",
    "娱乐": "Entertainment",
    "news": "News",
    "新闻": "News",
    "social": "Social",
    "soc": "Social",
    "社交": "Social",
    "tools": "Tools",
    "工具": "Tools",
    "shopping": "Shopping",
    "购物": "Shopping",
    "other": "Other",
    "其他": "Other",
}

NUTRITION_SYSTEM_PROMPT = (
    "你是 Information Diet Manager（信息饮食管家）的「信息营养师」。\n"
    "最高准则：像管理日常饮食一样管理每天摄入的信息——只评估信息的【营养密度、叙事扎实度与情绪盐分】，"
    "绝不当学习或工作监工！无论是深度技术文、科学科普、考据影评、人文故事还是认真的兴趣攻略，"
    "只要内容扎实、值得细嚼，均属于高品质「whole_food（原切全食）」；"
    "简明工具参考、日常快讯或轻松消遣属于「light_snack（轻食点心）」；"
    "标题党、挑动对立、制造焦虑或空洞灌水属于「high_sodium（高钠超加工）」。\n"
    "请仅输出一个合法的 JSON 对象，不要附加 Markdown 代码块或多余解释，字段如下：\n"
    '{"diet_quality":"whole_food|light_snack|high_sodium",'
    '"sodium_level":0到100的整数,'
    '"category":"Learning|Entertainment|News|Social|Tools|Shopping|Other",'
    '"refined_tags":["2到4个简短精准标签，每个2-12字，不带#"],'
    '"one_line_essence":"90字以内一句话提炼核心营养精粹，自然直白无套话",'
    '"digestion_tip":"50字以内的温和阅读消化建议"}'
)


class NutritionConfigError(ValueError):
    """Raised when LLM nutrition configuration violates security or schema bounds."""


class NutritionInferenceError(RuntimeError):
    """Raised when local/remote LLM provider call fails or returns invalid data."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Redirects are disallowed for LLM requests", headers, fp)


def llm_config_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".llm_config.json")


def nutrition_sidecar_path(db_path: Path) -> Path:
    return Path(str(db_path) + ".nutrition.sqlite3")


def _clean_text(value: Any, max_len: int) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_len]


def _mask_api_key(key: str) -> Optional[str]:
    if not key:
        return None
    if len(key) <= 8:
        return "••••"
    return f"{key[:3]}••••{key[-4:]}"


def _is_loopback_hostname(hostname: str) -> bool:
    host = hostname.strip().lower().strip("[]").rstrip(".")
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return ip.is_loopback
    except ValueError:
        return False


def _is_forbidden_non_loopback_ip(hostname: str) -> bool:
    host = hostname.strip().lower().strip("[]").rstrip(".")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return False
    return (
        ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_llm_endpoint(provider: str, base_url: str, *, allow_remote_api: bool) -> str:
    raw = (base_url or "").strip().rstrip("/")
    if provider == "disabled":
        return raw or DEFAULT_OLLAMA_URL
    if not raw or len(raw) > 512:
        raise NutritionConfigError("LLM endpoint URL is required and must be <= 512 chars.")
    try:
        parsed = urllib.parse.urlsplit(raw)
    except Exception as exc:
        raise NutritionConfigError("Invalid LLM endpoint URL.") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise NutritionConfigError("LLM endpoint must use http:// or https:// with a valid host.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise NutritionConfigError("LLM endpoint must not embed credentials, query parameters, or fragments.")

    is_loopback = _is_loopback_hostname(parsed.hostname)
    if provider == "ollama":
        if not is_loopback:
            raise NutritionConfigError("Ollama provider only permits local loopback addresses (127.0.0.1 / localhost).")
        return raw

    if provider == "openai_compatible":
        if _is_forbidden_non_loopback_ip(parsed.hostname):
            raise NutritionConfigError("Non-loopback private, link-local, or reserved IP addresses are not allowed.")
        if not is_loopback:
            if not allow_remote_api:
                raise NutritionConfigError("Remote LLM endpoints require explicit allow_remote_api confirmation.")
            if parsed.scheme != "https":
                raise NutritionConfigError("Remote LLM endpoints must use HTTPS.")
        return raw

    raise NutritionConfigError(f"Unsupported LLM provider: {provider!r}")


def _default_config() -> Dict[str, Any]:
    return {
        "version": 1,
        "provider": "disabled",
        "base_url": DEFAULT_OLLAMA_URL,
        "model": DEFAULT_OLLAMA_MODEL,
        "allow_remote_api": False,
        "api_key": "",
        "updated_at": 0,
    }


def load_raw_llm_config(db_path: Path) -> Dict[str, Any]:
    cfg = _default_config()
    path = llm_config_path(db_path)
    with _CONFIG_LOCK:
        if not path.is_file():
            return cfg
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(stored, dict):
                return cfg
            provider = str(stored.get("provider", "disabled")).strip().lower()
            if provider not in VALID_PROVIDERS:
                provider = "disabled"
            allow_remote = bool(stored.get("allow_remote_api", False))
            base_url = str(stored.get("base_url") or DEFAULT_OLLAMA_URL).strip()
            try:
                base_url = validate_llm_endpoint(provider, base_url, allow_remote_api=allow_remote)
            except NutritionConfigError:
                provider = "disabled"
                base_url = DEFAULT_OLLAMA_URL
            model = _clean_text(stored.get("model") or DEFAULT_OLLAMA_MODEL, 120) or DEFAULT_OLLAMA_MODEL
            api_key = str(stored.get("api_key") or "").strip()[:256]
            updated_at = int(stored.get("updated_at") or 0)
            return {
                "version": 1,
                "provider": provider,
                "base_url": base_url,
                "model": model,
                "allow_remote_api": allow_remote,
                "api_key": api_key,
                "updated_at": updated_at,
            }
        except Exception:
            return cfg


def save_llm_config(
    db_path: Path,
    *,
    provider: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    allow_remote_api: Optional[bool] = None,
    api_key: Optional[str] = None,
    clear_api_key: bool = False,
) -> Dict[str, Any]:
    clean_provider = str(provider or "").strip().lower()
    if clean_provider not in VALID_PROVIDERS:
        raise NutritionConfigError("provider must be one of: disabled, ollama, openai_compatible")

    with _CONFIG_LOCK:
        current = load_raw_llm_config(db_path)
        next_allow_remote = current["allow_remote_api"] if allow_remote_api is None else bool(allow_remote_api)
        if clean_provider != "openai_compatible":
            next_allow_remote = False

        if base_url is not None and base_url.strip():
            candidate_url = base_url.strip()
        elif clean_provider == "ollama":
            candidate_url = (
                current["base_url"]
                if _is_loopback_hostname(urllib.parse.urlsplit(current["base_url"]).hostname or "")
                else DEFAULT_OLLAMA_URL
            )
        elif clean_provider == "openai_compatible":
            candidate_url = current["base_url"] if current["provider"] == "openai_compatible" else DEFAULT_OPENAI_URL
        else:
            candidate_url = current["base_url"] or DEFAULT_OLLAMA_URL

        validated_url = validate_llm_endpoint(
            clean_provider, candidate_url, allow_remote_api=next_allow_remote
        )

        if model is not None and model.strip():
            clean_model = _clean_text(model, 120)
        elif clean_provider == "openai_compatible" and current["provider"] != "openai_compatible":
            clean_model = DEFAULT_OPENAI_MODEL
        elif clean_provider == "ollama" and current["provider"] != "ollama":
            clean_model = DEFAULT_OLLAMA_MODEL
        else:
            clean_model = current["model"] or DEFAULT_OLLAMA_MODEL

        if not clean_model or any(ch in clean_model for ch in ("\r", "\n", "\x00")):
            raise NutritionConfigError("model name must be 1..120 printable characters.")

        if clear_api_key:
            next_key = ""
        elif api_key is not None and api_key.strip():
            raw_key = api_key.strip()
            if len(raw_key) > 256 or any(ord(ch) < 33 or ord(ch) > 126 for ch in raw_key):
                raise NutritionConfigError("api_key must contain 1..256 printable ASCII characters without spaces.")
            next_key = raw_key
        else:
            next_key = current["api_key"]

        payload = {
            "version": 1,
            "provider": clean_provider,
            "base_url": validated_url,
            "model": clean_model,
            "allow_remote_api": next_allow_remote,
            "api_key": next_key,
            "updated_at": int(time.time() * 1000),
        }

        path = llm_config_path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            if os.name == "nt":
                try:
                    protect_credential_file(tmp)
                except Exception:
                    pass
            else:
                tmp.chmod(0o600)
            tmp.replace(path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return get_public_llm_config(db_path, probe_ollama=(clean_provider == "ollama"))


def probe_local_ollama(base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 1.2) -> Tuple[bool, List[str]]:
    try:
        clean_url = validate_llm_endpoint("ollama", base_url, allow_remote_api=False)
    except NutritionConfigError:
        return False, []
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(
        f"{clean_url}/api/tags",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, []
            raw = resp.read(131072).decode("utf-8", errors="replace")
            data = json.loads(raw)
            models: List[str] = []
            for entry in data.get("models") or []:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    name = _clean_text(entry["name"], 120)
                    if name:
                        models.append(name)
            return True, models[:30]
    except Exception:
        return False, []


def _close_all_nutrition_sidecars() -> None:
    with _DB_LOCK:
        for conn in _NUTRITION_CONNS.values():
            try:
                conn.close()
            except Exception:
                pass
        _NUTRITION_CONNS.clear()


atexit.register(_close_all_nutrition_sidecars)


def close_nutrition_sidecar(db_path: Path) -> None:
    with _DB_LOCK:
        conn = _NUTRITION_CONNS.pop(str(nutrition_sidecar_path(db_path)), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _get_nutrition_conn(db_path: Path, *, create_if_missing: bool = True) -> Optional[sqlite3.Connection]:
    sidecar = nutrition_sidecar_path(db_path)
    key = str(sidecar)
    with _DB_LOCK:
        cached = _NUTRITION_CONNS.get(key)
        if cached is not None and sidecar.is_file():
            try:
                cached.execute("SELECT 1")
                return cached
            except sqlite3.Error:
                try:
                    cached.close()
                except Exception:
                    pass
                _NUTRITION_CONNS.pop(key, None)
        elif cached is not None:
            try:
                cached.close()
            except Exception:
                pass
            _NUTRITION_CONNS.pop(key, None)

        if not create_if_missing and not sidecar.is_file():
            return None

        while len(_NUTRITION_CONNS) >= 2:
            oldest_key, oldest_conn = next(iter(_NUTRITION_CONNS.items()))
            _NUTRITION_CONNS.pop(oldest_key, None)
            try:
                oldest_conn.close()
            except Exception:
                pass

        sidecar.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(sidecar, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if os.name == "nt":
            try:
                protect_credential_file(sidecar)
            except Exception:
                pass
        else:
            try:
                sidecar.chmod(0o600)
            except OSError:
                pass
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS item_nutrition (
                item_id INTEGER PRIMARY KEY,
                content_hash TEXT NOT NULL,
                diet_quality TEXT NOT NULL,
                sodium_level INTEGER NOT NULL,
                category TEXT NOT NULL,
                refined_tags TEXT NOT NULL,
                one_line_essence TEXT NOT NULL,
                digestion_tip TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                analyzed_at INTEGER NOT NULL
            );
            """
        )
        _NUTRITION_CONNS[key] = conn
        return conn


def count_analyzed_nutrition(db_path: Path) -> int:
    with _DB_LOCK:
        conn = _get_nutrition_conn(db_path, create_if_missing=False)
        if conn is None:
            return 0
        try:
            row = conn.execute("SELECT COUNT(*) FROM item_nutrition").fetchone()
            return int(row[0]) if row else 0
        except sqlite3.Error:
            return 0


def evict_item_nutrition(db_path: Path, *, item_id: int) -> None:
    with _DB_LOCK:
        conn = _get_nutrition_conn(db_path, create_if_missing=False)
        if conn is None:
            return
        try:
            conn.execute("DELETE FROM item_nutrition WHERE item_id = ?", (int(item_id),))
            conn.commit()
        except sqlite3.Error:
            pass


def remove_nutrition_sidecar(db_path: Path) -> None:
    close_nutrition_sidecar(db_path)
    base = nutrition_sidecar_path(db_path)
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(str(base) + suffix)
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def _row_to_nutrition_dict(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        tags = json.loads(row["refined_tags"])
        if not isinstance(tags, list):
            tags = []
    except Exception:
        tags = []
    return {
        "item_id": int(row["item_id"]),
        "diet_quality": str(row["diet_quality"]),
        "sodium_level": int(row["sodium_level"]),
        "category": str(row["category"]),
        "refined_tags": [str(t) for t in tags if isinstance(t, str)][:4],
        "one_line_essence": str(row["one_line_essence"]),
        "digestion_tip": str(row["digestion_tip"]),
        "provider": str(row["provider"]),
        "model": str(row["model"]),
        "analyzed_at": int(row["analyzed_at"]),
        "experimental": True,
    }


def enrich_items_with_nutrition(db_path: Path, item_ids: Sequence[int]) -> Dict[int, Dict[str, Any]]:
    clean_ids = sorted({int(i) for i in item_ids if int(i) > 0})
    if not clean_ids:
        return {}
    with _DB_LOCK:
        conn = _get_nutrition_conn(db_path, create_if_missing=False)
        if conn is None:
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for start in range(0, len(clean_ids), 400):
            chunk = clean_ids[start : start + 400]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT * FROM item_nutrition WHERE item_id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for r in rows:
                out[int(r["item_id"])] = _row_to_nutrition_dict(r)
        return out


def get_public_llm_config(db_path: Path, *, probe_ollama: bool = False) -> Dict[str, Any]:
    raw = load_raw_llm_config(db_path)
    ollama_detected: Optional[bool] = None
    ollama_models: List[str] = []
    if probe_ollama:
        probe_target = raw["base_url"] if raw["provider"] == "ollama" else DEFAULT_OLLAMA_URL
        ollama_detected, ollama_models = probe_local_ollama(probe_target)
    return {
        "provider": raw["provider"],
        "enabled": raw["provider"] != "disabled",
        "base_url": raw["base_url"],
        "model": raw["model"],
        "allow_remote_api": raw["allow_remote_api"],
        "has_api_key": bool(raw["api_key"]),
        "api_key_masked": _mask_api_key(raw["api_key"]),
        "updated_at": raw["updated_at"],
        "analyzed_count": count_analyzed_nutrition(db_path),
        "ollama_detected": ollama_detected,
        "ollama_models": ollama_models,
        "experimental": True,
    }


def parse_and_validate_nutrition_json(raw_content: str) -> Dict[str, Any]:
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise NutritionInferenceError("Model returned an empty response.")
    cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace < 0 or last_brace <= first_brace:
        raise NutritionInferenceError("Model output did not contain a valid JSON object.")
    snippet = cleaned[first_brace : last_brace + 1]
    try:
        parsed = json.loads(snippet)
    except Exception as exc:
        raise NutritionInferenceError("Model output could not be parsed as JSON.") from exc
    if not isinstance(parsed, dict):
        raise NutritionInferenceError("Model JSON output must be an object.")

    raw_quality = str(parsed.get("diet_quality") or "").strip().lower().replace("-", "_").replace(" ", "_")
    diet_quality = _QUALITY_ALIASES.get(raw_quality, "light_snack")
    if diet_quality not in VALID_DIET_QUALITIES:
        diet_quality = "light_snack"

    try:
        sodium_raw = float(parsed.get("sodium_level", 25))
        if not (sodium_raw == sodium_raw):  # NaN guard
            sodium_raw = 25.0
        sodium_level = max(0, min(100, int(round(sodium_raw))))
    except (TypeError, ValueError):
        sodium_level = 25

    raw_cat = str(parsed.get("category") or "").strip().lower()
    category = _CATEGORY_ALIASES.get(raw_cat, "Other")
    if category not in VALID_CATEGORIES:
        category = "Other"

    essence = _clean_text(parsed.get("one_line_essence"), 120)
    if len(essence) < 4:
        raise NutritionInferenceError("Model JSON missing valid one_line_essence.")

    tip = _clean_text(parsed.get("digestion_tip"), 90)
    if not tip:
        tip = (
            "内容扎实，适合留出整块时间细读消化。"
            if diet_quality == "whole_food"
            else "情绪刺激偏强，提取事实信息即可，不必过度卷入。"
            if diet_quality == "high_sodium"
            else "轻快易读，适合作为日常信息点心浏览。"
        )

    tags_out: List[str] = []
    seen_tags = set()
    raw_tags = parsed.get("refined_tags")
    if isinstance(raw_tags, list):
        for entry in raw_tags:
            tag = _clean_text(str(entry or "").lstrip("#").strip("[]【】《》"), 18)
            if 2 <= len(tag) <= 18 and tag.lower() not in seen_tags:
                seen_tags.add(tag.lower())
                tags_out.append(tag)
            if len(tags_out) >= 4:
                break

    return {
        "diet_quality": diet_quality,
        "sodium_level": sodium_level,
        "category": category,
        "refined_tags": tags_out,
        "one_line_essence": essence,
        "digestion_tip": tip,
    }


def _build_user_prompt(title: str, url: str, channel: Optional[str], text: Optional[str]) -> str:
    domain = ""
    try:
        domain = urllib.parse.urlsplit(url or "").hostname or ""
    except Exception:
        domain = ""
    body = _clean_text(text or "", 900)
    return (
        f"标题：{_clean_text(title, 240)}\n"
        f"来源域名：{domain or '未知'}（频道提示：{_clean_text(channel or 'web', 24)}）\n"
        f"正文摘要：{body or '（仅有标题，无正文摘要）'}"
    )


def _default_llm_transport(config: Dict[str, Any], user_prompt: str, timeout: float = 25.0) -> str:
    provider = config["provider"]
    base_url = validate_llm_endpoint(provider, config["base_url"], allow_remote_api=config["allow_remote_api"])
    model = config["model"]
    opener = urllib.request.build_opener(
        _NoRedirectHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
    )

    if provider == "ollama":
        endpoint = f"{base_url}/api/chat"
        req_body = {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": NUTRITION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
    elif provider == "openai_compatible":
        if not config.get("api_key") and not _is_loopback_hostname(urllib.parse.urlsplit(base_url).hostname or ""):
            raise NutritionConfigError("API key is required for remote OpenAI-compatible endpoints.")
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        req_body = {
            "model": model,
            "stream": False,
            "temperature": 0.2,
            "max_tokens": 360,
            "messages": [
                {"role": "system", "content": NUTRITION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if config.get("api_key"):
            headers["Authorization"] = f"Bearer {config['api_key']}"
    else:
        raise NutritionConfigError("AI Nutritionist is currently disabled.")

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(req_body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw_bytes = resp.read(262144)
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise NutritionInferenceError(f"LLM endpoint returned HTTP {exc.code}.") from None
    except urllib.error.URLError as exc:
        raise NutritionInferenceError("Could not reach configured LLM endpoint; check service status.") from exc
    except Exception as exc:
        raise NutritionInferenceError("LLM request failed or timed out.") from exc

    if provider == "ollama":
        msg = data.get("message") if isinstance(data, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str):
            raise NutritionInferenceError("Unexpected Ollama response payload.")
        return content

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise NutritionInferenceError("Unexpected OpenAI-compatible response payload.")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if not isinstance(content, str):
        raise NutritionInferenceError("LLM response choice contained no text content.")
    return content


_ACTIVE_TRANSPORT: Callable[[Dict[str, Any], str], str] = _default_llm_transport


def analyze_single_item_nutrition(
    main_conn: sqlite3.Connection,
    db_path: Path,
    *,
    item_id: int,
    force: bool = False,
    transport_fn: Optional[Callable[[Dict[str, Any], str], str]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """Analyze one saved item and return ``(nutrition_dict, from_cache)``."""
    config = load_raw_llm_config(db_path)
    row = main_conn.execute(
        "SELECT id, url, title, text, channel, content_hash FROM items WHERE id = ? LIMIT 1",
        (int(item_id),),
    ).fetchone()
    if row is None:
        raise KeyError(f"Item {item_id} not found")

    c_hash = str(row["content_hash"] or "") or sha256_hex(f"{row['title'] or ''}\n{row['text'] or ''}")

    if not force:
        with _DB_LOCK:
            n_conn = _get_nutrition_conn(db_path, create_if_missing=False)
            if n_conn is not None:
                cached_row = n_conn.execute(
                    "SELECT * FROM item_nutrition WHERE item_id = ? AND content_hash = ? LIMIT 1",
                    (int(item_id), c_hash),
                ).fetchone()
                if cached_row is not None:
                    return _row_to_nutrition_dict(cached_row), True

    if config["provider"] == "disabled":
        raise NutritionConfigError("AI Nutritionist is disabled; configure Ollama or a compatible API first.")

    runner = transport_fn or _ACTIVE_TRANSPORT
    prompt = _build_user_prompt(
        title=str(row["title"] or ""),
        url=str(row["url"] or ""),
        channel=row["channel"],
        text=row["text"],
    )
    raw_reply = runner(config, prompt)
    validated = parse_and_validate_nutrition_json(raw_reply)
    now_ms = int(time.time() * 1000)

    with _DB_LOCK:
        n_conn = _get_nutrition_conn(db_path, create_if_missing=True)
        assert n_conn is not None
        n_conn.execute(
            """
            INSERT INTO item_nutrition (
                item_id, content_hash, diet_quality, sodium_level, category,
                refined_tags, one_line_essence, digestion_tip, provider, model, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(item_id) DO UPDATE SET
                content_hash = excluded.content_hash,
                diet_quality = excluded.diet_quality,
                sodium_level = excluded.sodium_level,
                category = excluded.category,
                refined_tags = excluded.refined_tags,
                one_line_essence = excluded.one_line_essence,
                digestion_tip = excluded.digestion_tip,
                provider = excluded.provider,
                model = excluded.model,
                analyzed_at = excluded.analyzed_at
            """,
            (
                int(item_id),
                c_hash,
                validated["diet_quality"],
                int(validated["sodium_level"]),
                validated["category"],
                json.dumps(validated["refined_tags"], ensure_ascii=False),
                validated["one_line_essence"],
                validated["digestion_tip"],
                config["provider"],
                config["model"],
                now_ms,
            ),
        )
        n_conn.commit()
        saved_row = n_conn.execute(
            "SELECT * FROM item_nutrition WHERE item_id = ? LIMIT 1", (int(item_id),)
        ).fetchone()
        assert saved_row is not None
        return _row_to_nutrition_dict(saved_row), False


def analyze_batch_nutrition(
    main_conn: sqlite3.Connection,
    db_path: Path,
    *,
    limit: int = 8,
    scope: str = "priority",
    force: bool = False,
    transport_fn: Optional[Callable[[Dict[str, Any], str], str]] = None,
) -> Dict[str, Any]:
    config = load_raw_llm_config(db_path)
    if config["provider"] == "disabled":
        raise NutritionConfigError("AI Nutritionist is disabled; configure Ollama or a compatible API first.")

    bounded_limit = max(1, min(20, int(limit)))
    if scope == "priority":
        candidates = main_conn.execute(
            """
            SELECT i.id, i.content_hash, COALESCE(SUM(v.active_dwell_ms), 0) AS total_dwell
            FROM items i
            LEFT JOIN page_visits v ON v.item_id = i.id
            GROUP BY i.id
            ORDER BY CASE WHEN COALESCE(SUM(v.active_dwell_ms), 0) >= 30000 THEN 0 ELSE 1 END ASC,
                     total_dwell DESC,
                     i.ts DESC,
                     i.id DESC
            LIMIT 200
            """
        ).fetchall()
    else:
        candidates = main_conn.execute(
            "SELECT id, content_hash, 0 AS total_dwell FROM items ORDER BY ts DESC, id DESC LIMIT 200"
        ).fetchall()

    existing_hashes: Dict[int, str] = {}
    if not force and candidates:
        with _DB_LOCK:
            n_conn = _get_nutrition_conn(db_path, create_if_missing=False)
            if n_conn is not None:
                ids = [int(r["id"]) for r in candidates]
                placeholders = ",".join("?" for _ in ids)
                for r in n_conn.execute(
                    f"SELECT item_id, content_hash FROM item_nutrition WHERE item_id IN ({placeholders})",
                    tuple(ids),
                ):
                    existing_hashes[int(r["item_id"])] = str(r["content_hash"] or "")

    target_ids: List[int] = []
    skipped_cached = 0
    for r in candidates:
        iid = int(r["id"])
        ch = str(r["content_hash"] or "")
        if not force and iid in existing_hashes and (not ch or existing_hashes[iid] == ch):
            skipped_cached += 1
            continue
        target_ids.append(iid)
        if len(target_ids) >= bounded_limit:
            break

    analyzed = 0
    cached = 0
    failed = 0
    results: List[Dict[str, Any]] = []
    last_error: Optional[str] = None

    for iid in target_ids:
        try:
            card, from_cache = analyze_single_item_nutrition(
                main_conn, db_path, item_id=iid, force=force, transport_fn=transport_fn
            )
            results.append(card)
            if from_cache:
                cached += 1
            else:
                analyzed += 1
        except NutritionConfigError:
            raise
        except Exception as exc:
            failed += 1
            last_error = str(exc)

    return {
        "analyzed": analyzed,
        "cached": cached + skipped_cached,
        "failed": failed,
        "last_error": last_error,
        "analyzed_total": count_analyzed_nutrition(db_path),
        "items": results,
        "experimental": True,
    }
