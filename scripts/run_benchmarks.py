"""Reproducible Golden Retrieval, Classification & 10k-Scale Benchmark Suite.

Evaluates Information Diet Manager's out-of-the-box local intelligence & storage engine:
1. Retrieval Quality (Recall@5, Recall@10, MRR@10, Cross-Lingual ZH<->EN Recall@5) across:
   - SQLite FTS5 BM25 lexical search (``fts``)
   - Legacy 128-D hashed chargram cosine baseline (``chargram-v1``)
   - 256-D 64-concept bilingual subspace embedder (``semantic`` / ``hybrid-concept-v2``)
   - Reciprocal Rank Fusion FTS5 + 256-D Vector (``hybrid``)
2. 7-Category Classification & Bilingual Sentiment Macro-F1 / Accuracy on a balanced
   everyday-life + technical golden corpus.
3. Scale & Latency Benchmark (default 10,000 items + 40,000 attention visits in an isolated
   temporary SQLite WAL database): P50 / P95 / P99 query latencies, FTS5 build time,
   7-day Cognitive Metabolism latency, disk footprint, and process RSS delta.

Safety Invariant:
- Strictly uses isolated ``tempfile.TemporaryDirectory`` paths; never touches user data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hyh import db, search_engine, taste_curation  # noqa: E402
from src.hyh.app import insert_items  # noqa: E402
from src.hyh.cognitive_metabolism import compute_cognitive_metabolism  # noqa: E402

SCHEMA_PATH = ROOT / "src" / "hyh" / "schema.sql"


def _decode_json(raw: Any) -> Any:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None
from src.hyh.ingestion_parsers import (  # noqa: E402
    EMBEDDING_DIM,
    _embedding_input_text,
    _hashed_chargram_embedding,
    _vector_to_blob,
)
from src.hyh.local_analysis_pipeline import (  # noqa: E402
    _score_bilingual_sentiment,
    classify_items_categories,
)
from src.hyh.local_inference import (  # noqa: E402
    DEFAULT_CONCEPT_EMBEDDING_DIM,
    DEFAULT_CONCEPT_EMBEDDING_MODEL,
    compute_concept_embedding,
)
from src.hyh.models import IngestItem  # noqa: E402


def current_rss_mb() -> float:
    """Return current process Resident Set Size (Working Set) in MiB using stdlib only."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        ok = k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0

    try:
        import resource  # type: ignore

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(usage / (1024.0 * 1024.0), 2)
        return round(usage / 1024.0, 2)
    except Exception:
        return 0.0


def percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 3)


# ---------------------------------------------------------------------------
# Golden Corpus: 42 Balanced Bilingual Items across 7 Canonical Categories
# (slug, url, title, text, channel, gold_category, gold_sentiment)
# ---------------------------------------------------------------------------
GOLDEN_CORPUS: Tuple[Tuple[str, str, str, str, str, str, str], ...] = (
    # --- Learning (6) ---
    (
        "llm-quant",
        "https://arxiv.org/abs/2604.0101",
        "INT8 Quantization and KV Cache Compression for Transformer Inference",
        "Breakthrough efficient low-latency neural deployment on local CPU hardware with accurate recall.",
        "edu",
        "Learning",
        "Positive",
    ),
    (
        "sqlite-wal",
        "https://www.wikipedia.org/wiki/Write-ahead_logging",
        "SQLite WAL 预写式日志与 B-Tree 索引事务隔离机制教程",
        "清晰深入解析存储引擎并发读写与全文检索查询优化原理，非常实用可靠。",
        "edu",
        "Learning",
        "Positive",
    ),
    (
        "rust-async",
        "https://github.com/tokio-rs/tokio/blob/master/README.md",
        "Asynchronous Work-Stealing Concurrency and Memory Safety in Rust",
        "Documentation covering cooperative task scheduling, mutex contention, and lock-free channels.",
        "edu",
        "Learning",
        "Neutral",
    ),
    (
        "cog-psych",
        "https://www.nature.com/articles/s41593-2026-cognition",
        "Prefrontal Dopamine, Cognitive Load, and Mindfulness Regulation",
        "Research paper examining behavioral neuroscience, attention stability, and spaced repetition.",
        "edu",
        "Learning",
        "Neutral",
    ),
    (
        "bauhaus-arch",
        "https://zh.wikipedia.org/wiki/Bauhaus_Architecture",
        "包豪斯建筑学与现代城市规划空间美学讲义",
        "系统梳理工业设计、美术馆采光结构与现代主义建筑史课程核心脉络。",
        "edu",
        "Learning",
        "Neutral",
    ),
    (
        "sleep-circadian",
        "https://www.science.org/doi/10.1126/circadian-melatonin",
        "Circadian Rhythm, Melatonin Secretion, and Metabolic Cardiovascular Health",
        "Clinical biology study measuring daylight exposure and sleep architecture across cohorts.",
        "edu",
        "Learning",
        "Neutral",
    ),
    # --- Entertainment (6) ---
    (
        "cinema-montage",
        "https://letterboxd.com/journal/cinema-montage-sound/",
        "Auteur Cinematography: Long Takes, Montage, and Acoustic Score Design",
        "An insightful film essay exploring visual framing and orchestral soundscapes in modern cinema.",
        "ent",
        "Entertainment",
        "Positive",
    ),
    (
        "coffee-pourover",
        "https://www.xiaoyuzhoufm.com/episode/66coffee01",
        "浅烘手冲咖啡萃取风味轮与乌龙茶道发酵科学播客",
        "优秀治愈的风味实验节目，细致推荐水温控制与香气品鉴技巧，干货满满。",
        "ent",
        "Entertainment",
        "Positive",
    ),
    (
        "raytracing-game",
        "https://www.bilibili.com/video/BV1gameShader09",
        "独立游戏光线追踪着色器与关卡叙事设计深度拆解",
        "流畅出色的实时渲染管线与世界观设定视频解析，非常推荐。",
        "ent",
        "Entertainment",
        "Positive",
    ),
    (
        "vinyl-jazz",
        "https://open.spotify.com/episode/jazzSymphonyVinyl",
        " Analog Vinyl Acoustics, Jazz Improvisation, and Symphony Orchestration",
        "Podcast episode comparing warm turntable preamps with studio mixing rooms.",
        "ent",
        "Entertainment",
        "Neutral",
    ),
    (
        "ghibli-doc",
        "https://www.youtube.com/watch?v=docuNatureBotany",
        "Botanical Wildlife Documentary: Alpine Forests and Ocean Biodiversity",
        "A calm nature documentary filming seasonal plant ecology across island habitats.",
        "ent",
        "Entertainment",
        "Neutral",
    ),
    (
        "flop-drama",
        "https://www.bilibili.com/video/BV1badMovieFlop",
        "暑期档流量烂片翻车盘点：逻辑崩溃与敷衍剪辑引观众愤怒",
        "剧情烂尾低俗，特效虚假敷衍，堪称年度灾难级影视槽点。",
        "ent",
        "Entertainment",
        "Negative",
    ),
    # --- News (6) ---
    (
        "euv-wafer",
        "https://www.reuters.com/technology/euv-lithography-wafer/",
        "Global Semiconductor Foundry EUV Lithography and Wafer Supply Outlook",
        "Quarterly industry report tracking chip packaging capacity and fabrication capital expenditure.",
        "news",
        "News",
        "Neutral",
    ),
    (
        "macro-rates",
        "https://www.ft.com/content/macro-inflation-bond",
        "Central Bank Interest Rate Policy, Inflation, and Sovereign Bond Yields",
        "Macroeconomic briefing on monetary policy adjustments and currency valuation trends.",
        "news",
        "News",
        "Neutral",
    ),
    (
        "solar-grid",
        "https://www.thepaper.cn/newsDetail_solar_2026",
        "澎湃财经：新能源光伏并网与电网储能建设取得关键突破",
        "季度数据显示清洁能源装机容量稳步提升，跨区输电调度更加高效稳定。",
        "news",
        "News",
        "Positive",
    ),
    (
        "ev-chassis",
        "https://www.bbc.com/news/technology-ev-battery-pack",
        "Electric Vehicle Solid-State Battery Pack and Chassis Aerodynamics Report",
        "Automotive correspondents examine charging infrastructure and winter range tests.",
        "news",
        "News",
        "Neutral",
    ),
    (
        "antitrust-ai",
        "https://www.economist.com/business/2026/copyright-antitrust",
        "Digital Copyright Regulation and Cloud Antitrust Compliance Rulings",
        "Legal analysis of cross-border patent licensing and regulatory enforcement.",
        "news",
        "News",
        "Neutral",
    ),
    (
        "bank-fraud",
        "https://www.cnn.com/2026/05/market-scam-outage-crisis",
        "Breaking News: Payment Network Outage and Wire Fraud Crisis Triggers Panic",
        "Severe data leak and corrupt accounting scandal caused a market crash and widespread outrage.",
        "news",
        "News",
        "Negative",
    ),
    # --- Social (6) ---
    (
        "weibo-rumor",
        "https://weibo.com/hot/rumor_clickbait_99",
        "微博热榜讨论：深夜标题党谣言引发评论区骂战与集体焦虑",
        "震惊！未经核实的虚假截图导致恐慌情绪恶化，低俗人身攻击令人窒息。",
        "soc",
        "Social",
        "Negative",
    ),
    (
        "reddit-burnout",
        "https://www.reddit.com/r/cscareerquestions/comments/burnout_remote/",
        "Community Discussion: Remote Work Burnout and Toxic On-Call Rotations",
        "Engineers share anxiety, broken sleep schedules, and worst panic incidents on forum threads.",
        "soc",
        "Social",
        "Negative",
    ),
    (
        "zhihu-calvino",
        "https://www.zhihu.com/question/66001122",
        "知乎文学问答：如何评价卡尔维诺小说与现代诗歌中的空间叙事美学？",
        "高赞回答深入拆解文学传记与书评脉络，观点清晰严谨，读后非常受益。",
        "soc",
        "Social",
        "Positive",
    ),
    (
        "xhs-hiking",
        "https://www.xiaohongshu.com/explore/trail_camping_gear",
        "小红书户外社区：秋季高山徒步露营与骑行轻量化经验分享",
        "山友整理的实用越野跑补给与防风穿搭建议，路线清晰可靠。",
        "soc",
        "Social",
        "Positive",
    ),
    (
        "hn-localfirst",
        "https://news.ycombinator.com/item?id=41900100",
        "Show HN: Offline Local-First Personal Archive Built on SQLite",
        "Community thread discussing personal data ownership, zero-trust sync, and plain file longevity.",
        "soc",
        "Social",
        "Neutral",
    ),
    (
        "douban-exhib",
        "https://www.douban.com/group/topic/29910022/",
        "豆瓣看展小组：当代艺术插画、雕塑与古籍版画秋季策展记录",
        "整理近期美术馆与画廊展陈动线观察，记录水墨书法与现代雕塑布光细节。",
        "soc",
        "Social",
        "Neutral",
    ),
    # --- Shopping (6) ---
    (
        "jd-oled",
        "https://item.jd.com/1000998877.html",
        "京东自营 27英寸 4K OLED 显示器与人体工学机械键盘套装优惠",
        "旗舰店限时满减折扣，色准出色流畅，护眼低蓝光高性价比推荐。",
        "shopping",
        "Shopping",
        "Positive",
    ),
    (
        "amz-camera",
        "https://www.amazon.com/dp/B09MIRRORLESS",
        "Mirrorless Camera Prime Lens Unboxing, Aperture Sharpness, and Seasonal Discount",
        "Detailed ecommerce comparison of shutter ergonomics, optical stabilization, and bundle price.",
        "shopping",
        "Shopping",
        "Neutral",
    ),
    (
        "tb-pen",
        "https://item.taobao.com/item.htm?id=77889900",
        "淘宝手作工坊：黄铜钢笔、巴川纸手账文具与木工器物开箱测评",
        "做工完善顺滑，书写手感精准稳定，包邮性价比很高。",
        "shopping",
        "Shopping",
        "Positive",
    ),
    (
        "pdd-fake",
        "https://mobile.yangkeduo.com/goods.html?goods_id=4455",
        "拼多多低价杂牌充电头翻车维权：虚标功率发烫故障坑人",
        "拆机发现劣质电容存在严重安全漏洞与短路风险，售后敷衍垃圾。",
        "shopping",
        "Shopping",
        "Negative",
    ),
    (
        "ebay-nas",
        "https://www.ebay.com/itm/3344556677",
        "Home Lab 4-Bay NAS Enclosure and Low-Power Router Hardware Deal",
        "Checking shipping logistics, warranty coverage, and storage drive bay specifications.",
        "shopping",
        "Shopping",
        "Neutral",
    ),
    (
        "tmall-pet",
        "https://detail.tmall.com/item.htm?id=66554433",
        "天猫宠物旗舰店：全价冻干猫粮营养配比与自动饮水机促销下单页",
        "展示动物营养检测批次、优惠券叠加规则与次日达物流说明。",
        "shopping",
        "Shopping",
        "Neutral",
    ),
    # --- Tools (6) ---
    (
        "notion-flow",
        "https://www.notion.so/product/workflows",
        "Automated Calendar Scheduling, Document Templates, and Team Productivity Workflow",
        "Clean reliable workspace automation reducing repetitive manual status updates.",
        "tools",
        "Tools",
        "Positive",
    ),
    (
        "figma-tokens",
        "https://www.figma.com/blog/design-systems-typography/",
        "UI Typography Scales, Color Palette Tokens, and Interactive Component Prototyping",
        "Practical guide to maintaining optical grid alignment and responsive layout variables.",
        "tools",
        "Tools",
        "Neutral",
    ),
    (
        "obsidian-pkm",
        "https://obsidian.md/plugins",
        "本地优先双链记事本插件与信息食谱慢阅读工作流配置",
        "纯本地离线文件存储安全快速，完美解决个人知识管理同质化痛点。",
        "tools",
        "Tools",
        "Positive",
    ),
    (
        "pdf-ocr",
        "https://tools.example.org/pdf-format-converter",
        "离线 PDF 格式转换、双语截图翻译与批量文档压缩工具",
        "记录桌面端快捷键配置、多语言词典离线包导入与文件批量重命名步骤。",
        "tools",
        "Tools",
        "Neutral",
    ),
    (
        "gmail-filter",
        "https://mail.google.com/mail/u/0/filters",
        "收件箱工作邮件自动归档规则与日历提醒同步设置",
        "按发件域名与标题前缀分流账单通知和项目周报邮件。",
        "tools",
        "Tools",
        "Neutral",
    ),
    (
        "broken-ext",
        "https://tools.example.org/broken-sync-utility",
        "某云端网盘同步插件频繁崩溃导致本地便签数据丢失故障",
        "后台内存泄露严重拖慢系统，强制弹窗广告体验极差且存在隐私泄露风险。",
        "tools",
        "Tools",
        "Negative",
    ),
    # --- Other (6: pure standalone personal/culinary/craft notes without category trigger words) ---
    (
        "steak-maillard",
        "https://kitchen-notes.example.org/post/maillard-roast",
        "铸铁锅低温慢煮牛排与美拉德焦化反应中心温度记录",
        "实测五分熟出锅静置五分钟后的肌红蛋白锁水表现与黑胡椒迷迭香风味层次。",
        "other",
        "Other",
        "Neutral",
    ),
    (
        "sourdough-ferment",
        "https://artisan-crumb.example.org/sourdough-hydration",
        "High-Hydration Country Sourdough Fermentation and Wild Yeast Baking Log",
        "Tracking ambient kitchen temperature, bulk fermentation rise, and oven spring crust blister.",
        "other",
        "Other",
        "Neutral",
    ),
    (
        "whisky-terroir",
        "https://tasting-journal.example.org/islay-peat-cask",
        "雪莉桶威士忌泥煤风土与精酿啤酒酒花香气品鉴手记",
        "对比波本桶与雪莉桶陈酿在尾韵甜感、烟熏木质调上的细腻差异。",
        "other",
        "Other",
        "Neutral",
    ),
    (
        "kyoto-rail",
        "https://wandering-atlas.example.org/coastal-rail-itinerary",
        "山阴海岸慢行铁道游记与百年古镇石板路漫步见闻",
        "清晨薄雾中的海边小站格外宁静治愈，沿途风土人情令人喜悦难忘。",
        "other",
        "Other",
        "Positive",
    ),
    (
        "etf-portfolio",
        "https://personal-ledger.example.org/index-rebalance-2026",
        "家庭现金流记账与宽基指数基金定投复利再平衡年度复盘",
        "按股债四六比例执行季度资产配置再平衡，平滑波动并保持长期稳健。",
        "other",
        "Other",
        "Neutral",
    ),
    (
        "esp32-sensor",
        "https://maker-bench.example.org/esp32-co2-enclosure",
        "Raspberry Pi and ESP32 Indoor Air Sensor 3D Printing Enclosure Notes",
        "Wiring I2C temperature actuators and calibrating low-power microcontroller sleep intervals.",
        "other",
        "Other",
        "Neutral",
    ),
    # --- Hard Boundary / Cross-Domain Ambiguous Cases (6) ---
    (
        "hard-indie-essay",
        "https://essay.example.org/post/quiet-sunday-tea",
        "Sunday Afternoon Oolong Tea Steeping and Ceramic Cup Glaze Notes",
        "Observing leaf unfolding speed across three infusions in an unglazed clay teapot.",
        "edu",
        "Learning",  # Subtle craft study without explicit domain/course keywords -> tests recall boundary
        "Positive",  # Subtle calm appreciation without explicit sentiment trigger words
    ),
    (
        "hard-irony-review",
        "https://cinema-club.example.org/review/ironic-masterpiece",
        "这部电影表面完美精致、配乐优秀，实则叙事彻底崩溃烂尾令人失望",
        "摄影构图虽然出色流畅，但后半段逻辑混乱虚假，堪称华丽的失败。",
        "ent",
        "Entertainment",
        "Negative",  # Mixed praise + harsh critique tests polarity tie-breaking
    ),
    (
        "hard-substack-macro",
        "https://macro-letter.example.org/p/shipping-containers-2026",
        "Container Freight Spot Rates and Port Crane Throughput Quarterly Memo",
        "Tracking twenty-foot equivalent unit dwell times across transpacific terminals.",
        "news",
        "News",  # Domain-agnostic trade newsletter without 'news'/'reuters' tokens
        "Neutral",
    ),
    (
        "hard-forum-mech",
        "https://geekhack.example.org/thread/topre-dome-tactility",
        "Long-Term Tactile Rubber Dome Aging and Keycap Profile Comparison",
        "Comparing typing fatigue over six months of daily technical writing.",
        "shopping",
        "Shopping",  # Enthusiast buying comparison without ecommerce URL or 'discount'
        "Neutral",
    ),
    (
        "hard-cli-dotfile",
        "https://dotfiles.example.org/shell-prompt-latency",
        "Reducing Shell Prompt Startup Latency Under Ten Milliseconds",
        "Lazy-loading version manager hooks and asynchronous git status indicators.",
        "tools",
        "Tools",  # Developer utility setup without 'workflow'/'productivity' keywords
        "Positive",
    ),
    (
        "hard-gh-rant",
        "https://github.com/org/project/discussions/992",
        "Maintainer Burnout Thread: Endless Unpaid Support Demands in Open Source",
        "Community discussion on setting healthy boundaries when issue trackers turn hostile.",
        "soc",
        "Social",  # Hosted on github.com (Learning rule) but functionally a Social discussion!
        "Negative",
    ),
)

# ---------------------------------------------------------------------------
# 24 Golden Queries: 12 Strict Cross-Lingual (ZH<->EN) + 12 Monolingual/Synonym
# (query_text, expected_slugs, is_cross_lingual)
# ---------------------------------------------------------------------------
GOLDEN_QUERIES: Tuple[Tuple[str, Tuple[str, ...], bool], ...] = (
    # 12 Cross-Lingual Queries (Strictly zero shared surface tokens across scripts!)
    ("大模型量化与端侧低延迟推理", ("llm-quant",), True),
    ("系统编程异步协程并发与内存安全", ("rust-async",), True),
    ("电影长镜头蒙太奇与配乐声学设计", ("cinema-montage",), True),
    ("心理学多巴胺与正念认知科学", ("cog-psych",), True),
    ("睡眠昼夜节律与褪黑素新陈代谢", ("sleep-circadian",), True),
    ("半导体晶圆光刻与芯片封装", ("euv-wafer",), True),
    ("新能源汽车动力电池与底盘风阻", ("ev-chassis",), True),
    ("微单相机镜头光圈与开箱折扣", ("amz-camera",), True),
    ("树莓派单片机传感器与外壳改装", ("esp32-sensor",), True),
    ("pour-over coffee extraction and oolong tea roasting", ("coffee-pourover",), True),
    ("modernism architecture urbanism and museum spatial design", ("bauhaus-arch",), True),
    ("slow cooking culinary recipe and fermentation", ("steak-maillard",), True),
    # 12 Monolingual / Synonym / Multi-Aspect Queries
    ("SQLite WAL 预写日志与存储引擎事务", ("sqlite-wal", "hn-localfirst"), False),
    ("独立游戏光线追踪着色器与叙事关卡", ("raytracing-game",), False),
    ("浅烘手冲咖啡水温萃取风味", ("coffee-pourover",), False),
    ("高山徒步露营轻量化装备", ("xhs-hiking",), False),
    ("4K OLED 显示器与人体工学机械键盘", ("jd-oled",), False),
    ("宽基指数基金定投复利与家庭资产配置", ("etf-portfolio",), False),
    ("雪莉桶威士忌品鉴与精酿风土", ("whisky-terroir",), False),
    ("离线本地优先双链笔记与信息食谱", ("obsidian-pkm", "hn-localfirst"), False),
    ("central bank inflation interest rate and sovereign bond", ("macro-rates",), False),
    ("copyright regulation and antitrust patent compliance", ("antitrust-ai",), False),
    ("remote work burnout and on-call anxiety", ("reddit-burnout",), False),
    ("jazz vinyl acoustics and symphony orchestra", ("vinyl-jazz",), False),
)


def _cosine_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _compute_classification_metrics(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> Dict[str, Any]:
    per_class: Dict[str, Dict[str, Any]] = {}
    f1_list: List[float] = []
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_list.append(f1)
    acc = sum(1 for g, p in zip(gold, pred) if g == p) / max(1, len(gold))
    macro_f1 = math.fsum(f1_list) / max(1, len(f1_list))
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
    }


def run_golden_quality_benchmarks() -> Dict[str, Any]:
    """Run deterministic retrieval, 7-category classification, and sentiment benchmarks."""
    with tempfile.TemporaryDirectory(prefix="idm-bench-golden-") as tmp:
        db_file = Path(tmp) / "golden_bench.sqlite3"
        prev_db = db.DB_PATH
        db.DB_PATH = db_file
        try:
            db.init_db(SCHEMA_PATH)
            base_ts = 1_795_000_000_000
            ingest_batch = [
                IngestItem(
                    url=url,
                    title=title,
                    text=text,
                    ts=base_ts + idx * 60_000,
                    source="import",
                    channel=channel,
                )
                for idx, (_slug, url, title, text, channel, _cat, _sent) in enumerate(GOLDEN_CORPUS)
            ]
            insert_items(ingest_batch)

            with db.get_conn() as conn:
                rows = conn.execute(
                    "SELECT id, url, title, text, channel FROM items ORDER BY id ASC"
                ).fetchall()
                url_to_id = {str(r["url"]): int(r["id"]) for r in rows}
                slug_to_id = {
                    slug: url_to_id[url]
                    for slug, url, *_rest in GOLDEN_CORPUS
                }

                # Precompute legacy 128-D chargram vectors for baseline comparison
                chargram_vecs: Dict[int, List[float]] = {
                    int(r["id"]): _hashed_chargram_embedding(
                        _embedding_input_text(r["title"], r["text"]), dim=EMBEDDING_DIM
                    )
                    for r in rows
                }

                modes = ("fts", "chargram-v1", "semantic", "hybrid")
                retrieval_summary: Dict[str, Dict[str, float]] = {}

                for mode in modes:
                    r5_hits = 0.0
                    r10_hits = 0.0
                    mrr10_sum = 0.0
                    cross_hits = 0.0
                    cross_total = 0
                    mono_hits = 0.0
                    mono_total = 0

                    for q_text, target_slugs, is_cross in GOLDEN_QUERIES:
                        target_ids = {slug_to_id[s] for s in target_slugs}
                        if mode == "chargram-v1":
                            qv = _hashed_chargram_embedding(
                                _embedding_input_text(None, q_text), dim=EMBEDDING_DIM
                            )
                            scored = [
                                (item_id, _cosine_dot(qv, vec))
                                for item_id, vec in chargram_vecs.items()
                            ]
                            scored = [kv for kv in scored if kv[1] >= 0.08]
                            scored.sort(key=lambda kv: (-kv[1], -kv[0]))
                            ranked_ids = [kv[0] for kv in scored[:10]]
                        else:
                            res = search_engine.search_items(
                                conn,
                                db_file,
                                query=q_text,
                                mode=mode,
                                limit=10,
                                decode_json_fn=_decode_json,
                            )
                            ranked_ids = [int(it["id"]) for it in res["items"]]

                        hit5 = 1.0 if any(rid in target_ids for rid in ranked_ids[:5]) else 0.0
                        hit10 = 1.0 if any(rid in target_ids for rid in ranked_ids[:10]) else 0.0
                        rr = 0.0
                        for rank_idx, rid in enumerate(ranked_ids[:10], start=1):
                            if rid in target_ids:
                                rr = 1.0 / rank_idx
                                break

                        r5_hits += hit5
                        r10_hits += hit10
                        mrr10_sum += rr
                        if is_cross:
                            cross_total += 1
                            cross_hits += hit5
                        else:
                            mono_total += 1
                            mono_hits += hit5

                    nq = len(GOLDEN_QUERIES)
                    retrieval_summary[mode] = {
                        "queries": nq,
                        "recall_at_5": round(r5_hits / nq, 4),
                        "recall_at_10": round(r10_hits / nq, 4),
                        "mrr_at_10": round(mrr10_sum / nq, 4),
                        "cross_lingual_recall_at_5": round(cross_hits / max(1, cross_total), 4),
                        "monolingual_recall_at_5": round(mono_hits / max(1, mono_total), 4),
                    }

                # Classification & Sentiment evaluation (blind channel='unknown' to prevent channel label leakage!)
                blind_item_dicts = [{**dict(r), "channel": "unknown"} for r in rows]
                id_to_gold_cat = {
                    url_to_id[url]: gold_cat
                    for _slug, url, _t, _tx, _ch, gold_cat, _gs in GOLDEN_CORPUS
                }
                id_to_gold_sent = {
                    url_to_id[url]: gold_sent
                    for _slug, url, _t, _tx, _ch, _gc, gold_sent in GOLDEN_CORPUS
                }

                raw_pred_cats = classify_items_categories(blind_item_dicts, db_path=db_file)
                pred_cats = [str(c).capitalize() for c in raw_pred_cats]
                gold_cats = [id_to_gold_cat[int(r["id"])] for r in rows]

                cat_labels = ("Learning", "Entertainment", "News", "Social", "Shopping", "Tools", "Other")
                cls_metrics = _compute_classification_metrics(gold_cats, pred_cats, cat_labels)

                gold_sents: List[str] = []
                pred_sents: List[str] = []
                for r in rows:
                    gold_sents.append(id_to_gold_sent[int(r["id"])])
                    s_label, _pol, _ok = _score_bilingual_sentiment(
                        f"{r['title'] or ''} {r['text'] or ''}"
                    )
                    pred_sents.append(s_label or "Neutral")

                sent_metrics = _compute_classification_metrics(
                    gold_sents, pred_sents, ("Positive", "Neutral", "Negative")
                )

                return {
                    "corpus_size": len(GOLDEN_CORPUS),
                    "query_count": len(GOLDEN_QUERIES),
                    "cross_lingual_query_count": sum(1 for _q, _s, c in GOLDEN_QUERIES if c),
                    "embedding_model": DEFAULT_CONCEPT_EMBEDDING_MODEL,
                    "embedding_dim": DEFAULT_CONCEPT_EMBEDDING_DIM,
                    "retrieval": retrieval_summary,
                    "classification": cls_metrics,
                    "sentiment": sent_metrics,
                }
        finally:
            search_engine.remove_search_index(db_file)
            taste_curation.remove_curation_sidecar(db_file)
            db.DB_PATH = prev_db


_SCALE_TEMPLATES: Tuple[Tuple[str, str, str, str], ...] = (
    ("arxiv.org", "edu", "Transformer Inference Optimization & Quantized Attention Block #{i}", "Detailed analysis of INT8 matrix multiplication, KV cache eviction, and CPU cache-line locality for document #{i}."),
    ("zhuanlan.zhihu.com", "edu", "现代数据库 WAL 存储引擎与全文检索架构深度笔记 #{i}", "探讨 B-Tree 页面分裂、FTS5 倒排索引压缩与高并发读取快照隔离在本地软件中的工程实践 #{i}。"),
    ("letterboxd.com", "ent", "Visual Montage and Orchestral Soundscape in Contemporary Cinema #{i}", "Film criticism examining wide-angle spatial blocking, natural lighting, and acoustic leitmotifs in feature #{i}."),
    ("xiaoyuzhoufm.com", "ent", "手冲浅烘咖啡风味化学与高山乌龙烘焙曲线实验 #{i}", "拆解不同水温、研磨粒径对柑橘酸质与焦糖甜感萃取率的影响规律 #{i}。"),
    ("reuters.com", "news", "Semiconductor Foundry Wafer Packaging & Clean Grid Investment #{i}", "Global supply chain report covering 3D chiplet interconnects, solar storage capacity, and interest rate outlook #{i}."),
    ("xiaohongshu.com", "soc", "秋季高海拔徒步露营轻量化三层穿衣与路餐复盘 #{i}", "整理山野越野路线海拔爬升数据、防风硬壳透气指标与自然生态观察记录 #{i}。"),
    ("item.jd.com", "shopping", "27英寸 4K OLED 护眼显示器与机械键盘桌面工学评测 #{i}", "实测出厂色准报告、Type-C 一线通供电功率与长时间阅读文字锐度表现 #{i}。"),
    ("obsidian.md", "tools", "本地优先知识归档工作流与自动化快捷键配置手册 #{i}", "保持纯文本与 SQLite 本地主权，避免碎片化剪藏堆积并提升信息消化效率 #{i}。"),
)

_SCALE_BENCH_QUERIES: Tuple[str, ...] = (
    "大模型量化低延迟推理",
    "SQLite WAL 倒排索引并发",
    "电影蒙太奇与配乐声学",
    "手冲浅烘咖啡萃取水温",
    "半导体晶圆封装供应链",
    "高山徒步露营轻量化装备",
    "4K OLED 护眼显示器机械键盘",
    "本地优先知识管理工作流",
    "quantized transformer attention cache",
    "contemporary cinema montage soundscape",
)


def run_scale_benchmark(scale_items: int = 10_000, query_iterations: int = 50) -> Dict[str, Any]:
    """Benchmark SQLite WAL + FTS5 + 256-D Vector + Metabolism at ``scale_items`` scale."""
    n_items = max(20, int(scale_items))
    n_queries = max(5, int(query_iterations))

    with tempfile.TemporaryDirectory(prefix="idm-bench-scale-") as tmp:
        db_file = Path(tmp) / "scale_bench.sqlite3"
        prev_db = db.DB_PATH
        db.DB_PATH = db_file
        try:
            rss_before = current_rss_mb()
            db.init_db(SCHEMA_PATH)
            now_ms = 1_796_000_000_000
            span_ms = 28 * 86_400_000

            t_ingest_start = time.perf_counter()
            with db.get_conn() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                item_rows = []
                embed_rows = []
                visit_rows = []

                bucket_vecs = [
                    compute_concept_embedding(f"{tpl[2].format(i=b)} {tpl[3].format(i=b)}")
                    for b in range(min(64, n_items))
                    for tpl in (_SCALE_TEMPLATES[b % len(_SCALE_TEMPLATES)],)
                ]

                for i in range(1, n_items + 1):
                    host, ch, title_t, body_t = _SCALE_TEMPLATES[i % len(_SCALE_TEMPLATES)]
                    url = f"https://{host}/archive/{i}"
                    title = title_t.format(i=i)
                    body = body_t.format(i=i)
                    ts = now_ms - span_ms + int((i / n_items) * span_ms)
                    url_hash = f"bench_{i:08d}"
                    content_hash = f"chash_{i:08d}"
                    item_rows.append(
                        (
                            url,
                            title,
                            body,
                            ts,
                            "plugin",
                            "zh" if i % 2 == 1 else "en",
                            ch,
                            None,
                            "[]",
                            "{}",
                            url_hash,
                            content_hash,
                            ts,
                        )
                    )
                    vec = bucket_vecs[i % len(bucket_vecs)]
                    embed_rows.append(
                        (
                            i,
                            _vector_to_blob(vec),
                            DEFAULT_CONCEPT_EMBEDDING_MODEL,
                            DEFAULT_CONCEPT_EMBEDDING_DIM,
                            ts,
                        )
                    )
                    for v_idx in range(4):
                        v_at = ts + v_idx * 180_000
                        dwell = 165_000 if (i + v_idx) % 3 == 0 else (12_000 if (i + v_idx) % 5 == 0 else 55_000)
                        scroll = 84 if dwell >= 120_000 else (20 if dwell < 20_000 else 52)
                        visit_rows.append((i, v_at, dwell, scroll, "plugin", v_at))

                conn.executemany(
                    """
                    INSERT INTO items(
                        url, title, text, ts, source, lang, channel,
                        author, tags, meta, url_hash, content_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    item_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO embeddings(item_id, vector, model, dim, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    embed_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO page_visits(
                        item_id, visited_at, active_dwell_ms, max_scroll_pct, source, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    visit_rows,
                )
                conn.commit()
            ingest_ms = round((time.perf_counter() - t_ingest_start) * 1000.0, 2)

            with db.get_conn() as conn:
                # 1. Cold FTS5 sidecar build
                t_fts_build = time.perf_counter()
                search_engine.sync_fts_index(conn, db_file)
                fts_build_ms = round((time.perf_counter() - t_fts_build) * 1000.0, 2)

                # Warm vector cache once so steady-state P50/P95/P99 reflects live server behavior
                search_engine.search_items(
                    conn,
                    db_file,
                    query=_SCALE_BENCH_QUERIES[0],
                    mode="semantic",
                    limit=20,
                    decode_json_fn=_decode_json,
                )
                rss_after_warm = current_rss_mb()

                # 2. Cursor Pagination Latency (50 items + aggregated attention join)
                cursor_lat: List[float] = []
                for step in range(n_queries):
                    anchor_id = max(51, n_items - (step * 37) % max(1, n_items - 60))
                    t0 = time.perf_counter()
                    conn.execute(
                        """
                        SELECT i.id, i.url, i.title, i.ts,
                               COALESCE(SUM(pv.active_dwell_ms), 0) AS total_dwell_ms,
                               MAX(pv.max_scroll_pct) AS max_scroll_pct,
                               COUNT(pv.id) AS visit_count
                        FROM items i
                        LEFT JOIN page_visits pv ON pv.item_id = i.id
                        WHERE i.id < ?
                        GROUP BY i.id
                        ORDER BY i.id DESC
                        LIMIT 50
                        """,
                        (anchor_id,),
                    ).fetchall()
                    cursor_lat.append((time.perf_counter() - t0) * 1000.0)

                # 3. FTS5, Semantic 256-D, and Hybrid RRF Search Latencies
                fts_lat: List[float] = []
                sem_lat: List[float] = []
                hyb_lat: List[float] = []
                for step in range(n_queries):
                    q = _SCALE_BENCH_QUERIES[step % len(_SCALE_BENCH_QUERIES)]
                    t0 = time.perf_counter()
                    search_engine.search_items(
                        conn, db_file, query=q, mode="fts", limit=20, decode_json_fn=_decode_json
                    )
                    fts_lat.append((time.perf_counter() - t0) * 1000.0)

                    t1 = time.perf_counter()
                    search_engine.search_items(
                        conn, db_file, query=q, mode="semantic", limit=20, decode_json_fn=_decode_json
                    )
                    sem_lat.append((time.perf_counter() - t1) * 1000.0)

                    t2 = time.perf_counter()
                    search_engine.search_items(
                        conn, db_file, query=q, mode="hybrid", limit=20, decode_json_fn=_decode_json
                    )
                    hyb_lat.append((time.perf_counter() - t2) * 1000.0)

                # 4. 7-Day Cognitive Metabolism Studio Computation over 10k/40k Archive
                t_meta = time.perf_counter()
                meta_snap = compute_cognitive_metabolism(
                    conn,
                    days=7,
                    tz_offset_minutes=480,
                    diet_mode="balanced",
                    now_ms=now_ms,
                    db_path=db_file,
                )
                metabolism_ms = round((time.perf_counter() - t_meta) * 1000.0, 2)

            cursor_lat.sort()
            fts_lat.sort()
            sem_lat.sort()
            hyb_lat.sort()

            sidecar_path = search_engine.fts_sidecar_path(db_file)
            total_bytes = sum(
                p.stat().st_size
                for p in (
                    db_file,
                    Path(f"{db_file}-wal"),
                    sidecar_path,
                    Path(f"{sidecar_path}-wal"),
                )
                if p.exists()
            )

            return {
                "items": n_items,
                "visits": n_items * 4,
                "query_iterations": n_queries,
                "ingest_total_ms": ingest_ms,
                "ingest_items_per_sec": round(n_items / max(0.001, ingest_ms / 1000.0), 1),
                "fts5_cold_build_ms": fts_build_ms,
                "metabolism_7d_ms": metabolism_ms,
                "constellation_nodes": meta_snap["constellation"]["node_count"],
                "disk_footprint_mb": round(total_bytes / (1024.0 * 1024.0), 2),
                "rss_before_mb": rss_before,
                "rss_warm_mb": rss_after_warm,
                "rss_delta_mb": round(max(0.0, rss_after_warm - rss_before), 2),
                "latencies_ms": {
                    "cursor_page_50": {
                        "p50": percentile(cursor_lat, 50),
                        "p95": percentile(cursor_lat, 95),
                        "p99": percentile(cursor_lat, 99),
                    },
                    "fts5_bm25": {
                        "p50": percentile(fts_lat, 50),
                        "p95": percentile(fts_lat, 95),
                        "p99": percentile(fts_lat, 99),
                    },
                    "semantic_256d": {
                        "p50": percentile(sem_lat, 50),
                        "p95": percentile(sem_lat, 95),
                        "p99": percentile(sem_lat, 99),
                    },
                    "hybrid_rrf": {
                        "p50": percentile(hyb_lat, 50),
                        "p95": percentile(hyb_lat, 95),
                        "p99": percentile(hyb_lat, 99),
                    },
                },
            }
        finally:
            search_engine.remove_search_index(db_file)
            taste_curation.remove_curation_sidecar(db_file)
            db.DB_PATH = prev_db


def run_all_benchmarks(*, scale_items: int = 10_000, query_iterations: int = 50) -> Dict[str, Any]:
    return {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_accelerated": search_engine._np is not None,
        },
        "golden": run_golden_quality_benchmarks(),
        "scale": run_scale_benchmark(scale_items=scale_items, query_iterations=query_iterations),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run IDM Golden & Scale Benchmarks")
    parser.add_argument("--scale", type=int, default=10_000, help="Number of synthetic items for scale test")
    parser.add_argument("--iterations", type=int, default=50, help="Query iterations for P50/P95/P99")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = run_all_benchmarks(scale_items=args.scale, query_iterations=args.iterations)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    g = report["golden"]
    s = report["scale"]
    print(f"=== Information Diet Manager Benchmark Report ({report['environment']['platform']}) ===")
    print(f"\n[1] Golden Bilingual Retrieval ({g['corpus_size']} docs, {g['query_count']} queries / {g['cross_lingual_query_count']} ZH<->EN)")
    for mode, m in g["retrieval"].items():
        print(
            f"  - {mode:12s} | Recall@5={m['recall_at_5']:.3f} | Recall@10={m['recall_at_10']:.3f} "
            f"| MRR@10={m['mrr_at_10']:.3f} | CrossLingual@5={m['cross_lingual_recall_at_5']:.3f}"
        )

    cls = g["classification"]
    sent = g["sentiment"]
    print(
        f"\n[2] 7-Category Classification: Accuracy={cls['accuracy']:.3f}, Macro-F1={cls['macro_f1']:.3f} "
        f"| Sentiment: Accuracy={sent['accuracy']:.3f}, Macro-F1={sent['macro_f1']:.3f}"
    )

    print(f"\n[3] Scale & Latency ({s['items']:,} items / {s['visits']:,} visits)")
    print(
        f"  - Bulk Ingest: {s['ingest_total_ms']} ms ({s['ingest_items_per_sec']:,.0f} items/s) "
        f"| Cold FTS5 Build: {s['fts5_cold_build_ms']} ms | 7d Metabolism: {s['metabolism_7d_ms']} ms"
    )
    print(
        f"  - Footprint: Disk={s['disk_footprint_mb']} MiB | Warm RSS Delta=+{s['rss_delta_mb']} MiB"
    )
    for op, lat in s["latencies_ms"].items():
        print(f"  - {op:16s} | P50={lat['p50']:.2f} ms | P95={lat['p95']:.2f} ms | P99={lat['p99']:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
