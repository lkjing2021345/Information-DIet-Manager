"""Deterministic isolated synthetic dataset seeder for '--demo' showcase sandbox.

Safety Invariant:
- Refuses to write to the user's real default database (``%LOCALAPPDATA%/InformationDietManager/idm.sqlite3``).
- Target path MUST reside inside the OS temporary directory OR contain ``demo`` in its path.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from src.hyh import db
from src.hyh.app import insert_items
from src.hyh.attention_metrics import upsert_page_visit
from src.hyh.db import _default_db_path, get_conn, init_db
from src.hyh.llm_nutrition import _get_nutrition_conn, close_nutrition_sidecar, remove_nutrition_sidecar
from src.hyh.models import IngestItem
from src.hyh.taste_curation import (
    close_curation_sidecar,
    record_feed_session,
    remove_curation_sidecar,
    upsert_item_curation,
)
from src.hyh.utils import normalize_text, sha256_hex


def default_demo_db_path() -> Path:
    return (Path(tempfile.gettempdir()) / "InformationDietManager-Demo" / "idm_demo_showcase.sqlite3").resolve()


def _assert_safe_demo_path(target: Path) -> Path:
    resolved = target.expanduser().resolve()
    personal_default = _default_db_path().resolve()
    if resolved == personal_default:
        raise RuntimeError("Refusing to seed synthetic demo data into the personal default database.")
    temp_root = Path(tempfile.gettempdir()).resolve()
    in_temp = resolved.is_relative_to(temp_root)
    has_demo_marker = "demo" in resolved.name.lower() or any("demo" in p.lower() for p in resolved.parts)
    if not (in_temp or has_demo_marker):
        raise RuntimeError("Demo database path must reside in OS temp directory or include 'demo' in its path.")
    return resolved


# (day_offset, hour, url, title, channel, author, tags, text, dwell_ms, scroll_pct)
_DEMO_ENTRIES: Tuple[Tuple[int, int, str, str, str, str, List[str], str, int, Optional[int]], ...] = (
    (6, 9, "https://www.sqlite.org/wal.html", "Write-Ahead Logging in SQLite: Concurrency and Checkpointing", "edu", "SQLite Team", ["SQLite", "存储引擎", "并发架构"], "Write-ahead logging (WAL) in SQLite enables concurrent readers alongside writers by appending transactions sequentially before checkpointing pages back to the main database.", 420_000, 92),
    (6, 14, "https://arxiv.org/abs/2603.01842", "Sub-Quadratic Context Compression for Local Edge Transformers", "edu", "Lin et al.", ["arXiv论文", "大模型", "推理优化"], "We analyze memory-bandwidth bottlenecks in local CPU inference and propose an attention block pruning strategy that preserves bilingual retrieval recall.", 310_000, 64),
    (6, 21, "https://movie.douban.com/review/15800211/", "《沙丘2》低频声场设计与沙漠视觉构图深度影评", "soc", "林深", ["沙丘2", "影评", "视觉艺术"], "汉斯·季默的金属管乐与维伦纽瓦的极简几何构图共同完成了宏大叙事压迫感，本文逐幕拆解IMAX画幅下的空间调度。", 265_000, 88),
    (5, 10, "https://developer.mozilla.org/en-US/docs/Web/API/AbortSignal/any_static", "AbortSignal.any() Composable Request Cancellation Guide", "edu", "MDN Contributors", ["JavaScript", "前端工程", "WebAPI"], "AbortSignal.any combines multiple cancellation signals such as user disconnect controllers and request timeouts without leaking event listeners.", 195_000, 85),
    (5, 13, "https://www.bilibili.com/video/BV1demoAstro01/", "【天文科普】韦伯望远镜是如何看穿星际尘埃拍到创生之柱的？", "ent", "深空观测站", ["天文科普", "天体物理", "纪录片"], "视听节目：【天文科普】韦伯望远镜是如何看穿星际尘埃拍到创生之柱的？ · 创作者：深空观测站 · 内容简介：用近红外与中红外波段对比实验讲解星云尘埃散射原理，适合安静细看。", 780_000, 26),
    (5, 19, "https://www.thepaper.cn/newsDetail_forward_291001", "全球海运供应链季度观察：港口自动化与运价回归理性", "news", "澎湃宏观组", ["宏观经济", "供应链", "商业观察"], "随着新交付集装箱运力逐步投入主干航线，亚欧航线准班率持续修复，长协合同谈判呈现结构性分化。", 150_000, 79),
    (5, 23, "https://weibo.com/hot/1009001", "深夜热议：某品牌发布会现场参数争议引爆评论区骂战", "soc", "热榜速递", ["数码争议"], "震惊！评论区彻底吵翻，双方支持者互相指责参数虚标与营销翻车，焦虑情绪迅速蔓延。", 9_000, 18),
    (5, 23, "https://weibo.com/hot/1009002", "突发八卦传闻盘点：真假难辨的聊天截图疯传", "soc", "吃瓜前线", ["热点快刷"], "多张未经证实的截图在社交平台疯传，网友纷纷围观站队，标题党层出不穷。", 7_500, 15),
    (4, 9, "https://github.com/ggml-org/llama.cpp", "ggml-org/llama.cpp: LLM inference in C/C++ with minimal setup", "edu", "Georgi Gerganov", ["开源项目", "大模型", "系统架构"], "Pure C/C++ quantized inference implementation supporting AVX2, ARM Neon, Vulkan and Metal across desktop hardware with zero external runtime bloat.", 240_000, 76),
    (4, 15, "https://www.xiaoyuzhoufm.com/episode/66f001coffee", "从庄园处理法到手冲水温：一杯干净浅烘咖啡的风味化学", "ent", "风味实验室", ["美食与烹饪", "手冲咖啡"], "视听节目：从庄园处理法到手冲水温 · 创作者：风味实验室 · 内容简介：拆解水洗与厌氧日晒在萃取前中后段的酸质与甜感平衡。", 960_000, 22),
    (4, 20, "https://zhuanlan.zhihu.com/p/690112233", "为什么现代操作系统需要 Per-Monitor V2 高分屏缩放协议", "edu", "图形栈笔记", ["Windows", "系统架构", "产品设计"], "从 Win32 GDI 位图拉伸模糊讲起，逐步解析多显示器不同 DPI 混排下的窗口非客户区重绘与矢量字体栅格化。", 115_000, 46),
    (3, 10, "https://www.reuters.com/technology/semiconductor-packaging-2026/", "Advanced 3D Chiplet Packaging Reshapes Data Center Power Efficiency", "news", "Reuters Tech", ["半导体", "商业观察"], "Foundries are expanding CoWoS and hybrid bonding capacity as interconnect energy per bit overtakes raw transistor scaling as the primary design constraint.", 175_000, 82),
    (3, 16, "https://www.xiaohongshu.com/explore/66trailhikeguide", "川西秋季徒步轻量化装备复盘：三层穿衣法与失温预防清单", "soc", "山野慢行", ["旅行漫游", "运动健身"], "结合高海拔多变天气实测，整理贴身排汗层、抓绒保暖层与硬壳防风层的克重配比及应急路餐热量规划。", 205_000, 84),
    (3, 22, "https://www.youtube.com/watch?v=demoSoundEssay9", "How Studio Ghibli Uses Silence and Ambient Wind to Build Ma (間)", "ent", "Frame by Frame", ["动画与ACG", "影评", "音乐"], "视听节目：How Studio Ghibli Uses Silence and Ambient Wind to Build Ma · 创作者：Frame by Frame · 内容简介：An analytical video essay examining quiet breathing room between action beats in Miyazaki's films.", 640_000, 30),
    (2, 9, "https://tokio.rs/tokio/tutorial/spawning", "Tokio Async Runtime Tutorial: Work-Stealing Scheduler & Task Spawning", "edu", "Tokio Contributors", ["Rust", "系统架构", "并发架构"], "Tasks in Tokio are lightweight non-blocking units scheduled cooperatively across worker threads; blocking syscalls belong on dedicated spawn_blocking pools.", 285_000, 91),
    (2, 14, "https://obsidian.md/Canvas", "Visual Spatial Thinking and Graph Organization Workflows", "tools", "Tools Review", ["产品设计", "效率工具"], "Comparing infinite-canvas spatial layout engines, keyboard-first command palettes, and portable local file formats.", 135_000, 74),
    (2, 17, "https://item.jd.com/1000889911.html", "27英寸 4K 硬件低蓝光显示器护眼参数与色准对比页", "shopping", "数码选品", ["数码评测", "显示器"], "对比 IPS Black 面板对比度、Type-C 反向供电功率以及出厂 ΔE<1.5 校色报告。", 65_000, 58),
    (2, 23, "https://x.com/techdrama/status/19000123", "Outrage Thread: Why Every Framework You Use Is Dead Next Month", "soc", "HotTakeBot", ["标题党"], "Shocking clickbait thread claiming every existing stack is obsolete overnight, sparking 800 angry quote-posts.", 11_000, 20),
    (1, 10, "https://echarts.apache.org/handbook/en/how-to/chart-types/scatter/basic-scatter", "Data Visualization Perception: Encoding Multi-Dimensional Scatter & Rings", "tools", "Visualization Lab", ["前端工程", "产品设计", "数据可视化"], "Effective visual analytics pairs position and area encodings with restrained color palettes and truthful handling of missing observations.", 210_000, 86),
    (1, 15, "https://book.douban.com/review/16003344/", "重读《看不见的城市》：卡尔维诺如何用轻盈结构承载记忆重量", "soc", "纸上漫游", ["书评与阅读", "文学", "历史人文"], "五十五座虚构城市的排列宛如精密的晶体结构，每一次马可·波罗与忽必烈的对话都在提醒我们如何对抗日常感知的麻木。", 140_000, 52),
    (1, 20, "https://www.bilibili.com/video/BV1demoCooking02/", "低温慢煮与美拉德反应：在家复刻焦香多汁的原切牛排科学", "ent", "厨房物理课", ["美食与烹饪", "生命科学"], "视听节目：低温慢煮与美拉德反应 · 创作者：厨房物理课 · 内容简介：用热电偶实测中心温度梯度，解释水分流失率与表面焦化香气分子的生成窗口。", 540_000, 28),
    (0, 9, "https://simonwillison.net/2026/Nov/local-first-sqlite/", "Local-First Personal Software and Why SQLite Sidecars Age Gracefully", "edu", "Simon Willison", ["SQLite", "开源项目", "隐私保护"], "Keeping user-owned data in plain SQLite files alongside disposable full-text and vector sidecars gives decades of durability without cloud lock-in.", 320_000, 94),
    (0, 11, "https://36kr.com/p/299887766", "端侧小模型实用化观察：从跑分竞赛走向克制的垂直场景助手", "news", "36氪深氪", ["大模型", "人工智能", "商业观察"], "相比追求全能聊天，将 2B–7B 级本地量化模型用于结构化信息提纯、隐私文档归类与离线辅助正成为桌面软件的务实方向。", 185_000, 81),
    (0, 14, "https://www.huxiu.com/article/3100221.html", "信息过载时代的饮食隐喻：为什么我们需要给大脑做净菜管理", "news", "认知观察", ["心理学", "产品设计"], "当我们像审视食品配料表一样审视每天刷过的内容，重点不再是禁止休闲，而是分清令人充实的慢消遣与令人疲惫的算法快餐。", 95_000, 44),
    (0, 16, "https://v2ex.com/t/1099881", "分享一套极简 Windows 高分屏双显桌面快捷键与窗口分屏流", "tools", "v2user", ["Windows", "效率工具"], "整理日常高频使用的窗口停靠、无边框应用模式与本地备份脚本配置经验。", 88_000, 75),
    (0, 18, "https://www.theguardian.com/science/2026/sleep-circadian-light", "Morning Daylight and Evening Screen Cadence in Circadian Rhythm Stability", "news", "Science Desk", ["医学健康", "生命科学"], "Controlled longitudinal tracking highlights how late-night rapid context switching elevates cognitive arousal compared with calm long-form reading.", 230_000, 89),
)

_DEMO_NUTRITION_CARDS: Dict[str, Dict[str, Any]] = {
    "https://www.sqlite.org/wal.html": {
        "diet_quality": "whole_food",
        "sodium_level": 6,
        "category": "Learning",
        "refined_tags": ["SQLite", "WAL并发", "检查点机制"],
        "one_line_essence": "清晰阐明了 WAL 追加日志如何让读写事务并发执行，并给出了检查点回写主库的边界条件。",
        "digestion_tip": "原理密度高，适合结合项目本地存储层对照细读。",
    },
    "https://movie.douban.com/review/15800211/": {
        "diet_quality": "whole_food",
        "sodium_level": 14,
        "category": "Entertainment",
        "refined_tags": ["沙丘2", "声场设计", "IMAX构图"],
        "one_line_essence": "从低频声学与几何构图双线切入，解释了大银幕空间感的技术来源，属于高质量审美长文。",
        "digestion_tip": "休闲观影后的绝佳风味延伸，值得慢读品味。",
    },
    "https://www.bilibili.com/video/BV1demoAstro01/": {
        "diet_quality": "whole_food",
        "sodium_level": 8,
        "category": "Learning",
        "refined_tags": ["韦伯望远镜", "红外天文学", "星际尘埃"],
        "one_line_essence": "用直观光学实验展示了中红外波段穿透星云尘埃的物理机制，科普扎实无水分。",
        "digestion_tip": "13 分钟沉浸视听全食，已按观看时长计入深读沉淀。",
    },
    "https://weibo.com/hot/1009001": {
        "diet_quality": "high_sodium",
        "sodium_level": 86,
        "category": "Social",
        "refined_tags": ["参数骂战", "情绪引战"],
        "one_line_essence": "以放大阵营对立为主的争议帖，有效事实极少而情绪煽动浓度极高。",
        "digestion_tip": "典型高钠信息零食，扫一眼核心事实即可划走，无需卷入站队。",
    },
    "https://zhuanlan.zhihu.com/p/690112233": {
        "diet_quality": "whole_food",
        "sodium_level": 10,
        "category": "Learning",
        "refined_tags": ["高分屏DPI", "Win32渲染", "多显示器"],
        "one_line_essence": "梳理了 Windows 多显示器异构缩放演进史与非客户区矢量重绘要点。",
        "digestion_tip": "目前读至 46%，可在空闲时段从饮食回执一键续读完后半部分。",
    },
}


def seed_isolated_demo_database(
    target_db: Optional[Path] = None,
    *,
    now_ms: Optional[int] = None,
    force_reset: bool = True,
) -> Dict[str, Any]:
    demo_db = _assert_safe_demo_path(target_db or default_demo_db_path())
    demo_db.parent.mkdir(parents=True, exist_ok=True)

    if force_reset:
        remove_nutrition_sidecar(demo_db)
        remove_curation_sidecar(demo_db)
        for suffix in ("", "-wal", "-shm", "-journal", ".fts5", ".fts5-wal", ".fts5-shm"):
            Path(str(demo_db) + suffix).unlink(missing_ok=True)

    prev_db = db.DB_PATH
    base_now = int(now_ms if now_ms is not None else time.time() * 1000)
    try:
        db.DB_PATH = demo_db
        schema_path = Path(__file__).resolve().parents[1] / "src" / "hyh" / "schema.sql"
        init_db(schema_path)

        ingest_batch: List[IngestItem] = []
        visit_specs: List[Tuple[str, int, int, Optional[int]]] = []
        day_ms = 86_400_000

        for idx, (days_ago, hour, url, title, channel, author, tags, text, dwell_ms, scroll_pct) in enumerate(_DEMO_ENTRIES):
            item_ts = base_now - days_ago * day_ms - ((18 - hour) * 3_600_000) + idx * 1000
            item_ts = min(base_now - (len(_DEMO_ENTRIES) - idx) * 60_000, item_ts)
            ingest_batch.append(
                IngestItem(
                    url=url,
                    title=title,
                    text=text,
                    ts=item_ts,
                    source="plugin",
                    lang="zh-CN" if any("\u4e00" <= c <= "\u9fff" for c in title) else "en",
                    channel=channel,
                    author=author,
                    tags=tags,
                    meta={"demoSeed": True},
                )
            )
            visit_specs.append((url, item_ts, dwell_ms, scroll_pct))

        inserted, duplicates = insert_items(ingest_batch)

        seeded_curations = 0
        with get_conn() as conn:
            url_to_row = {
                str(r["url"]): (int(r["id"]), str(r["content_hash"] or ""))
                for r in conn.execute("SELECT id, url, content_hash FROM items").fetchall()
            }
            for url, visited_at, dwell_ms, scroll_pct in visit_specs:
                hit = url_to_row.get(url)
                if hit is not None:
                    upsert_page_visit(
                        conn,
                        item_id=hit[0],
                        visited_at=visited_at,
                        active_dwell_ms=dwell_ms,
                        max_scroll_pct=scroll_pct,
                        source="plugin",
                        now_ms=base_now,
                    )
            # Prior-window baseline visits (9-10 days ago) so week-over-week rhythm delta lights up immediately
            prior_baseline_specs = (
                ("https://www.sqlite.org/wal.html", base_now - 10 * day_ms + 3_600_000, 95_000, 52),
                ("https://weibo.com/hot/1009001", base_now - 10 * day_ms + 7_200_000, 8_000, 14),
                ("https://weibo.com/hot/1009002", base_now - 10 * day_ms + 7_212_000, 6_500, 12),
                ("https://x.com/techdrama/status/19000123", base_now - 9 * day_ms + 5_400_000, 9_500, 16),
            )
            for url, visited_at, dwell_ms, scroll_pct in prior_baseline_specs:
                hit = url_to_row.get(url)
                if hit is not None:
                    upsert_page_visit(
                        conn,
                        item_id=hit[0],
                        visited_at=visited_at,
                        active_dwell_ms=dwell_ms,
                        max_scroll_pct=scroll_pct,
                        source="plugin",
                        now_ms=base_now,
                    )

            # Seed Taste Curation gems (starred favorites + Priority-0 human category correction)
            curation_specs = (
                ("https://www.sqlite.org/wal.html", True, None, None, ["WAL并发", "存储内幕"]),
                ("https://movie.douban.com/review/15800211/", True, None, "Entertainment", ["电影声学", "IMAX构图"]),
                ("https://www.youtube.com/watch?v=demoSoundEssay9", True, "deep", None, None),
            )
            for url, starred, dig_override, custom_cat, custom_tags in curation_specs:
                hit = url_to_row.get(url)
                if hit is not None:
                    upsert_item_curation(
                        conn,
                        demo_db,
                        item_id=hit[0],
                        starred=starred,
                        digestion_override=dig_override,
                        custom_category=custom_cat,
                        custom_tags=custom_tags,
                        now_ms=base_now,
                    )
                    seeded_curations += 1

        # Seed sanitized portal feed snacking sessions (separate from curated article archive)
        feed_specs = (
            ("https://weibo.com/", "soc", base_now - 5 * day_ms + 18_000_000, 260_000, 14),
            ("https://www.zhihu.com/", "soc", base_now - 3 * day_ms + 14_400_000, 195_000, 9),
            ("https://x.com/home", "soc", base_now - 1 * day_ms + 19_800_000, 165_000, 11),
        )
        seeded_feeds = 0
        for feed_url, feed_ch, start_ts, f_dwell, f_bursts in feed_specs:
            record_feed_session(
                demo_db,
                url_or_host=feed_url,
                channel=feed_ch,
                started_at=start_ts,
                active_dwell_ms=f_dwell,
                scroll_bursts=f_bursts,
                now_ms=base_now,
            )
            seeded_feeds += 1

        n_conn = _get_nutrition_conn(demo_db, create_if_missing=True)
        seeded_nutrition = 0
        if n_conn is not None:
            for url, card in _DEMO_NUTRITION_CARDS.items():
                hit = url_to_row.get(url)
                if hit is None:
                    continue
                item_id, c_hash = hit
                if not c_hash:
                    c_hash = sha256_hex(normalize_text(url, ""))
                n_conn.execute(
                    """
                    INSERT OR REPLACE INTO item_nutrition (
                        item_id, content_hash, diet_quality, sodium_level, category,
                        refined_tags, one_line_essence, digestion_tip, provider, model, analyzed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item_id,
                        c_hash,
                        card["diet_quality"],
                        card["sodium_level"],
                        card["category"],
                        json.dumps(card["refined_tags"], ensure_ascii=False),
                        card["one_line_essence"],
                        card["digestion_tip"],
                        "demo_sample",
                        "sample-nutrition-v1",
                        base_now,
                    ),
                )
                seeded_nutrition += 1
            n_conn.commit()

        close_nutrition_sidecar(demo_db)
        close_curation_sidecar(demo_db)
        return {
            "db_path": str(demo_db),
            "inserted": inserted,
            "duplicates": duplicates,
            "seeded_nutrition": seeded_nutrition,
            "seeded_curations": seeded_curations,
            "seeded_feeds": seeded_feeds,
        }
    finally:
        db.DB_PATH = prev_db


if __name__ == "__main__":
    result = seed_isolated_demo_database()
    print(json.dumps(result, ensure_ascii=False))
