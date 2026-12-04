# 系统架构说明

## 1. 总体拓扑

Information Diet Manager 采用严格的**本机闭环（Loopback-Only）多层架构**，所有采集、存储、向量索引与可视化均在用户本机完成：

```text
┌────────────────────────────────────────────────────────┐
│ Chrome Manifest V3 扩展 (chrome-extension/)             │
│ - Readability 净化提取 + 离线退避队列                    │
│ - 可见停留/完读率 30s 心跳遥测                           │
│ - PKCE S256 一键配对 + Shadow DOM 灵动岛温和呼吸胶囊      │
└───────────────┬──────────────────────────┬─────────────┘
                │ POST /collect(/visit)    │ GET /diet/pulse
                ▼ (collector_token)        ▼
┌────────────────────────────────────────────────────────┐
│ FastAPI 本机核心服务 (src/hyh/app.py · 127.0.0.1)       │
│ - LocalAccessMiddleware (回环 IP / Host / Origin 校验) │
│ - PKCE 配对协调器 & 桌面 45s 一次性免密兑换器            │
│ - 注意力聚合 / 认知代谢三环 / 256d PCA 星云 / 遗珠唤醒   │
├──────────────────────┬─────────────────────────────────┤
│ SQLite WAL + 派生索引 │ 端侧推理层 (local_inference.py)  │
│ - items / page_visits│ - ONNX Runtime INT8 C++ 推理    │
│ - embeddings (256d)  │ - 零 PyTorch 快速分词器           │
│ - <db>.fts5 双全文表  │ - 内置 256d 双语正交概念嵌入器   │
└──────────────────────┴───────────────┬─────────────────┘
                                       │ 同源托管 / REST API (admin_token 仅驻留内存)
                                       ▼
┌────────────────────────────────────────────────────────┐
│ Spatial Liquid Glass 工作台 & Win32 64 位托盘宿主       │
│ - frontend/src/ (Bento 栅格 · 呼吸微粒场 · Ctrl+K 中心) │
│ - scripts/run_desktop.py (Per-Monitor V2 DPI 原生托盘)  │
└────────────────────────────────────────────────────────┘
```

## 2. 核心子系统设计

### 2.1 零信任本机权限与无感配对
- **双角色最小权限**：`collector_token` 仅允许写入页面/访问遥测及读取脱敏饮食处方脉冲（`/diet/pulse`），严禁读取、导出或删除任何历史记录；`admin_token` 拥有完整管理与分析权限，仅驻留前端会话内存。
- **扩展 PKCE S256 握手**：扩展通过 Web Crypto 生成随机 `code_verifier` 与 SHA-256 `code_challenge`，经用户在设置中心或 Windows 原生弹窗核对 6 位校验码批准后，单次原子兑换 `collector_token`。
- **桌面一次性启动票据**：`run_desktop.py` 生成 45 秒有效、绑定精确回环 `Origin` 的 256-bit 启动票据，通过 `#idm-bootstrap` URL 片段传递并在前端首帧擦除地址栏、单次兑换内存会话。

### 2.2 存储、混合检索与认知代谢计算
- **快照游标一致性**：`/items` 采用 HMAC 签名快照游标，并发新采集记录不干扰当前翻页；发生删除或恢复时递增 `items_revision` 并返回 `409 items_snapshot_expired` 触发干净重读。
- **混合搜索引擎（`search_engine.py`）**：结合主库、派生 `<db>.fts5`（词法 BM25 + Trigram 精确子串）与内存 `float32` 归一化向量矩阵执行 Reciprocal Rank Fusion（RRF），单条删除执行 `O(1)` 手术刀同步擦除。
- **认知代谢与星云（`cognitive_metabolism.py`）**：
  - 实测注意力环（`deep_signal`、`focus_calm`）严格基于 `page_visits` 中 `active_dwell_ms > 0` 的真实测量计算；
  - 视野熵环（`perspective_entropy`）利用代数恒等式在 $O(N \cdot D)$ 时间内计算全体向量成对余弦离散度与频道香农熵；
  - 语义星云通过确定性中心化 SVD 提取前两主成分（符号规范化至 `[-1, 1]`），自动标出跨频道/跨域名高共鸣星桥。

### 2.3 端侧轻量 AI 三级架构
1. **Tier 1（高性能量化神经推理）**：检测到 `<数据目录>/models/` 下的 `.onnx` 模型且已安装 `onnxruntime` 时，调用 C++ `CPUExecutionProvider` 与零 PyTorch `LightweightTokenizer` 进行毫秒级嵌入与分类。
2. **Tier 2（零外部依赖开箱引擎）**：默认启用 256 维中英双语勾股子空间嵌入器（`hybrid-concept-v2`，64 维词边界概念锚点 + 192 维多粒度字符哈希投影）与本地实验统计管线（`local_analysis_pipeline.py`）。
3. **Tier 3（兼容扩展层）**：保留 `src/lsj/` 离线训练、评估与多格式报告导出能力。

## 3. 分层验证体系

- **Python 契约与算法回归**：`python -m pytest src/hyh/tests src/lsj/tests scripts/tests -q`
- **桌面一体化无头自检**：`python scripts/run_desktop.py --headless-check`
- **扩展单元与真实 Chromium MV3 E2E**：`node --test chrome-extension/tests/*.test.cjs` 与 `npm --prefix chrome-extension run test:e2e`
- **前端单元、生产构建与真实 Chromium 生命周期 E2E**：`npm --prefix frontend test`、`npm --prefix frontend run build`、`npm --prefix frontend run test:e2e`
