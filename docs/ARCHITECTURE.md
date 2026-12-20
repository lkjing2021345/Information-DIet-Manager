# 系统架构说明

## 1. 总体拓扑

Information Diet Manager 采用严格的**本机回环优先（Loopback-First）多层架构**。默认状态下所有采集、存储、向量索引、代谢统计与可视化 100% 在用户本机闭环运行：

```text
┌──────────────────────────────────────────────────────────────────┐
│ Chrome Manifest V3 随身信息饮食表扩展 (chrome-extension/)         │
│ - 净菜噪音门禁 (smartFilter) + Readability 正文与多信号标签提纯   │
│ - 可见停留时长与滚动完读率 30s 增量心跳遥测                       │
│ - 当前站点一键免录 + 五档随身食谱 + Shadow DOM 右上角节律胶囊     │
└───────────────┬──────────────────────────────┬───────────────────┘
                │ POST /collect(/visit)        │ GET /diet/pulse
                ▼ (collector_token 只写隔离)    ▼
┌──────────────────────────────────────────────────────────────────┐
│ FastAPI 本机核心服务 (src/hyh/app.py · 127.0.0.1)                 │
│ - LocalAccessMiddleware (回环 IP / Host / Origin / 请求体限流)    │
│ - PKCE S256 配对协调器 & 桌面 45s 一次性免密启动票据兑换器         │
│ - 认知代谢三环 / 24h 节律光谱 / 256d PCA 星图 / 历史共鸣唤醒       │
├──────────────────────────┬───────────────────────────────────────┤
│ SQLite WAL 主库与派生旁路 │ 推理与营养精析层                       │
│ - idm.sqlite3 (主关系库) │ - Tier 1: ONNX Runtime INT8 本地推理   │
│ - <db>.fts5 (全文+向量)  │ - Tier 2: 256d 双语概念嵌入 (开箱默认)  │
│ - <db>.nutrition.sqlite3 │ - 可选旁路: AI 信息营养师 (本机 Ollama │
│ - <db>.credentials.json  │   或用户显式授权的兼容接口 BYOK)        │
└──────────────────────────┴───────────────────┬───────────────────┘
                                               │ 同源托管 / Bearer admin_token
                                               ▼
┌──────────────────────────────────────────────────────────────────┐
│ Spatial Liquid Glass 工作台 & Win32 64 位自举托盘宿主             │
│ - frontend/src/ (代谢舞台 · 饮食回执 · 精修四图 · 840px 消化抽屉) │
│ - scripts/run_desktop.py + windows_bootstrap.ps1 (高分屏原生托盘) │
└──────────────────────────────────────────────────────────────────┘
```

## 2. 核心子系统设计

### 2.1 零信任本机权限与无感配对
- **双角色最小权限**：`collector_token` 仅允许写入页面/访问遥测及读取脱敏食谱脉冲（`/diet/pulse`），严禁读取、导出或删除任何历史记录，亦无权触发或读取 AI 营养师配置；`admin_token` 拥有完整管理与分析权限，仅驻留前端会话内存。
- **扩展 PKCE S256 握手**：扩展通过 Web Crypto 生成随机 `code_verifier` 与 SHA-256 `code_challenge`，经用户在设置中心或 Windows 原生弹窗核对校验码批准后，单次原子兑换 `collector_token`。
- **桌面一次性启动票据**：`run_desktop.py` 生成 45 秒有效、绑定精确回环 `Origin` 的 256-bit 启动票据，通过 `#idm-bootstrap` URL 片段传递并在前端首帧擦除地址栏、单次兑换内存会话。

### 2.2 主库纯净性与派生旁路（Sidecar）架构
- **主库 `idm.sqlite3` 严格保持历史兼容与便携性**：仅存储原始归档记录（`items`）、单调快照修订号（`items_revision`）、256 维嵌入（`embeddings`）、真实停留遥测（`page_visits`）及基础分析历史。`/items` 采用 HMAC 签名快照游标，并发新采集不干扰翻页，删改或恢复时自动递增修订号并以 `409 items_snapshot_expired` 触发干净重读。
- **派生检索旁路 `<db>.fts5`（`search_engine.py`）**：存储碰撞隔离词法索引与向量镜像，融合 BM25 与 256 维余弦相似度执行 Reciprocal Rank Fusion（`RRF, k=60`），单条删除执行 `O(1)` 同步驱逐。
- **派生营养精析旁路 `<db>.nutrition.sqlite3`（`llm_nutrition.py`）**：独立存储可选 AI 信息营养师生成的结构化「信息营养成分表」（按 `item_id` 与 `content_hash` 绑定缓存），随记录单删、清空与替换恢复同步清理，绝不污染主库便携备份契约；接口密钥单独存放于 NTFS 私有 DACL 保护的 `<db>.llm_config.json`，且读取接口永不回传明文密钥。

### 2.3 三级语义与信息营养分析体系
1. **Tier 1（本地量化神经推理）**：检测到 `<数据目录>/models/` 下的 `.onnx` 模型且已安装 `onnxruntime` 时，调用 C++ `CPUExecutionProvider` 与零 PyTorch `LightweightTokenizer` 执行毫秒级嵌入与分类。
2. **Tier 2（零外部依赖开箱引擎）**：默认启用 256 维中英双语概念嵌入器（`hybrid-concept-v2`）与本地实验统计管线（`local_analysis_pipeline.py`），无需下载模型即可支撑全部四张 Bento 图表、256D 星图聚焦与跨语言检索。
3. **可选异步增强层（AI 信息营养师 `llm_nutrition.py`）**：默认关闭；支持一键探测并连接**本机离线 Ollama**（`127.0.0.1:11434`，零云端外发），或经用户显式勾选外发知情开关后连接自定义 HTTPS OpenAI 兼容接口（并阻断非回环明文 HTTP 与内网私网 SSRF 地址），对深读/待续读文章输出食材成色、情绪盐分、一句话精粹与消化建议。

### 2.4 零门槛自举与便携分发体系
- **双击自举启动（`Start-IDM-Desktop.bat` + `scripts/windows_bootstrap.ps1`）**：自动按优先级探测便携内置 Python（`runtime/python`）、项目虚拟环境（`.venv`）或系统 Python 3.12，首次运行自动完成哈希锁依赖安装、前端产物校验与本机健康自检。
- **独立便携包构建（`scripts/build_portable_windows.py`）**：一键组装内嵌官方 Windows AMD64 Embeddable Python 3.12、锁定依赖轮子、预编译前端静态资源与纯净 Chrome 扩展目录的免安装 `.zip` 发行包及 SHA-256 校验文件。

## 3. 分层验证体系

- **仓库卫生门禁**：`python scripts/check_repository_hygiene.py`
- **Python 契约、算法与脚本回归**：`python -m pytest src/hyh/tests src/lsj/tests scripts/tests -q`
- **桌面一体化无头自检**：`python scripts/run_desktop.py --headless-check`
- **扩展单元与真实 Chromium MV3 E2E**：`node --test chrome-extension/tests/*.test.cjs` 与 `npm --prefix chrome-extension run test:e2e`
- **前端单元、生产构建与真实 Chromium 生命周期 E2E**：`npm --prefix frontend test`、`npm --prefix frontend run build`、`npm --prefix frontend run test:e2e`
