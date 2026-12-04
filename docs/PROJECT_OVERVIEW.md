# Information Diet Manager 项目概览

## 一句话定位

Information Diet Manager 是一款**本地优先（Local-First）、零云端上传的认知代谢与信息饮食管理软件**，面向 Windows 桌面端与 Chrome 浏览器运行，帮助用户从“被动刷屏”转向“可量化、可检索、可温和干预的主动认知管理”。

系统由 **Chrome Manifest V3 阅读与注意力感知扩展（含灵动岛温和呼吸胶囊）**、**FastAPI + SQLite WAL/FTS5 本地数据与混合检索引擎**、**端侧 ONNX Runtime / 256 维双语语义推理管线**、**Spatial Liquid Glass（空间液态玻璃）前端工作台**与 **Windows 64 位高分屏系统托盘宿主**组成。

## 核心能力矩阵

1. **双通道无感采集与实时温和守护（Chrome MV3）**
   - 提取可见 HTTP/HTTPS 页面标题与净化正文摘要（自动剥离表单、密码页、可编辑区与敏感令牌参数），支持离线退避队列。
   - 独立追踪单调时钟可见阅读停留时长（`active_dwell_ms`）、最大滚动完读深度（`max_scroll_pct`）与 30 秒增量心跳。
   - 内置 Shadow DOM 隔离的**灵动岛温和呼吸胶囊**：当处于“深度攻坚/睡前降噪”饮食模式偏离或近 10 分钟高频碎片跳切时，在网页右上角静默浮现毛玻璃微光提醒，支持一键静默 25 分钟。
2. **毫秒级混合检索与认知代谢引擎（FastAPI + SQLite + 256d Vectors）**
   - 派生 `.fts5` 双索引（词法 BM25 + 精确子串 Trigram）与 256 维中英双语概念向量（`hybrid-concept-v2` / 可选 INT8 `.onnx`）RRF 混合检索，支持零字符重合跨语言语义召回与 `O(1)` 手术刀级单条物理擦除。
   - 实时计算**认知代谢三环**（实测深层精读信号、实测抗碎片定力、实验性 256 维跨界视野熵）、**24 小时昼夜节律光谱**、**256 维 PCA 真实语义星云图**与**历史遗珠共鸣唤醒**。
3. **Apple visionOS 级空间液态玻璃工作台与零粘贴桌面体验**
   - 模块化组件架构：三层折射毛玻璃、60fps 生物节律微粒光场、非对称 Bento 布局、`Ctrl+K` 光学命令面板、60 秒正念呼吸校准舱与四栏偏好设置中心。
   - Windows 64 位原生托盘宿主支持高分屏（Per-Monitor V2 DPI）、无边框桌面窗口一次性免密解锁、托盘右键饮食处方快切，以及浏览器扩展 PKCE S256 一键握手配对。

## 实验性边界与诚实披露

- 页面主表按规范化 URL 去重，访问次数与停留时长由 `page_visits` 独立记录；未发生实测停留时绝不伪造百分比。
- 文本分类、情绪倾向、相邻相似度与语义视野熵均明确标记为**实验性统计（Experimental）**，仅供个人阅读回顾与自我觉察，不构成临床、医疗或心理学诊断。
- 本地 SQLite 数据库与导出的明文 JSON 备份依赖操作系统当前用户目录 NTFS ACL 保护，暂未内置静态透明加密，亦不防御同机同用户权限恶意进程。

## 组件目录速览

```text
chrome-extension/     Chrome MV3 扩展（采集队列、PKCE 配对、注意力遥测、Shadow DOM 灵动岛胶囊）
frontend/             Vue 3.5 + Vite 8 + ECharts 6 空间液态玻璃工作台
src/hyh/              FastAPI 编排、安全边界、FTS5+向量混合检索、注意力与认知代谢引擎
src/lsj/              兼容词典/TF-IDF 与可选模型训练评估工具链
scripts/              Windows 64 位系统托盘宿主、后端启动器、ONNX 导出、性能基准与依赖门禁
docs/                 系统架构、路线图、安全恢复契约与历史质量归档
```

进一步细节请参阅 [系统架构](ARCHITECTURE.md)、[演进路线图](ROADMAP.md) 与 [API 契约](../src/hyh/CONTRACT.md)。
