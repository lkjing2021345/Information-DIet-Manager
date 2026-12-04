# Information Diet Manager 前端（Spatial Liquid Glass 架构）

基于 **Vue 3.5 + Vite 8 + ECharts 6** 构建的本地认知代谢与信息饮食工作台。严格区分实测阅读记录/停留指标与按需运行的实验性统计，管理密钥仅驻留当前页面内存。

## 核心界面与组件架构

```text
src/
├── App.vue                                  # 主舞台编排、快捷键监听与会话生命周期
├── styles/liquid-glass.css                  # Apple visionOS 级三层折射高光毛玻璃与鼠标聚光灯材质系统
├── i18n/messages.js                         # 中英双语词条、光学色板与四种认知饮食处方定义
├── components/
│   ├── AmbientParticleField.vue             # 60fps 数据驱动生物节律极光与景深微粒流（失焦/省电自动休眠）
│   ├── CognitiveMetabolismStudio.vue        # 认知代谢同心三环、24H 昼夜节律光谱、饮食处方船坞与历史遗珠胶囊
│   ├── MindfulBreathingOverlay.vue          # 60 秒正念呼吸降噪舱（4s 吸气 · 2s 屏息 · 6s 呼气光学花瓣引导）
│   ├── SpotlightModal.vue                   # Ctrl+K / ⌘K 全局光学检索（快照/RRF 混合/256d 向量/BM25）与快捷指令中心
│   ├── PreferencesModal.vue                 # 四栏偏好设置（连接与 PKCE 握手 · 外观光学 · 引擎遥测 · 数据保险箱）
│   └── RecordsDrawer.vue                    # 右侧阅读足迹滑出抽屉（焦点约束、阅读时长/完读率徽章与快照游标分页）
├── cyber-charts.js                          # 非对称 Bento 四图引擎（含 256 维 PCA 真实语义星云投影与跨界星桥）
├── dashboard-data.js                        # 严格响应校验、时区对齐与缺失值保护适配器
└── local-api.js                             # 仅回环地址、内存态 Bearer 鉴权与桌面一次性免密兑换客户端
```

## 启动方式

推荐直接使用根目录的一体化桌面启动器（`python scripts/run_desktop.py` 或 `Start-IDM-Desktop.bat`），支持自动编译前端与一次性免密内存解锁。

独立前端开发调试：

```powershell
npm ci
npm run dev -- --host 127.0.0.1 --strictPort
```

## 数据诚实性与交互原则

- **零伪造指标**：未采集到阅读停留流水时，代谢环诚实显示待采集状态；缺失日度观测保留真实空缺（`connectNulls: false`），合法 `0%` 原样保留。
- **渐进式披露**：首屏呈现高信噪比认知脉搏与代谢三环；完整样本覆盖率、时间窗边界与统计口径通过 `ⓘ 口径与溯源` 按需展开。
- **安全隔离**：`admin_token` 不写入 `localStorage`、`sessionStorage`、Cookie 或 URL；断开连接或收到 `401` 时立即中止在途请求并清空私有视图。

## 验证命令

```powershell
npm test
npm run build
# 设置隔离 Python 解释器后运行真实 Chromium 端到端测试：
$env:IDM_TEST_PYTHON = (Resolve-Path ..\.venv\Scripts\python.exe).Path
npm run test:e2e
```
