<div align="center">

# Information Diet Manager

> ***“Manage the information you take in every day just like you manage your diet.”***  
> **像管理日常饮食一样，管理你每天摄入的信息。**

无论是硬核文章、深度影评、兴趣攻略还是日常资讯——不以“是不是在学习”论高低，<br/>只帮你看清吃进脑子里的是**细嚼慢咽的原切好内容**，还是刷完只剩空虚烦躁的**超加工碎片零食与情绪高盐垃圾**。

[![Platform](https://img.shields.io/badge/平台-Windows%2010%2F11-0078D6?style=flat-square)](#3-分钟装好跑起来)
[![Browser](https://img.shields.io/badge/扩展-Chrome%20MV3-10B981?style=flat-square)](#3-分钟装好跑起来)
[![Privacy](https://img.shields.io/badge/隐私-100%25%20本地运行-38BDF8?style=flat-square)](#隐私与统计边界)
[![Search](https://img.shields.io/badge/检索-SQLite%20FTS5%20%2B%20256D%20向量-818CF8?style=flat-square)](#它能帮你做什么)

[为什么做它](#为什么做它) · [核心功能](#它能帮你做什么) · [界面速览](#界面速览) · [3 分钟上手](#3-分钟装好跑起来) · [隐私与边界](#隐私与统计边界) · [开发者折叠区](#开发者与进阶文档)

</div>

<br/>

![Information Diet Manager 主舞台与 256 维语义共鸣星图](docs/assets/showcase-observatory-dark.png)

---

## 为什么做它

查资料顺手开了十几个标签页，回过神来已经在热搜和短视频里泡了半小时；收藏夹塞满“稍后阅读”，却再也没打开过；翻看浏览器自带的历史记录，满屏只有冷冰冰的时间戳和标题，根本分不清哪篇认真读完过、哪篇只是点开三秒就关掉了。

我们每天都能在手表上看到步数、心率和卡路里，唯独对大脑每天吃进去的信息毫无概念。

**Information Diet Manager** 是一套完全运行在你自己电脑上的桌面小工具（Windows 托盘程序 + Chrome 扩展）：不需要注册账号，不往任何云端传数据。扩展在后台静默记下前台页面的停留时长与阅读进度，工作台把它们整理成直观的图表、语义星图和消化胶囊。

---

## 它能帮你做什么

### 1. 看清今天是“读进去了”，还是“光划过去了”
主页顶部的**认知代谢三环**直接根据前台停留时长、短促跳切比例和阅读话题分布计算得出，并自动对比上一周期的**周环比节律变化**；右侧配有一条支持逐小时悬停读数的 **24 小时阅读节律光谱**，几点钟最容易陷入碎片狂刷、哪个时段最能沉下心读长文，一眼就能对上号。紧接着展开一张**信息饮食简报回执**，把半途未读完的长文、跨界共鸣桥、深读主力站点与瀑布流零嘴时长列成可点击磁贴，并支持一键复制 Markdown 周报或生成本地分享签。

### 2. 把读过的文章连成一片 256 维语义星图
每篇归档网页都会生成一组 256 维双语语义向量，投射成主页右侧的**语义共鸣星图**。
- **跨界连线**：不同网站或不同主题但内容暗合的文章，会用青色虚线连起“共鸣桥”。
- **按主题聚焦**：点击左侧圆环上的任意扇区（如「学习」或「工具」），星图会高亮该主题下的全部星点并展开文章标题，同时标出与它相连的跨领域文章；点任意一颗星，就能直接在右侧抽屉定位原文。

### 3. 会“消化”的阅读足迹，支持私房星标与口味纠偏
打开右侧阅读足迹抽屉，所有归档页面会自动按阅读深度归入多档视角，也允许你随时动手修正：
- **私房好菜（`★`）与手工标记已读完**：遇到值得一读再读的影评、技术长文或播客，点亮星标即可收入「私房好菜」并在历史共鸣回顾中优先唤醒；已离线读完的长文也可一键标为已消化；
- **深读沉淀 & 待续读 & 浅层掠影**：停留够久、滚到底部的长文标上翠绿色完读进度条；读了三五分钟停在半截（例如 `读至 62%`）的文章留着下次接着看；点开十来秒就划走的碎片页面自动折叠成窄条，不占视线；
- **品味策展纠偏闭环**：对机器分错类的页面，可直接在卡片内一键修正分类或补充自定义标签，修正结果会实时覆盖全库实验统计，并支持单独导出为「人工精标黄金样本集」用于本地模型微调；
- **双向动态标签**：切换分类或点选多个 `#标签` 时，顶部三色消化条、累计阅读时长与可用标签计数都会实时联动；点一下「双列画廊」还能展开成 `840px` 宽屏卡片墙。

### 4. 旧文自动唤醒 & `Ctrl+K` 即输即搜
- **历史共鸣回顾**：今天读到一篇新文章，主页会自动从几天前的旧归档里翻出内容呼应的旧文——哪怕一篇是中文博客、一篇是英文文档，也能靠双语向量对上。
- **顶部搜索幕布**：在任何界面按下 `Ctrl+K`（或 `⌘K`）拉下顶部通栏搜索框，支持精确筛选、BM25 全文匹配、256 维语义相近检索以及 RRF 混合排序，输入满两个字即实时预览结果。

### 5. 随身信息饮食表、瀑布流双账本与可选 AI 信息营养师
- **净菜自动免录 & 瀑布流零嘴双账本**：扩展默认跳过搜索引擎结果页与登录结算页；遇到微博、知乎首页、B 站推荐页或 X 时间线等无限下拉信息流时，**绝不抓取网页正文塞进归档库**，而是仅将脱敏域名、前台停留时长与连刷次数记入独立的「零嘴节律账本」；对 Bilibili、YouTube、小宇宙等音视频节目页则专门提纯视频简介与创作者元信息，并按实测观看时长识别「视听深看」。
- **随身饮食表弹窗**：点开浏览器右上角扩展图标，一眼看清当前站点处于「正常收录」「净菜自动跳过」还是「不记录此站」，支持**一键将当前站点加入/移出免记录名单**、**一键直达本地工作台**，以及随时切换「均衡膳食 / 原切深读 / 风味漫游 / 低钠清淡」四档食谱；遇到连续快刷或偏离食谱时，页面右上角只会轻轻浮出一枚节律胶囊提醒，绝不粗暴锁死网页。
- **可选 AI 信息营养师（本机离线 Ollama / BYOK）**：默认完全关闭；需要更细腻的长文剖析时，可在「偏好设置 → 分析与引擎」一键连接**本机离线 Ollama 模型**（零数据上云）或填入自定义兼容接口密钥，为深读与待续读文章生成结构化「信息营养成分表」（食材成色、情绪盐分、一句话核心精粹与消化建议）。

---

## 界面速览

> 以下截图均由本地合成测试数据渲染，不含任何真实个人浏览记录。支持「深空黑曜」与「晨光浅色」双主题切换。

| 晨光浅色 · 信息饮食回执与精修四图总览 | 单主题 256 维星群聚焦与跨界共鸣桥 |
| :---: | :---: |
| ![晨光浅色总览与饮食回执](docs/assets/showcase-receipt-light.png) | ![单主题星群聚焦](docs/assets/showcase-constellation-light.png) |
| **`840px` 双列消化画廊 · 完读进度与动态标签联动** | **`Ctrl+K` 顶部搜索幕布 · 混合检索实时预览** |
| ![双列消化画廊](docs/assets/showcase-digestion-gallery.png) | ![顶部搜索幕布](docs/assets/showcase-curtain-search.png) |

---

## 3 分钟装好跑起来

当前版本面向 **Windows 10 / 11（64 位）+ Chrome 浏览器**。不需要下载几个 G 的机器学习模型，开箱就能跑满全部图表和检索。

### 方式一：双击一键自举启动（推荐）

1. 确保电脑已安装 **Python 3.12**（如果直接下载包含 `runtime\python` 的**免安装便携版压缩包**，连 Python 和 Node.js 都无需安装）；
2. 直接双击仓库根目录下的 **`Start-IDM-Desktop.bat`**：
   - 首次运行时会自动创建 `.venv`、按 SHA-256 哈希锁安装最小依赖、校验前端静态资源并完成本机健康自检；
   - 右下角系统托盘会驻留图标，并自动弹出已完成免密解锁的信息饮食工作台（首日收录满 5 篇即可一键点亮饮食图谱）。
3. **零污染先睹为快（可选）**：若想在挂载浏览器扩展前先交互体验完整的多日 256 维共鸣星图、饮食回执与营养成分表，直接双击 **`Start-IDM-Demo.bat`**（或执行 `python scripts/run_desktop.py --demo`）——它会在系统临时目录独立开辟演示沙盒，绝不触碰或污染你的个人数据库。

### 方式二：命令行手动初始化（适合开发者）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/locks/installer.txt
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/locks/runtime-windows-py312.txt
.\.venv\Scripts\python.exe scripts/run_desktop.py
```

### 第二步：挂上 Chrome 随身信息饮食表扩展

1. 在 Chrome 地址栏输入 `chrome://extensions/`，打开右上角**开发者模式**；
2. 点击**加载已解压的扩展程序**，选中项目下的 `chrome-extension` 文件夹（也可右键右下角托盘图标 → 点击**「打开浏览器扩展目录」**直接定位）；
3. 点击浏览器右上角扩展图标，点一下**「一键握手配对本机工作台」**并在弹出的系统确认框点「是」，再点右上角「开启」即可。

---

## 隐私与统计边界

把浏览记录交给软件是一件需要信任的事，所以我们把边界定得很死：

- **数据只留在本地**：SQLite 数据库与凭证默认保存在当前 Windows 用户的 `%LOCALAPPDATA%\InformationDietManager\` 目录下，后端服务仅监听本机回环地址 `127.0.0.1`，不联网上传，也不提供公网访问接口。你可以在右上角「偏好设置 → 数据与备份」中随时导出带 SHA-256 校验的 JSON 备份、删除单条记录或清空整库。
- **采集克制且权限隔离**：扩展新装默认关闭；开启后只记录可见的顶层 HTTP/HTTPS 页面，自动跳过无痕窗口、本地开发地址、含密码输入框的页面以及你列入黑名单的域名（建议把邮箱、网银和内部后台加进去），正文最多截取前 1,000 字符并剔除表单区域。扩展使用的采集凭证只有“写入”权限，无法读取、导出或删除已有数据库内容。
- **统计坦诚，不装神弄鬼**：停留时长与滚动深度来自浏览器实测；而主题分类、情绪倾向、相邻同质度与 256 维向量投影均明确标为**实验统计**（支持零重依赖直接运行，也支持通过 `scripts/export_onnx_models.py` 自行挂载本地 INT8 `ONNX` 模型）。样本不足 5 条或某天没有观测数据时直接留白，绝不拿 `0%` 硬凑平滑曲线，也不构成任何心理状态或临床意义上的“健康诊断”。

---

## 开发者与进阶文档

当前版本处于本地开发预览阶段（Windows + Chrome 首要支持，跨平台兼容、逐站细粒度授权与真实模型准确率验收仍在持续完善中）。

<details>
<summary><strong>🛠️ 我想改代码、单独联调前后端或跑自动化测试（点击展开）</strong></summary>

<br/>

**分离启动后端与前端开发服（热更新联调）：**

```powershell
# 终端 1：仅启动本机 API 服务（默认监听 http://127.0.0.1:8000）
.\.venv\Scripts\python.exe scripts/run_backend.py

# 终端 2：启动 Vite 前端开发服（固定 5173 端口）
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --strictPort
```

> 分离模式下，首次启动后端会在 `%LOCALAPPDATA%\InformationDietManager\idm.credentials.json` 生成本机密钥文件（终端只打印路径，不打印密钥明文）。打开该文件，把 `admin_token` 粘贴进网页右上角齿轮的「本机连接」即可解锁。需要作废旧密钥时，先停止服务再运行 `.\.venv\Scripts\python.exe scripts/rotate_local_keys.py`。

**运行本地契约单测与真实浏览器 E2E 测试（全部使用临时库与合成数据，不碰个人库）：**

```powershell
# 1. 仓库卫生门禁与 Python 后端测试套件
.\.venv\Scripts\python.exe scripts/check_repository_hygiene.py
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements/locks/test-windows-py312.txt
.\.venv\Scripts\python.exe -m pytest src/hyh/tests src/lsj/tests scripts/tests -q

# 2. Chrome 扩展单测与 Playwright 端到端测试
node --test chrome-extension/tests/*.test.cjs
npm ci --prefix chrome-extension
Push-Location chrome-extension; npx playwright install chromium --no-shell; Pop-Location
$env:IDM_TEST_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
npm --prefix chrome-extension run test:e2e

# 3. 前端单测、生产构建与 Playwright 浏览器验收
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run test:e2e

# 4. 构建免安装 Windows 64 位便携发行包（输出至未跟踪的 build/portable/）
.\.venv\Scripts\python.exe scripts/build_portable_windows.py
```

</details>

如果你对底层实现、数据口径或安全细节感兴趣，可以继续翻阅这些文档：

- [项目概览](docs/PROJECT_OVERVIEW.md) — 产品定位、完整能力清单与当前限制
- [检索质量与万级规模实测基准](docs/BENCHMARKS.md) — 双语语义召回率、分类 F1 与 10,000 篇归档 P95 延迟实测数据
- [系统架构](docs/ARCHITECTURE.md) — Chrome 扩展、FastAPI、SQLite 与实验分析管线如何协作
- [数据与展示契约](docs/display-data-contract.md) — 游标分页快照、缺失值留白与有效样本量披露规则
- [安全边界与恢复说明](docs/local-security-and-recovery.md) — 双密钥隔离、备份恢复事务与旧版数据迁移方法
- [API 契约](src/hyh/CONTRACT.md) · [迭代路线图](docs/ROADMAP.md) · [协作规范](AGENTS.md)
