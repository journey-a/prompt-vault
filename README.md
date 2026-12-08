# 提示词库 PromptVault

把散落各处的有效提示词，变成**可检索、可复用、可迭代**的私人资产。

一个开箱即用的本地提示词管理工具，串起一条完整闭环：

> **收集 → 结构化 → 存储 → 语义检索 → 使用反馈 → 版本迭代**

---

## 快速开始

环境：Python 3.10+（依赖见 `requirements.txt`），建议使用独立虚拟环境或 conda 环境。

> **注意 ChromaDB 版本**：`1.4.1` 的 Rust 绑定在执行 `add()` 时会原生崩溃（`0xC0000005`），请确保安装 `chromadb>=1.5.9`。

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 准备配置
cp .env.example .env             # 然后按需编辑 .env（见下方「配置」）

# 3. 启动后端（前端已同源挂载，无需单独启动）
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

启动后访问 **http://127.0.0.1:8000/app** 即可使用。

> 首次启动需加载本地 BGE 模型（约 1.3GB），耗时约 50 秒，属正常现象。

**自检**：`python scripts/smoke_test.py`，应看到 `通过 86/86 项检查`（跑在临时库上，不碰真实数据）。

---

## 配置（.env）

| 配置项 | 作用 |
|---|---|
| `EMBEDDING_MODEL` | 本地 BGE 中文模型路径；加载失败自动降级为纯哈希，功能不中断 |
| `VECTOR_BACKEND` | `chromadb`（默认）或 `numpy`，通过 `core/factory.py` 真正切换 |
| `DEEPSEEK_API_KEY` | 填入后启用 AI 抽变量/优化；留空降级到本地规则引擎 |
| `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL` | 接口地址与模型名，改这里即可切 DeepSeek 官方 / 火山方舟 Ark / OpenAI / 本地 Ollama（兼容 OpenAI 协议即可） |
| `API_TOKEN` | 部署公网时必填；留空时 API 仅允许本机回环访问 |
| `CORS_ORIGINS` | 跨域白名单，默认只放行本机 |
| `BM25_ENABLED` | 第二路关键词召回开关，`false` 则退化为单路向量检索 |
| `RRF_K` / `RRF_W_DENSE` / `RRF_W_BM25` | RRF 融合常数与两路权重，默认 60 / 1.0 / 1.0 |

> **关于 `EMBEDDING_MODEL`**：可以填本地模型目录的绝对路径（自动直接加载），也可以填 HuggingFace 模型名（如 `BAAI/bge-large-zh-v1.5`，首次运行会联网下载）。留空则用默认的 `BAAI/bge-large-zh-v1.5`；加载失败会自动降级为纯哈希模式，功能不中断，只是检索精度下降。

---

## 界面功能

| 页面 | 能做什么 |
|---|---|
| 检索 | 描述需求即可，双路召回 + RRF 融合；每条显示命中来源（双路/语义/关键词）及名次；点「我用了」才记录使用次数 |
| 库 | 按**五大分类**（办公沟通 / 学习写作 / 求职面试 / 编程开发 / 决策生活）筛选；按任务分组展示变体 |
| 录入 | 任务名 + 变体名 + 分类（单选）+ 标签（**点选已有或输入新增**）+ 正文；「AI 帮我完善」只做抽变量和优化建议，不插手标签 |
| 统计 | 标签分布、最近采用、使用/评分汇总 |
| 导出 | 导出 Markdown 备份、导入 JSON |

### 界面截图

**检索页** —— 输入意图，混合检索返回匹配结果（百分比 = 双路融合匹配度，旁边标注语义/关键词名次）：

![检索页](docs/screenshots/search.png)

**库页** —— 五大分类筛选 + 按任务分组的变体卡片：

![库页](docs/screenshots/library.png)

**录入页** —— 分类下拉单选 + 标签点选/新增，右侧 AI 面板只做抽变量与优化建议：

![录入页](docs/screenshots/create.png)

**统计页** —— 提示词/任务/总使用/平均评分汇总，标签分布，最近采用：

![统计页](docs/screenshots/stats.png)

### 五大分类

提示词按使用场景分为五类，用标签承载（非硬性层级）：

| 分类 | 覆盖 |
|---|---|
| 办公沟通 | 周报、会议纪要、邮件润色、催进度、委婉拒绝、PPT 大纲 |
| 学习写作 | 费曼讲解、语气改写、术语翻译、读书笔记、长文提炼 |
| 求职面试 | 简历优化、自我介绍、STAR 面试、谈薪、JD 拆解 |
| 编程开发 | 代码审查、SQL 生成、Bug 排查、重构、测试用例、API 设计 |
| 决策生活 | 方案对比、行程规划、砍价、菜谱、决策梳理 |

---

## 数据模型

### 三层结构：任务 / 变体 / 事件

只有一条提示词时，「任务」和「提示词」是一回事。但真实使用里同一个任务必然有多个版本——给老板看的周报要结论前置、风险单列；给团队同步的周报要强调阻塞点；自己存档的要保留细节。这不是三个任务，是**一个任务下的三个变体**。

| 层 | 字段 | 为什么需要 |
|---|---|---|
| 任务 | `task_id`（可读 slug）、`tasks.name`（显示名） | 稳定的分组键。用自由文本分组不可靠：这周写「周五整理周报」、下周写「周末补周报」，系统没法判断是同一个任务 |
| 变体 | `variant`（变体身份）、`when_to_use`（适用条件） | `when_to_use` 是用户在多条候选间做选择的**唯一依据**，比分更可信 |
| 事件 | `adoption_events`（entry_id / task_id / query / action / 时间） | `usage_count` 只能回答"用了多少次"，回答不了"什么 query 下选了哪个变体"，后者才是调整排序权重的依据 |

两个约束：

- **`(task_id, variant)` 唯一**：同一任务下不允许两个同名变体，否则库会退化。用部分索引实现（`WHERE task_id <> ''`），避免挡住历史数据。
- **`name` 不再承担唯一性**：名字可重复，展示用「任务 · 变体」，定位用 `entry_id`，分组用 `task_id`。

`usage_count` 由事件聚合得出，不再是独立计数器。

---

## 架构与设计说明

```
                                  ┌──> 路1 稠密向量 (BGE 1024 + bigram 512)
用户查询 ──> FastAPI /api/search ──┤                         └──> ChromaDB ──> data/chroma/
                                  ├──> 路2 BM25 (jieba 分词)  └──> 内存索引
                                  │
                                  └──> RRF 按名次融合 ──> top_k 结果（带来源标记）
                                             │
FastAPI 其余路由 ──> PromptStore (SQLite) ───┤
                                             └──> Intelligence (DeepSeek / 本地规则)
```

**设计 1：SQLite 存结构化数据，向量索引用明文文件。**
SQLite 负责准确 CRUD 和并发安全；向量索引只负责召回，可随时从 SQLite 重建。职责分离，重建索引不需要迁移数据。

**设计 2：混合向量 = BGE 中文稠密向量 + 中文字符 bigram 哈希。**
稠密部分用本地 `BAAI/bge-large-zh-v1.5`（1024 维，C-MTEB 中文第一梯队），查询加指令前缀、文档不加。bigram 部分抓专有名词、函数名、行业术语的精确匹配。拼接后 L2 归一化。

**设计 3：双路召回 + RRF 融合，而不是把分数相加。**
稠密向量抓"意思相近但对不上字"，BM25 抓"字面精确命中"，两者互补。融合用 RRF：

```
RRF(d) = Σ  权重_i / (k + rank_i(d))     # k=60，名次从 1 开始
```

为什么不用分数加权：向量余弦在 0~1，BM25 原始分数无上界（实测 0~7），直接相加会被量纲大的一路支配。RRF 只用**名次**，天然同量纲、无需归一化；一路没命中就不贡献分数。

**设计 4：面向接口编程，向量后端可插拔。**
定义 `VectorStoreProtocol`（四个方法），由 `core/factory.py` 按 `VECTOR_BACKEND` 选实现：默认 ChromaDB，`numpy` 备选。业务代码零改动切换。

**设计 5：智能层用 openai SDK，异常分三级降级。**
有 API key 走 DeepSeek；没有就用确定性规则引擎（只认 `{{}}` 和 `【】` 占位符，排除尖括号误报 HTML）。用 SDK 而非裸 HTTP，换来指数退避自动重试、连接池复用、类型化异常。异常按类型分开：限流/超时/连接失败 → 降级并标注；参数被拒/鉴权失败 → 降级但显式标出，**不让它伪装成正常输出**。

**设计 6：默认安全而不是默认裸奔。**
配 `API_TOKEN` 时所有接口要求 Bearer token，同时关闭 `/docs` 与 `/openapi.json`；不配时只允许本机回环访问。CORS 默认只放行本机。用量计数改由用户显式点「采用这条」触发，不在渲染路径产生副作用。

---

## API

```
GET    /api/health              健康检查（含向量模式、智能模式、RRF 状态）
GET    /api/prompts             全部条目
GET    /api/prompts/{id}        单条详情
POST   /api/prompts             新建（可指定 task_id + variant，重复变体返回 409）
PUT    /api/prompts/{id}        更新（自动追加版本记录）
DELETE /api/prompts/{id}        删除
GET    /api/tasks               任务列表（含每个任务的变体数）
GET    /api/tasks/{id}/prompts  某任务下的全部变体
GET    /api/tags                所有标签及出现次数（供录入页选择）
GET    /api/events              采用事件流（limit 可选）
POST   /api/prompts/{id}/use    记录一次采用事件（body 可带 {query}）
POST   /api/search              {query, top_k} 双路召回 + RRF 融合检索
POST   /api/suggest             {name, content, ...} 智能抽变量/优化
POST   /api/import              {items: [...]} 幂等导入
GET    /api/stats               统计
GET    /api/export              导出 Markdown
```

接口文档：未配置 `API_TOKEN` 时访问 `http://127.0.0.1:8000/docs`。

---

## 目录结构

```
prompt_vault/
├── core/
│   ├── models.py               # Pydantic 数据模型
│   ├── store.py                # SQLite 持久化 + Markdown 导出
│   ├── embeddings.py           # 混合向量化（BGE + bigram 哈希）
│   ├── vector_store.py         # 默认向量索引（ChromaDB）
│   ├── numpy_vector_store.py   # 备选后端（NumPy 暴力余弦）
│   ├── bm25_index.py           # 第二路召回（jieba + rank_bm25）
│   ├── hybrid_search.py        # RRF 名次融合
│   ├── intelligence.py         # DeepSeek（openai SDK）+ 规则降级
│   ├── factory.py              # 向量后端工厂（面向接口）
│   └── config.py               # 路径与 .env 加载
├── api/main.py                 # FastAPI（含静态前端挂载）
├── ui/app.py                   # Streamlit（早期界面，已被 web/ 取代）
├── web/index.html              # 静态前端（挂在后端 /app，同源）
├── scripts/                    # 导入 / 迁移 / 变体 / 验收 / 自测
├── data/                       # 种子数据、SQLite、向量文件（git 忽略）
└── run_*.bat                   # 一键启动
```
