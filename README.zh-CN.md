<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/Gradio-4.36-orange?logo=gradio" />
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-green?logo=ollama" />
  <img src="https://img.shields.io/badge/KG-19%2C726%20nodes-purple" />
  <img src="https://img.shields.io/badge/Experiments-6%2C600%20runs-red" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

<h1 align="center">🧪 Auto-KGR 科研工作室</h1>

<p align="center">
  <strong>面向量子化学科学元工程的自主知识图谱驱动推理框架</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | 简体中文
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/Hastika06/dft-research-studio">🤗 在线演示</a> •
  <a href="#-快速开始">🚀 快速开始</a> •
  <a href="#️-架构">🏗️ 架构</a> •
  <a href="#-结果">📊 结果</a> •
  <a href="#-引用">📝 引用</a>
</p>

> **关于 Gitee 镜像：** Gitee 上的镜像为精简版本，不包含原始数据文件（知识图谱 CSV、Q-120 数据集、完整实验原始结果等）。完整数据请访问 [GitHub 仓库](https://github.com/hastikacheddy/dft-research-studio) 或 [Zenodo 存档](https://doi.org/10.5281/zenodo.23339006)。

---

## 📖 概述

**Auto-KGR** 是一个神经-符号框架，它把大语言模型（LLM）与结构化知识图谱结合起来，在量子化学中为**密度泛函理论（DFT）泛函的选择**实现自主的多跳推理。

系统比较了 **3 种范式**（纯 LLM、标准信息检索、基于图谱）下的 **11 种检索架构**，在一个 **120 道题的分层挑战集**上、**5 种受控干扰噪声水平**下进行评估，共计 **6,600 次实验运行**。

### 主要贡献

- **包含 19,726 个节点的知识图谱**：基于 25 篇 DFT 基准论文构建，含 100,442 条关系
- **多智能体辩证辩论系统（MAMEF）**：由顾问（Advisor）、安全官（Safety Officer）和元推理器（Meta-Reasoner）三个智能体组成
- **发现“有据性–正确性”权衡**：图谱架构在保持可验证科学推理的同时，实现了 **94% 的有据性**（基线为 0%）
- **双评审评估**：评审间一致性 **r = 0.856**
- **Q-120 分层挑战集**：分为 4 个复杂度等级，每道题有 3 种改写版本

---

## 🏗️ 架构

### 11 种检索架构（3 种范式）

| # | 架构 | 范式 | 机制 |
|---|---|---|---|
| 1 | 零样本提示 | 纯 LLM | 不检索，仅依赖模型参数中的知识 |
| 2 | 模板提示 | 纯 LLM | 领域角色设定 + 格式规则 |
| 3 | 思维链（CoT） | 纯 LLM | 逐步推理过程 |
| 4 | BM25 检索器 | 标准检索 | Okapi BM25 关键词匹配 |
| 5 | 交叉编码器重排序 | 标准检索 | 对查询-文档对进行深度语义打分 |
| 6 | BM25 + 重排序 RAG | 标准检索 | BM25 负责召回 → 交叉编码器负责精排 |
| 7 | 标准向量 RAG | 标准检索 | HuggingFace 向量嵌入 → ChromaDB |
| 8 | GraphRAG（星形上下文） | 基于图谱 | 命名实体识别 → 模糊节点匹配 → 自我中心图遍历 |
| 9 | 拓扑检索器 | 基于图谱 | 以枢纽节点为中心、按连接密度排序的一跳检索 |
| 10 | 多智能体（GraphRAG） | 基于图谱 | 策略师 + 评论员 + 图谱验证 |
| 11 | 多智能体（BM25） | 基于图谱 | 策略师 + 评论员 + BM25 兜底 |

### 多智能体辩证辩论（MAMEF）

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐
│    顾问     │────▶│      安全官      │────▶│    元推理器    │
│ llama3.1:8b │     │   llama3.1:8b    │     │  qwen2.5:14b  │
│   向量库    │     │     知识图谱     │     │  五步思维链   │
└─────────────┘     └──────────────────┘     └───────────────┘
       │                     │                       │
   推荐泛函与            对照知识图谱中的        评估各项标准的
   基组                  失效模式进行验证        质量并给出带
                         （FAILS_* 边）          证书的结论
```

### 知识图谱模式

```
Functional ──[VALIDATED_ON]──▶ BenchmarkSet
     │                              │
     ├──[FAILS_ON]──▶ FailureMode   ├──[CONTAINS]──▶ Chemical_System
     │                              │
     └──[APPLIES_CORRECTION]──▶ DispersionCorrection
                                    │
Paper ──[CITES]──▶ Functional      ValidationResult ──[REPORTS_RESULT]──▶ Functional
```

（Functional：泛函；BenchmarkSet：基准集；FailureMode：失效模式；Chemical_System：化学体系；DispersionCorrection：色散校正；Paper：论文；ValidationResult：验证结果）

---

## 🚀 快速开始

### 环境要求

- Python 3.12+
- [Ollama](https://ollama.com/)（用于本地 LLM 推理）
- 约 25 GB 磁盘空间（模型 + 向量数据库）
- 显存 ≥16 GB 的 GPU（推荐 NVIDIA L4/T4）

### 1. 克隆仓库

```bash
git clone https://github.com/hastikacheddy/dft-research-studio.git
cd dft-research-studio
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab stopwords wordnet
```

### 3. 配置 Ollama（本地 LLM）

```bash
# 安装 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 拉取所需模型
ollama serve &
ollama pull llama3.1:8b        # 主 LLM（生成答案）
ollama pull qwen2.5:14b        # 主评审模型
ollama pull gemma2:9b           # 副评审模型
```

### 4. 配置环境变量

在项目根目录创建 `.env` 文件：

```env
# ── LLM 配置 ──
# 使用 Ollama（推荐）时会自动检测模型
# 如果改用 Groq API：取消注释并填入你的密钥
# GROQ_API_KEY=gsk_your_key_here

# ── 评审模型 ──
JUDGE_MODEL=qwen2.5:14b
SECONDARY_JUDGE_MODEL=gemma2:9b

# ── 可选 ──
HF_TOKEN=hf_your_token_here        # 用于下载 HuggingFace 模型
WANDB_API_KEY=your_wandb_key       # 用于实验跟踪
```

### 5. 运行 Gradio 应用（交互式演示）

```bash
python app.py --standalone
```

在浏览器中打开 `http://localhost:7860`。

---

## 🧪 运行实验

### 调试运行（1 道题 × 11 种架构 × 5 种比例 = 55 次运行）

```bash
export $(grep -v '^#' .env | xargs)
python main.py --debug
```

### 完整消融实验（120 道题 × 11 种架构 × 5 种比例 = 6,600 次运行）

```bash
export $(grep -v '^#' .env | xargs)
mkdir -p results/full
nohup python main.py --wandb dft-research-studio > results/full/full_run.log 2>&1 &
```

**预计运行时间：** 在 NVIDIA L4（24GB）上约 15 小时

### 从检查点恢复

实验中断后会自动恢复：

```bash
python main.py --resume
```

### 自定义干扰比例

```bash
python main.py --ratios 0.0 1.0 3.0
```

---

## 📊 结果

### 生成全部图表（37 张可视化图）

```bash
python -m dft_research_studio.visualization.generate_all_charts \
    --input results/full/full_experiment_metrics.csv \
    --output results/full/charts
```

### 生成全部表格（15 张 CSV 表）

```bash
python -m dft_research_studio.visualization.generate_all_tables \
    --input results/full/full_experiment_metrics.csv \
    --output results/full/tables
```

### 主要发现

| 指标 | 最佳架构 | 得分 |
|---|---|---|
| 正确性（1-5） | StandardRAG | 2.86 ± 0.96 |
| 有据性（0-1） | **GraphRAG** | **0.94** |
| Recall@K | CrossEncoderReranker | 0.75 |
| 评审间一致性 | — | r = 0.856 |

**正确性与有据性的权衡：** 图谱架构以牺牲一定的流畅性为代价换取可验证性——通过把答案限定在知识图谱证据范围内，实现了 94% 的有据性（基线为 0%），这对安全敏感的科学应用至关重要。

---

## 📁 项目结构

```
dft-research-studio/
├── app.py                          # Gradio 交互式演示（3 个标签页）
├── main.py                         # 实验运行器（调试/完整）
├── setup_ollama.sh                 # Ollama 安装脚本
├── requirements.txt                # Python 依赖
├── pyproject.toml                  # 项目元数据与构建配置
├── pytest.ini                      # Pytest 配置
├── Makefile                        # 常用开发命令
├── Dockerfile                      # HuggingFace Spaces 部署
├── Dockerfile.serve                # LitServe 生产部署
├── docker-compose.yml              # 多容器编排
├── demo_cache.json                 # 供 HF Spaces 缓存模式使用的预计算答案
├── README.md                       # 英文说明
├── README_HF.md                    # HuggingFace Spaces 说明
│
├── dft_research_studio/
│   ├── agents/                     # LLM 封装、多智能体辩论、策略师+评论员检索、元推理、KG 查询、ArXiv 导入
│   ├── config/                     # 集中式实验配置
│   ├── data/                       # KG 与数据集管理、PDF 提取、ArXiv 自动导入、图谱规范化
│   │   └── processed/              # KG 节点与关系、Q-120 挑战集、论文 ID 映射
│   ├── retrievers/                 # ChromaDB 向量检索、星形图遍历、拓扑检索、BM25、交叉编码器重排序
│   ├── evaluation/                 # LLM 评审 + ROUGE + 检索指标、Bootstrap 置信区间、可复现性追踪
│   ├── serving/                    # LitServe 生产 API
│   ├── visualization/              # 图表、表格、热力图、雷达图、噪声敏感性、显著性检验、图谱可视化
│   └── utils/                      # 实验编排（11 个 run_* 方法 + 检查点）、模型/检索器工厂、日志
│
├── results/
│   ├── debug/                      # 调试实验输出
│   └── full/                       # 完整消融实验（6,600 次运行）：指标、置信区间、图表与表格
│
├── tests/                          # Pytest 测试套件
└── notebooks/                      # 研究与知识图谱构建 Notebook
```

---

## 🐳 Docker / HuggingFace Spaces

### 在线演示

应用以**仅缓存模式**部署在 HuggingFace Spaces 上（无需 GPU）：

🔗 **[https://huggingface.co/spaces/Hastika06/dft-research-studio](https://huggingface.co/spaces/Hastika06/dft-research-studio)**

### 本地构建 Docker 镜像

```bash
docker build -t auto-kgr .
docker run -p 7860:7860 --env-file .env auto-kgr
```

### 部署到 HuggingFace Spaces

1. 在 HF Space 设置中配置密钥：
   - `GROQ_API_KEY`（可选，用于 API 模式）
   - `DFT_BASE_DIR` → `/app/dft_research_studio/data/processed`

2. 推送到 HF：
```bash
git remote add hf https://huggingface.co/spaces/Hastika06/dft-research-studio
git push hf main --force
```

---

## 🔧 配置参考

### 环境变量

| 变量 | 是否必需 | 默认值 | 说明 |
|---|---|---|---|
| `GROQ_API_KEY` | 否* | — | Groq API 密钥（仅在不使用 Ollama 时需要） |
| `JUDGE_MODEL` | 是 | `qwen2.5:14b` | 主 LLM 评审模型 |
| `SECONDARY_JUDGE_MODEL` | 是 | `gemma2:9b` | 用于评审间一致性检验的副评审模型 |
| `HF_TOKEN` | 否 | — | 用于下载模型的 HuggingFace 令牌 |
| `WANDB_API_KEY` | 否 | — | Weights & Biases 实验跟踪 |

*\*会自动检测 Ollama。如果 Ollama 正在运行，则无需任何 API 密钥。*

### 使用的模型

| 角色 | 模型 | 大小 | 用途 |
|---|---|---|---|
| 生成器 | `llama3.1:8b` | 4.9 GB | 生成答案（全部 11 种架构） |
| 主评审 | `qwen2.5:14b` | 9.0 GB | 正确性、相关性、有据性打分 |
| 副评审 | `gemma2:9b` | 5.4 GB | 评审间一致性验证 |
| 向量嵌入 | `all-MiniLM-L6-v2` | 80 MB | 文档分块向量嵌入（ChromaDB） |
| 重排序 | `ms-marco-MiniLM-L-6-v2` | 80 MB | 交叉编码器文档重排序 |
| 命名实体识别 | `en_core_web_sm` | 12 MB | 为 GraphRAG 提取实体 |

---

## 📈 评估指标

| 指标 | 量表 | 方法 | 说明 |
|---|---|---|---|
| 正确性 | 1-5（李克特量表） | LLM 评审 | 答案相对于标准答案的准确程度 |
| 正确性（副评审） | 1-5（李克特量表） | LLM 评审 | 评审间一致性检验 |
| 相关性 | 1-5（李克特量表） | LLM 评审 | 答案对问题的回应程度 |
| 有据性 | 0-1（二元） | LLM 评审 | 论断是否得到检索上下文的支持 |
| ROUGE-1 | 0-1（F1） | 自动计算 | 与标准答案的单字重叠 |
| ROUGE-L | 0-1（F1） | 自动计算 | 最长公共子序列重叠 |
| Recall@K | 0-1 | 自动计算 | 检索到的标准文档比例 |
| Precision@K | 0-1 | 自动计算 | 检索结果中相关文档的比例 |
| MRR | 0-1 | 自动计算 | 第一个相关文档的平均倒数排名 |
| Cohen's d | 实数 | 计算得出 | 相对于基线的效应量（合并标准差） |
| GFG | % | 计算得出 | 相对于 StandardRAG 的生成保真度差距 |
| 图谱提升（ΔG%） | % | 计算得出 | 图谱架构相对于最强向量基线（BM25RerankerRAG）的有据性相对提升 |

---

## 📦 数据与软件可用性

共享数据、第三方数据与模型、参数、锁定的库版本（[`requirements-recorded.txt`](requirements-recorded.txt)）以及结果复现方法，请参阅 [`DATA_AND_SOFTWARE_AVAILABILITY.md`](DATA_AND_SOFTWARE_AVAILABILITY.md)。

存档版本（v1.0.0）：[10.5281/zenodo.23339006](https://doi.org/10.5281/zenodo.23339006)

---

## 🧑‍🎓 作者

**Hastika Cheddy**

---

## 📝 引用

```bibtex
@thesis{cheddy2026autokgr,
  title     = {Auto-KGR: An Autonomous Knowledge-Graph-Driven Reasoning Framework 
               for Scientific Meta-Engineering in Quantum Chemistry},
  author    = {Cheddy, Hastika},
  year      = {2026}
}
```

---

## 📄 许可证

本项目基于 MIT 许可证发布，详见 [LICENSE](LICENSE)。

---

<p align="center">
  用 ❤️ 为可复现的科学 AI 研究而构建
</p>
