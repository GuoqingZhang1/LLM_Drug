💊 一体化药物递送智能体 (Unified Drug Delivery Agent)

AI 2.0 打造药物设计新范式

<p align="center">
<a href="#-项目背景">项目背景</a> •
<a href="#-核心功能">核心功能</a> •
<a href="#-评测模型">评测模型</a> •
<a href="#-系统架构">系统架构</a> •
<a href="#-系统部署">系统部署</a> •
<a href="#-数据集成">数据集成</a> •
<a href="#-项目源码">项目源码</a> •
<a href="#-团队介绍">团队介绍</a>
</p>

📖 项目背景

本项目围绕 “人工智能驱动的药物设计与智能递送系统协同开发” 主题，深度融合 AI、计算生物学与纳米技术，打造了从分子发展到精准递送的全链条智能化平台。

我们基于 Reinvent 构建了一体化药物设计智能体。该智能体通过学习检索 ChEMBL、BindingDB 和 PubChem 三大数据库，生成与给定要求蛋白靶点相关的上千条候选小分子。并通过模型 Boltz-2 和 ADMET-AI 从候选列表中综合评比，选出最优的几种小分子药物予以展示。此外，结合 Qwen 大语言模型微调制作了药物小分子载体设计专用模型，实现了 Agent 自主决策调用多源工具，为所选小分子给出递送载体设计建议。

✨ 核心功能

多源异构数据整合：打破数据库壁垒，实现生物医药大数据关联。

小分子生成与优化：基于相似性算法与深度生成模型高效探索化学空间。

高精度结合预测：利用生物分子基础模型预测蛋白质-小分子结合模式。

早期风险评估：全方位评估药代动力学（ADMET）与毒性风险。

智能递送载体设计：Agent 根据分子特性给出定制化的载体设计方案。

🔬 评测模型

1. Boltzmann-2 (Boltz-2)

由 MIT 与 Recursion 联合研发

定位：开源生物分子基础模型，专为蛋白质–小分子结合结构预测而设计。

优势：相比传统高精度物理模拟方法（如 FEP），速度提升高达 1000 倍，能够实现大规模虚拟筛选。

2. ADMET-AI

TDC ADMET 基准测试排名第一

架构：基于 Chemprop-RDKit 图神经网络架构。

覆盖：吸收（A）、分布（D）、代谢（M）、排泄（E）与毒性（T）五大指标。

特点：当前最快的 Web 端预测平台，为毒性风险评估提供高效支持。

🏗 系统架构

数据流架构图

sequenceDiagram
    autonumber
    rect rgb(240, 248, 255)
    Note over U, A: 交互层
    U->>+A: 输入药物需求/靶点信息
    end

    rect rgb(255, 250, 240)
    Note over A, R: 知识检索层
    A->>R: 发起知识库检索 (RAG)
    R-->>A: 返回相似化合物/文献背景
    end

    rect rgb(245, 255, 250)
    Note over A, AD: 生成与评测逻辑链
    A->>RE: 触发生成式化学引擎 (Reinvent)
    RE-->>A: 交付候选分子库 (Thousands)
    
    A->>B: 预测蛋白亲和力 (Boltz-2)
    B-->>A: 结构预测 & KD 值反馈
    
    A->>AD: 毒性/药代动力学评估 (ADMET-AI)
    AD-->>A: 风险指标反馈
    end

    rect rgb(255, 240, 245)
    Note over A, U: 决策输出层
    A->>U: 展示最优分子方案 & 载体建议
    A->>其他工具: 执行自动化实验/仿真指令
    其他工具-->>A: 任务回传
    end
    deactivate A


🚀 系统部署

1. 前置环境要求 (Prerequisites)

软件/组件

版本要求

作用

Docker

20.10+

容器化部署核心组件

Python

3.10+

主程序运行环境

Node.js

18.x

前端构建环境

NVIDIA 驱动

515.65.01+

GPU 加速支持

CUDA Toolkit

11.8+

GPU 计算支持

2. 核心框架清单

模型基座: Qwen3-32B-dense / vLLM

微调工具: ms-swift / unsloth

系统框架: RAGFlow / Qwen-Agent

交互界面: OpenWebUI

3. 组件部署步骤

部署 Boltz-2

# 推荐使用 PyPI 安装
pip install boltz[cuda] -U

# 或从源码安装
git clone [https://github.com/jwohlwend/boltz.git](https://github.com/jwohlwend/boltz.git)
cd boltz && pip install -e .[cuda]


部署 RAGFlow

git clone [https://github.com/infiniflow/ragflow.git](https://github.com/infiniflow/ragflow.git)
cd ragflow/docker
# 使用 CPU 进行 Embedding 任务
docker compose -f docker-compose.yml up -d


部署 ADMET-AI

git clone [https://github.com/swansonk14/admet_ai.git](https://github.com/swansonk14/admet_ai.git)
cd admet_ai && pip install -e .


部署 Reinvent 4

git clone [https://github.com/MolecularAI/REINVENT4.git](https://github.com/MolecularAI/REINVENT4.git)
cd REINVENT4 && python install.py cu124


启动 Web 界面

pip install open-webui
open-webui serve


📊 数据集成

本项目引用三种生物医药权威数据库：

数据库

数据规模

官方链接

ChEMBL

250万+ 化合物

Link

BindingDB

130万+ 化合物

Link

PubChem

1.2亿+ 化合物

Link

📂 项目源码说明

qwen_server.py: 基于 qwen-agent 的联网搜索 Agent。

Bio.json: 基于 RAGFlow 开发的生成、预测与评估综合 Agent。

Carrier.json: 专门用于载体设计的语言模型 Agent 配置。

Search_read.json: 文档检索 Agent。

app.py: 基于 Flask 框架的前端 Web 应用。

Reinvent.py: Reinvent 小分子生成服务接口。

Bolt2.py: Boltz 预测与 ADMET 预测服务脚本。

download_*.py: 数据库部署与同步脚本。

*_knowledgeDB.py: 数据清洗、爬取与知识库构造脚本。

👥 团队介绍

深度智构设计团队 —— 跨学科研究联合体：

香港科技大学（广州）

日本理化研究所（RIKEN）

综合研究大学院大学（SOKENDAI）

华南师范大学（SCNU）

效果展示: 请参照演示文档与演示视频。
