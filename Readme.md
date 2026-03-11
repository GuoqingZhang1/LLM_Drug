# 💊 一体化药物递送智能体 (Unified Drug Delivery Agent)
### AI 2.0 打造药物设计新范式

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
<img width="794" height="478" alt="image" src="https://github.com/user-attachments/assets/4e837888-3195-43f4-9363-7d450deef712" />
<img width="794" height="479" alt="image" src="https://github.com/user-attachments/assets/8991898b-fba3-4b84-b1cd-6efa9c1cb4e4" />

---


## 📖 项目背景
本项目围绕 **“人工智能驱动的药物设计与智能递送系统协同开发”** 主题，深度融合 **AI、计算生物学与纳米技术**，打造了从分子发展到精准递送的全链条智能化平台。

我们基于 `Reinvent` 构建了一体化药物设计智能体。该智能体通过学习检索 **ChEMBL、BindingDB 和 PubChem** 三大数据库，生成上千条候选小分子，并利用 `Boltz-2` 和 `ADMET-AI` 评比选出最优候选药物。此外，结合 **Qwen (通义千问)** 大模型，微调开发了药物载体设计专用语言模型，实现了 Agent 自主决策调用多源工具的闭环流程。

---

## ✨ 核心功能
* **多源异构数据整合**：打破数据库壁垒，实现生物医药大数据的高效关联。
* **小分子生成与优化**：基于相似性算法与深度生成模型探索广阔化学空间。
* **高精度结合预测**：利用基础模型预测蛋白质-小分子的结合模式。
* **早期风险评估**：全方位评估药代动力学（ADMET）与毒性风险。
* **智能递送载体设计**：LLM Agent 根据分子特性给出定制化的载体设计方案。

---

## 🔬 评测模型

### 1. Boltzmann-2 (Boltz-2)
> **由 MIT 与 Recursion 联合研发**
* **定位**：开源生物分子基础模型。
* **优势**：相比传统高精度物理模拟方法（如 FEP），在保持接近 FEP 精度的同时，速度提升高达 **1000 倍**。
* **应用**：专注于蛋白质–小分子结合结构预测与亲和力评估。

### 2. ADMET-AI
> **TDC ADMET 基准测试排名第一**
* **架构**：基于 Chemprop-RDKit 图神经网络。
* **指标**：涵盖吸收（A）、分布（D）、代谢（M）、排泄（E）与毒性（T）五大核心指标。
* **特点**：当前最快的 Web 端 ADMET 预测平台，支持大规模分子库筛选。

---

## 🏗 系统架构

### 数据流与交互逻辑

```mermaid
sequenceDiagram
    participant U as 用户 (User)
    participant A as 智能体 (Agent)
    participant R as RAGFlow
    participant RE as Reinvent
    participant B as Boltz-2
    participant AD as ADMET-AI

    U->>A: 输入药物需求/靶点信息
    A->>R: 检索知识库相似化合物
    R->>RE: 发送小分子生成请求
    RE-->>A: 返回候选分子列表
    A->>B: 预测蛋白亲和力
    B-->>A: 返回 KD 值/结合能
    A->>AD: 评估 ADMET 属性
    AD-->>A: 返回毒性/渗透性报告
    A->>U: 生成最终候选方案与递送建议
```
---

## 🚀 系统部署 (System Deployment)

本项目采用模块化部署方案，通过容器化技术与自动化脚本实现快速搭建。

### 📋 前置要求
在开始部署前，请确保您的硬件及环境满足以下条件：

| 类别 | 软件/组件 | 版本要求 | 作用 |
| :--- | :--- | :--- | :--- |
| **基础容器** | **Docker** | 20.10+ | 核心组件的容器化部署 |
| **运行环境** | **Python** | 3.10+ | 主程序与算法脚本执行 |
| **前端构建** | **Node.js** | 18.x | 交互界面构建 |
| **驱动加速** | **NVIDIA Driver** | 515.65+ | GPU 硬件底层支持 |
| **计算框架** | **CUDA Toolkit** | 11.8+ | 深度学习模型加速 |

### 🛠️ 核心框架支持
* **LLM 推理**: [Qwen3-32B-dense](https://github.com/QwenLM/Qwen3) / [vLLM](https://github.com/vllm-project/vllm)
* **微调加速**: [ms-swift](https://github.com/modelscope/ms-swift) / [unsloth](https://github.com/unslothai/unsloth)
* **知识库/Agent**: [RAGFlow](https://github.com/infiniflow/ragflow) / [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent)
* **交互终端**: [OpenWebUI](https://github.com/open-webui/open-webui)

### 📦 分步安装指南

部署Boltz-2 (具体步骤参照官方文档：https://github.com/jwohlwend/boltz?tab=readme-ov-file_) 
```bash
#Install boltz with PyPI (recommended):
pip install boltz[cuda] -U

#or directly from GitHub for daily updates:
git clone https://github.com/jwohlwend/boltz.git
cd boltz; pip install -e .[cuda]
```

部署RAGFlow (具体步骤参照官方文档：https://github.com/infiniflow/ragflow) 
```bash
$ git clone https://github.com/infiniflow/ragflow.git

$ cd ragflow/docker
# Use CPU for embedding and DeepDoc tasks:
$ docker compose -f docker-compose.yml up -d
```

部署openwebui (具体步骤参照官方文档：https://docs.openwebui.com/) 
```bash
pip install open-webui
open-webui serve
```

部署ADMET-AI (具体步骤参照官方文档：https://github.com/swansonk14/admet_ai) 
```bash
git clone https://github.com/swansonk14/admet_ai.git
cd admet_ai
pip install -e .
```

部署Reinvent(具体步骤参照官方文档：https://github.com/MolecularAI/REINVENT4)
```bash
git clone https://github.com/MolecularAI/REINVENT4.git
python install.py --help
python install.py cu124  # or rocm6.2.4, cpu, mac, etc.
```
##  系统架构
### 数据流架构：
```seq
User->Agent: 输入药物需求信息
Agent->RAGFlow: 检索相似化合物
RAGFlow->Reinvent: 发送小分子生成请求
Reinvent-->Agent: 返回候选分子
Agent->Boltz: 预测亲和力
Boltz-->Agent: 返回KD值
Agent->ADMET: 评估ADMET属性
ADMET-->Agent: 返回毒性/渗透性
Agent->User: 返回最终方案
Agent->其他工具: 发送工具调用请求
其他工具-->Agent: 工具调用结果
```

##  数据集成
本项目引用三种生物医药数据库：

| 数据库 | 数据量 | 官网  |
|------|----------|----------|  
| **ChEMBL** | •250万化合物<br>•16000+靶点 | https://www.ebi.ac.uk/chembl/  |   
| **BindingDB** | •130万化合物<br>•310万亲和力数据 | https://www.bindingdb.org  |   
| **PubChem** | •1.2亿化合物<br>•3.37亿物质记录 | https://pubchem.ncbi.nlm.nih.gov/  |   

---

##项目源码
- qwen_server.py：基于 qwen-agent 开发的检索 agent，负责接受联网搜索请求。
- Bio.json：基于 Ragflow 开发的 Bio. Reinvent 生成，boltz 预测和 ADMET 预测 agent。
- Carrier.json：基于 Ragflow 开发的载体设计语言模型 agent。
- Search_read.json：基于 Ragflow 开发的文档检索 agent。
- app.py: 基于 flask 框架的前端应用。
- Reinvent.py：Revinvent 小分子生成服务。
- Bolt2.py: boltz 预测和 ADMET 预测服务脚本。
- download_BindingDB.py：BindingDB 数据库部署脚本。
- download_chembl.py：chembl 数据库部署脚本。
- BindingDB_knowledgeDB.py：BindingDB 数据清洗与知识库构造脚本。
- chembl_knowledgeDB.py: chembl 数据清洗与知识库构造脚本。
- PDB_knowledgeDB.py: PDB 数据库爬取与知识库构造脚本。


##  效果展示
参照演示文档与演示视频

##  团队介绍  
**深度智构设计团队** - 跨学科研究团队来自：  
- 香港科技大学（广州）  
- 日本理化研究所（RIKEN）  
- 综合研究大学院大学（SOKENDAI）
- 华南师范大学（SCNU）

