#  一体化药物递送智能体  
### AI2.0打造药物设计新范式  

<p align="center">
     <a href="#项目背景">项目背景</a> |  <a href="#核心功能">核心功能</a> |  <a href="#评测模型">评测模型</a> | <a href="#系统部署">系统部署</a>   
     <a href="#系统架构">系统架构</a> | <a href="#数据集成">数据集成</a> |  <a href="#效果展示">效果展示</a> |  <a href="#团队介绍">团队介绍</a> 
</p>

---

##  项目背景
本项目围绕"人工智能驱动的药物设计与智能递送系统协同开发"的主题，融合AI、计算生物学与纳米技术，打造了从分子发展到精准递送的全链条智能化平台。  

##  核心功能  
-  多源异构药物数据整合  
-  小分子相似算法及生成模型  
-  高精度蛋白质-小分子结合预测  
-  药代动力学与毒性风险早期评估  
-  递送载体智能化设计  

我们在 Reinvent 基础上构建了一体化药物设计智能体。该智能体通过学习检索ChEMBL、BindingDB和PubChem三大数据库，生成与给定要求蛋白靶点相关的上千条候选小分子。并通过模型boltz2和amdet从候选list中综合评比，选出最优的几种小分子药物予以展示。此外我们还结合Qwen大语言模型，微调制作了药物小分子载体设计语言模型，Agent 自主决策调用多源工具，为所选小分子给出递送载体设计建议。

##  评测模型

###  Boltzmann-2

Boltzmann-2 是由 MIT 与 Recursion 联合研发的开源生物分子基础模型，专为蛋白质–小分子结合结构预测与亲和力评估而设计。相比传统高精度物理模拟方法（如自由能微扰 FEP），Boltzmann-2 在保持接近 FEP 精度的同时，速度提升高达 1000 倍，能够实现大规模虚拟筛选与先导化合物优化。

###  ADMET-AI

ADMET-AI 是一款快速、简洁且高精度的分子 ADMET 属性预测工具，涵盖吸收（Absorption）、分布（Distribution）、代谢（Metabolism）、排泄（Excretion）与毒性（Toxicity）五大指标。
基于 Chemprop-RDKit 图神经网络架构，并在 Therapeutics Data Commons（TDC）的 41 个 ADMET 数据集上完成训练，ADMET-AI 在 TDC ADMET 基准测试中排名第一，且为当前最快的 Web 端 ADMET 预测平台，为大规模分子库筛选和毒性风险评估提供了高效支持。




##  系统部署  
本项目部署流程如下：
###  前置要求  
在开始部署前，请确保您的系统满足以下要求：  

| 软件/组件 | 版本要求 | 作用 |  
|-----------|----------|------|  
| **Docker** | 20.10+ | 容器化部署核心组件 |  
| **Python** | 3.10+ | 主程序运行环境 |  
| **Node.js** | 18.x | 前端构建环境 |  
| **NVIDIA驱动** | 515.65.01+ | GPU加速支持 |  
| **CUDA Toolkit** | 11.8+ | GPU计算支持 |  
| **[Qwen3-32B-dense](https://github.com/QwenLM/Qwen3)** | [Qwen3](https://github.com/QwenLM/Qwen3) | 核心大语言模型基座 |  
| **[vLLM](https://github.com/vllm-project/vllm)** | [v0.4.0+](https://github.com/vllm-project/vllm) | 大模型部署与推理框架 |  
| **[ms-swift](https://github.com/modelscope/ms-swift)** | [最新版](https://github.com/modelscope/ms-swift) | 大模型微调与适配工具 |  
| **[unsloth](https://github.com/unslothai/unsloth)** | [最新版](https://github.com/unslothai/unsloth) | 高效大模型微调加速 |  
| **[RAGFlow](https://github.com/infiniflow/ragflow)** | [最新版](https://github.com/infiniflow/ragflow) | 检索增强生成框架 |  
| **[Qwen-Agent](https://github.com/QwenLM/Qwen-Agent)** | [最新版](https://github.com/QwenLM/Qwen-Agent) | 智能体开发框架 |  
| **[OpenWebUI](https://github.com/open-webui/open-webui)** | [最新版](https://github.com/open-webui/open-webui) | 前端界面基础框架 |  

  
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

