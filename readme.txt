# 智能中医药健康咨询助手 (Intelligent TCM Health Consultation Bot)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Framework](https://img.shields.io/badge/Framework-FastAPI_&_Gradio-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange.svg)
![Transformers](https://img.shields.io/badge/Hugging_Face-Transformers-yellow.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)

## 1. 项目概述

本项目旨在将一个通用的预训练语言模型（以 Qwen 系列为例），通过在专业的中医药问答数据集上进行全参数微调，训练成一个能够提供专业、详细且结构化回答的中医药领域专家助手。

整个项目流程基于 PyTorch 和 Hugging Face Transformers 生态，实现了一套从数据处理、稳健训练到模型推理和Web服务部署的完整、可复现的流水线。

**注意**: 本项目在 `/output` 目录中提供了一个已经过微调的模型版本，可直接用于推理测试或在此基础上继续训练。

## 2. 核心亮点

- **端到端全流程实现**: 独立完成了从数据处理、模型微调、API开发、前端构建到容器化部署的全链路项目。
- **领域模型深度微调**: 成功将通用大模型在垂直领域（中医药）进行全参数微调，使其具备了专家级的知识和特定回答风格。
- **API服务化与流式输出**: 使用 FastAPI 将模型封装为流式响应的 RESTful API，极大提升了用户交互体验。
- **交互式Web应用**: 使用 Gradio 快速构建了用户友好的聊天界面，直观地展示了模型的核心能力。
- **容器化与可复现性**: 编写 Dockerfile 将整个应用打包成独立的Docker镜像，实现了“一次构建，随处运行”。
- **模型获取与训练模式**: 提供了基础模型自动下载脚本，并支持**从零开始训练**和**断点继续训练**两种模式。

## 3. 技术架构

- **后端 (Backend)**: 基于 Python 和 FastAPI 构建，负责接收请求，调用模型并返回流式响应。
- **模型服务 (LLM Service)**: 使用 Hugging Face Transformers 库加载和运行微调后的语言模型。
- **前端 (Frontend)**: 基于 Gradio 构建，提供即时可用的聊天界面。
- **部署 (Deployment)**: 整个应用被封装在一个 Docker 容器中。

## 4. 项目文件结构

```
/TCM-Health-Bot/
|
|-- data.py                    # <<< 用于下载Qwen基础模型的脚本
|-- tcm_train.jsonl          # 训练数据集
|-- tcm_val.jsonl            # 验证数据集
|-- fine_tune_notebook.ipynb # 核心的微调训练代码
|-- inference_notebook.ipynb # 独立的推理测试代码
|-- app.py                     # Web 应用的核心代码
|-- requirements.txt           # 依赖库列表
|-- Dockerfile                 # Docker 容器的构建文件
|-- readme.md                  # 项目说明文档
|
|-- /models/                   # 存放基础模型的目录 (运行data.py后自动创建)
|
|-- /output/                   # 训练产物输出目录
    |-- /tcm-qwen-finetuned/     # <<< 默认提供的、已微调好的模型
```

## 5. 快速开始 (Quick Start)

### 步骤一：环境与准备工作

1.  **安装依赖**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **准备基础模型**:
    本项目不直接提供Qwen基础模型文件。请运行 `data.py` 脚本来自动下载所需的基础模型：
    ```bash
    python data.py
    ```
    脚本执行完毕后，基础模型将被保存在 `/models` 目录下。

3.  **准备数据集**:
    将您的 `tcm_train.jsonl` 和 `tcm_val.jsonl` 文件放置在项目根目录下。

### 步骤二：选择您的工作流

您现在有三种选择：

#### **工作流 A：直接进行推理 (使用已微调好的模型)**

这是最快体验项目效果的方式。

1.  打开 `inference_notebook.ipynb` 文件。
2.  在**“配置”**单元格中，将 `MODEL_PATH` 设置为已提供的微调模型目录：
    ```python
    MODEL_PATH = "./output/tcm-qwen-finetuned"
    ```
3.  运行所有单元格，即可与微调后的模型进行交互。

#### **工作流 B：从零开始一次全新的微调**

如果您想用自己的数据或参数从头训练。

1.  打开 `fine_tune_notebook.ipynb` 文件。
2.  在**“基础配置”**单元格中：
    * 确保 `MODEL_ID` (或 `MODEL_PATH`) 指向**基础模型**的路径（例如 `Qwen/Qwen1.5-1.8B-Chat` 或 `./models/Qwen1.5-1.8B-Chat`）。
    * 设置一个**新的** `OUTPUT_DIR` 目录路径（例如 `./output/my-new-training-run`），以避免覆盖已有的成果。
3.  从头到尾运行 Notebook 中的所有单元格。

#### **工作流 C：在已有模型的基础上继续训练**

如果您希望在 `/output` 目录中已有的模型基础上继续迭代训练（例如，增加新数据或再训练一轮）。

1.  打开 `fine_tune_notebook.ipynb` 文件。
2.  在**“基础配置”**单元格中，确保 `OUTPUT_DIR` **与您希望继续训练的模型目录完全相同**。例如：
    ```python
    OUTPUT_DIR = "./output/tcm-qwen-finetuned" 
    ```
3.  找到并运行 `trainer.train()` 所在的单元格。`Trainer` 会自动检测到该目录中已有的检查点（checkpoint），并从中恢复训练，而不是从头开始。
    ```python
    # Trainer 会自动从 output_dir 中寻找最新的 checkpoint
    trainer.train(resume_from_checkpoint=True) 
    ```
    *注意：将 `resume_from_checkpoint` 设置为 `True` 是最规范的做法。*

## 6. Web 应用部署

如果您希望运行 `app.py` 启动Web服务，请参考该文件中的说明或之前的回复。

## 7. 提交内容说明

根据要求，请将以下内容打包成一个 `.zip` 压缩文件：

1.  所有项目代码（`.ipynb`, `.py` 文件）。
2.  `readme.md` 文件。
3.  `requirements.txt` 文件。
4.  **SwanLab 监控日志**: 截取关键的图表截图（如 `train/loss`, `eval/loss` 曲线）。
5.  **注意**: **不需要**将体积庞大的模型文件（基础模型和微调产物）打包。
