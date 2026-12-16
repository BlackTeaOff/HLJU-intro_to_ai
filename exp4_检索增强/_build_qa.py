# -*- coding: utf-8 -*-
"""预计算 QA 库 + 测试查询嵌入（教师一次性准备），生成 qa_bank.npz"""
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch, torch.nn.functional as F

MODEL = 'BAAI/bge-small-zh-v1.5'
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL)

def enc(text):
    inp = tok(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        out = model(**inp)
    return F.normalize(out.last_hidden_state[:, 0], p=2, dim=1)[0].numpy()

QA = [
    ("什么是图灵测试", "图灵提出的判断机器智能的测试：如果人类无法区分对话对象是人还是机器，则认为机器具有智能。"),
    ("什么是反向传播", "反向传播（BP）是通过链式法则从输出层向输入层逐层计算梯度、更新权重的神经网络训练算法。"),
    ("什么是知识图谱", "知识图谱用三元组（实体-关系-实体）表示知识，构成一张有向图，例如「图灵-提出-图灵测试」。"),
    ("什么是过拟合", "过拟合指模型在训练集表现好、在测试集表现差的现象，通常因模型过于复杂或数据不足。"),
    ("什么是卷积神经网络", "卷积神经网络（CNN）用卷积层、池化层和全连接层处理图像等网格数据，是计算机视觉的基础模型。"),
    ("什么是注意力机制", "注意力机制让模型对不同输入位置分配不同权重、聚焦重要信息，是 Transformer 的核心组件。"),
    ("什么是Transformer", "Transformer 是基于自注意力机制的序列模型，是现代大语言模型的基础架构。"),
    ("什么是强化学习", "强化学习是智能体通过与环境交互、根据奖励信号学习最优策略的机器学习范式。"),
    ("什么是检索增强生成", "检索增强生成（RAG）先检索相关知识片段，再让大模型基于这些片段生成答案，可减少幻觉。"),
    ("什么是智能体", "智能体（Agent）是具备感知-规划-行动-反思循环、能调用工具的自主系统。"),
    ("什么是迁移学习", "迁移学习把预训练模型的知识迁移到新任务，例如冻结主干只训练分类头。"),
    ("什么是粒子群优化", "粒子群优化（PSO）模拟鸟群觅食，粒子通过个体最优和全局最优迭代寻优的群体智能算法。"),
    ("什么是大语言模型", "大语言模型（LLM）是基于 Transformer 的大规模预训练语言模型，如 GPT，具有涌现能力。"),
    ("什么是Otsu阈值分割", "Otsu 以类间方差最大化为目标，自动求图像分割阈值，把前景和背景分得最开。"),
]

questions = [q for q, _ in QA]
answers = [a for _, a in QA]
emb = np.stack([enc(q) for q in questions])

# 测试查询：含原句 + 自然同义改写（不用英文缩写，避免模型把 CNN/BP 和英文词搞混）
test_queries = [
    "什么是反向传播",        # 原句
    "反向传播算法是什么",    # 同义改写 → 反向传播
    "过拟合是什么意思",      # 同义改写 → 过拟合
    "卷积网络是做什么的",    # 同义改写 → 卷积神经网络
    "知识图谱如何表示知识",  # 同义改写 → 知识图谱
]
test_emb = np.stack([enc(q) for q in test_queries])

np.savez("qa_bank.npz",
         questions=np.array(questions), answers=np.array(answers), embeddings=emb,
         test_queries=np.array(test_queries), test_query_embeddings=test_emb)
print(f"已生成 qa_bank.npz：{len(questions)} 个 QA，嵌入维度 {emb.shape[1]}，{len(test_queries)} 个测试查询")
