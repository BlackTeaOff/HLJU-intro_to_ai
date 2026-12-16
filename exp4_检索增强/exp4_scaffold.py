#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验四 检索增强：知识库检索模块 —— 学生脚手架

完成 TODO 1 即可运行。依赖：numpy（纯 Python，零模型、零 API）。
本实验写出的 retrieve 函数，将在实验五作为智能体的「知识库」工具复用。
"""

import numpy as np


def load_bank(path="qa_bank.npz"):
    """加载预打包知识库（教师已给，无需改动）。"""
    data = np.load(path)
    return (data["questions"], data["answers"], data["embeddings"],
            data["test_queries"], data["test_query_embeddings"])


def retrieve(query_emb, embeddings, questions, answers, k=3):
    """TODO 1：余弦相似度 + top-k 检索

    参数：
    - query_emb: 查询向量（已归一化，形状 (D,)）
    - embeddings: 知识库所有问题的嵌入（已归一化，形状 (N, D)）
    - questions / answers: 问题、答案列表
    返回 top-k 的 [(问题, 答案, 相似度), ...]

    提示：
    - 向量已归一化时，余弦相似度 = 点积：sims = embeddings @ query_emb
    - 取相似度最高的前 k 个：np.argsort(-sims)[:k]
    """
    # ============ 你的代码 ============
    # 1. 向量点积计算余弦相似度 (N, D) @ (D,) -> (N,)
    sims = embeddings @ query_emb
    
    # 2. 降序排序，取相似度最高的前 k 个下标
    top_idx = np.argsort(-sims)[:k]
    
    # 3. 封装为列表元组格式返回
    return [(str(questions[i]), str(answers[i]), float(sims[i])) for i in top_idx]
    # ====================================


def main():
    questions, answers, embeddings, test_queries, test_query_embeddings = load_bank()
    print(f"知识库：{len(questions)} 个问答，嵌入维度 {embeddings.shape[1]}")

    print("\n[题2] 检索测试（含同义改写）：")
    for q, q_emb in zip(test_queries, test_query_embeddings):
        top = retrieve(q_emb, embeddings, questions, answers, k=3)
        print(f"\n  查询「{q}」：")
        for prob, ans, sim in top:
            print(f"    [{sim:.3f}] {prob}")

    print("\n[题3] 请在报告中回答：为什么「字面不同、语义相同」的两个问题能匹配上？")


if __name__ == "__main__":
    main()