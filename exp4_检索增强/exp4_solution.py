#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验四 检索增强：知识库检索模块 —— 参考实现（教师版）

余弦相似度 + top-k 检索。学生版见 exp4_scaffold.py。
依赖：numpy（纯 Python，零模型、零 API）
"""

import numpy as np


def load_bank(path="qa_bank.npz"):
    """加载预打包知识库（教师已给）。"""
    data = np.load(path)
    return (data["questions"], data["answers"], data["embeddings"],
            data["test_queries"], data["test_query_embeddings"])


def retrieve(query_emb, embeddings, questions, answers, k=3):
    """题1 核心：余弦相似度 + top-k 检索。

    query_emb: 查询向量（已归一化，形状 (D,)）
    embeddings: 知识库所有问题的嵌入（已归一化，形状 (N, D)）
    返回 top-k 的 [(问题, 答案, 相似度), ...]。
    注：向量已归一化时，余弦相似度 = 点积。
    """
    sims = embeddings @ query_emb                # 点积 = 余弦（已归一化）
    top_idx = np.argsort(-sims)[:k]              # 相似度降序，取前 k
    return [(str(questions[i]), str(answers[i]), float(sims[i])) for i in top_idx]


def main():
    questions, answers, embeddings, test_queries, test_query_embeddings = load_bank()
    print(f"知识库：{len(questions)} 个问答，嵌入维度 {embeddings.shape[1]}")

    print("\n[题2] 检索测试（含同义改写）：")
    for q, q_emb in zip(test_queries, test_query_embeddings):
        top = retrieve(q_emb, embeddings, questions, answers, k=3)
        print(f"\n  查询「{q}」：")
        for prob, ans, sim in top:
            print(f"    [{sim:.3f}] {prob}")
            if prob == q:
                print(f"          答：{ans[:40]}..." if len(ans) > 40 else f"          答：{ans}")

    print("\n[题3] 说明：为什么「字面不同、语义相同」的两个问题能匹配上？")
    print("  因为问题被编码成了「语义向量」——语义相近的句子在向量空间距离近，")
    print("  余弦相似度衡量的是「方向一致性」，与字面是否相同无关。")


if __name__ == "__main__":
    main()
