#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验五 任务型智能体 —— 学生脚手架

规则版 Agent 循环 + 工具调用（calc / today / len_text / kb）。
完成 2 处 TODO 即可运行。依赖：numpy（纯 Python）。
kb 工具复用实验四的知识库（qa_bank.npz）。
"""

import re
import numpy as np
from datetime import datetime

DATA_FILE = "qa_bank.npz"


# ---------- 工具（教师已给，无需改动） ----------

def calc(expr):
    """计算器：支持 + - * / 与括号。教学用 eval + 白名单校验。"""
    expr = expr.strip()
    if not re.fullmatch(r"[\d+\-*/(). ]+", expr):
        return f"非法表达式：{expr}"
    try:
        return str(eval(expr))
    except Exception as e:
        return f"计算错误：{e}"


def today(*args):
    """返回今天的日期（参数占位，接受任意实参）。"""
    return datetime.now().strftime("%Y-%m-%d")


def len_text(text):
    """统计字符串的字符数。"""
    return f"{len(text)} 个字符"


def kb(query):
    """知识库检索（复用实验四的 qa_bank.npz，字面匹配简化版）。

    实验四展示的是「语义检索」（余弦相似度 + 嵌入）；本实验聚焦
    Agent 循环 + 工具调用，kb 用字面匹配简化。
    """
    data = np.load(DATA_FILE)
    questions = data["questions"]
    answers = data["answers"]
    for q, a in zip(questions, answers):
        if query in str(q) or str(q) in query:
            return str(a)
    return "知识库未找到相关答案"


TOOLS = {"calc": calc, "today": today, "len_text": len_text, "kb": kb}


# ---------- 必做题 ----------

def classify_intent(text):
    """TODO 1：规则版意图识别，返回 (工具名, 参数)

    规则（按优先级）：
    1. 含「算/计算」或数字+运算符 → calc（参数 = 提取的算式）
    2. 含「今天/日期/星期/几号」 → today（参数 = ""）
    3. 含「字数/长度/几个字」 → len_text（参数 = 原文）
    4. 其余 → kb（参数 = 原文）
    """
    # ============ 你的代码 ============
    # 1. 预处理：中文运算符转英文
    text = text.replace("×", "*").replace("÷", "/")
    
    # 规则 1：计算器意图（检测数字与运算符或“算”字）
    if re.search(r"\d+\s*[+\-*/]", text) or "算" in text or "计算" in text:
        m = re.search(r"[\d+\-*/(). ]{3,}", text)
        return ("calc", (m.group(0) if m else text).strip())
        
    # 规则 2：日期意图
    if any(w in text for w in ["今天", "日期", "星期", "几号"]):
        return ("today", "")
        
    # 规则 3：字数统计意图
    if any(w in text for w in ["字数", "长度", "几个字", "多少字"]):
        return ("len_text", text)
        
    # 规则 4：兜底默认检索知识库
    return ("kb", text)
    # ====================================


def agent_loop(task):
    """TODO 2：多步任务的 Agent 循环 + 工具调度 + 轨迹输出

    步骤：
    1. 把 task 按「再/然后/；/，」拆成子任务列表（re.split）
    2. 对每个子任务：classify_intent 识别意图 → TOOLS[tool](arg) 调用工具
    3. 逐步打印 Thought / Action / Observation，最后打印 Final Answer
    """
    # ============ 你的代码 ============
    # 1. 切分子任务并去除首尾空白
    subtasks = [s.strip() for s in re.split(r"[再然后；;，,]", task) if s.strip()]
    print(f"Thought: 任务可拆分为 {len(subtasks)} 个子任务")
    
    results = []
    # 2. 依次进入感知-规划-行动-观察循环
    for i, st in enumerate(subtasks, 1):
        tool, arg = classify_intent(st)
        print(f"Thought: 子任务{i}「{st}」→ 需要工具 {tool}")
        print(f"Action: {tool}({arg!r})")
        
        # 实际调用工具函数获取环境反馈
        obs = TOOLS[tool](arg)
        print(f"Observation: {obs}")
        results.append(obs)
        
    # 3. 汇总子任务观察结果，输出最终回答
    print("Final Answer: " + "；".join(results))
    return results
    # ====================================


def main():
    print("=== 规则版任务型智能体 ===\n")
    tasks = [
        "帮我算 128×7，再查一下什么是图灵测试",
        "今天几号？然后算一下 3.5+2.5 是多少",
        "什么是反向传播？再统计一下这句话有几个字",
    ]
    for t in tasks:
        print(f"\n>> 任务：{t}")
        agent_loop(t)


if __name__ == "__main__":
    main()