#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三 CNN 图像分类 —— 学生脚手架

迁移学习：ResNet18（ImageNet 预训练）+ 冻结主干 + 训练分类头，CIFAR-10 三分类。
完成下面 3 处 TODO（对应 3 道必做题）即可运行。
依赖：torch + torchvision（CPU 即可）
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet18_Weights
import matplotlib
import matplotlib.pyplot as plt

CLASSES = (0, 1, 2)                                  # airplane, automobile, bird
CLASS_NAMES = ("airplane", "automobile", "bird")
MEAN = [0.485, 0.456, 0.406]                         # ImageNet 均值
STD = [0.229, 0.224, 0.225]                          # ImageNet 标准差


def setup_chinese_font():
    import matplotlib.font_manager as fm
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun",
        "PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "STHeiti", "Songti SC",
        "Noto Sans CJK SC", "Source Han Sans SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in candidates:
        if name in available:
            chosen = name
            break
    if chosen is None:
        for f in fm.fontManager.ttflist:
            if any(k in f.name for k in ("YaHei", "Hei", "Song", "CJK", "PingFang")):
                chosen = f.name
                break
    if chosen:
        matplotlib.rcParams["font.sans-serif"] = [chosen]
    matplotlib.rcParams["axes.unicode_minus"] = False


# ---------- 数据准备（教师已给） ----------

def load_cifar_subset(root="data", n_train=300, n_test=100, batch_size=32):
    """从 CIFAR-10 取 3 类子集（教师已给，无需改动）。"""
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    base_train = torchvision.datasets.CIFAR10(root, train=True, download=False, transform=transform)
    base_test = torchvision.datasets.CIFAR10(root, train=False, download=False, transform=transform)

    def subset(ds, n_per_class):
        targets = np.array(ds.targets)
        idx = []
        for c in CLASSES:
            idx.extend(np.where(targets == c)[0][:n_per_class].tolist())
        return Subset(ds, idx)

    train_ds = subset(base_train, n_train)
    test_ds = subset(base_test, n_test)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, len(CLASSES)


# ---------- 必做题 ----------

def build_model(num_classes=3):
    """TODO 1：加载预训练 ResNet18，冻结主干，替换分类头"""
    # 1. 加载预训练 ResNet18
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    
    # 2. 冻结主干：所有参数不计算梯度，不参与反向传播更新
    for param in model.parameters():
        param.requires_grad = False
        
    # 3. 替换最后一层全连接分类头（只训练这 1.5K 参数）
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    """TODO 2：一个 epoch 的训练循环"""
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # 训练标准 6 步
        optimizer.zero_grad()                                # 1. 清空梯度
        outputs = model(inputs)                              # 2. 前向传播
        loss = criterion(outputs, labels)                    # 3. 计算交叉熵损失
        loss.backward()                                      # 4. 反向传播求梯度
        optimizer.step()                                     # 5. 更新参数(仅fc层更新)
        
        # 统计批次 loss 和预测正确数
        total_loss += loss.item() * inputs.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()
        total += inputs.size(0)
        
    return total_loss / total, total_correct / total


def evaluate(model, loader, device):
    """测试集准确率（教师已给）。"""
    model.eval()
    total_correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total += inputs.size(0)
    return total_correct / total


def visualize_features(model, img, layer_name="layer1", n_channels=8, out_path="feature_maps.png"):
    """TODO 3：用 forward hook 可视化中间层特征图"""
    setup_chinese_font()
    activation = {}

    # 1. 定义 hook 回调函数，捕获中间层输出
    def hook_fn(module, inp, out):
        activation["out"] = out.detach()

    # 2. 找到目标层并注册 hook
    layer = dict(model.named_modules())[layer_name]
    handle = layer.register_forward_hook(hook_fn)
    
    # 3. 前向传播单张图片，触发 hook 截获特征
    model.eval()
    with torch.no_grad():
        model(img.unsqueeze(0))
    handle.remove()  # 拔掉 hook

    # 4. 提取特征图并画图
    feat = activation["out"][0]  # (C, H, W)
    n = min(n_channels, feat.size(0))
    fig, axes = plt.subplots(1, n, figsize=(n * 2.8, 3.2))
    for i in range(n):
        f = feat[i].cpu().numpy()
        lo, hi = np.percentile(f, [2, 98])  # 裁剪对比度，防止极端值影响显示
        axes[i].imshow(f, cmap="viridis", vmin=lo, vmax=hi)
        axes[i].set_title(f"ch{i}")
        axes[i].axis("off")
        
    plt.suptitle(f"ResNet18 {layer_name} 前 {n} 个通道的特征图（不同通道检测不同特征）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"已保存特征图到 {out_path}")


def main():
    device = "cpu"   # 学生统一用 CPU
    print(f"设备：{device}")

    train_loader, test_loader, num_classes = load_cifar_subset(n_train=300, n_test=100)
    print(f"数据：训练 {len(train_loader.dataset)} 张 / 测试 {len(test_loader.dataset)} 张，{num_classes} 类")

    # 题1 迁移学习
    model = build_model(num_classes).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"模型：ResNet18，总参数 {total/1e6:.2f}M，可训练(仅分类头) {trainable/1e3:.1f}K")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)  # 只优化分类头

    print("\n[题1] 迁移学习训练（冻结主干，只训分类头）：")
    for ep in range(2):
        avg_loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  epoch {ep+1}: loss {avg_loss:.4f}, 训练准确率 {acc:.3f}")
    test_acc = evaluate(model, test_loader, device)
    print(f"[题1] 测试集准确率 = {test_acc:.3f}")

    # 题2 特征图可视化（浅层 layer1）
    img, _ = test_loader.dataset[0]
    visualize_features(model, img)

    # 题3 进阶（已为你开启！）：对比深层 layer4 特征图，冲刺 A+
    print("\n[题3·进阶] 对比 layer1（浅层）vs layer4（深层）特征图：")
    visualize_features(model, img, layer_name="layer4", out_path="feature_maps_layer4.png")


if __name__ == "__main__":
    main()