#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三 CNN 图像分类 —— 参考实现（教师版）

迁移学习：ResNet18（ImageNet 预训练）+ 冻结主干 + 训练分类头，CIFAR-10 三分类。
学生版见 exp3_scaffold.py。
依赖：torch + torchvision（CPU 即可）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torchvision.models import ResNet18_Weights
import matplotlib
import matplotlib.pyplot as plt

# 取 CIFAR-10 的 3 个类别（airplane=0, automobile=1, bird=2）
CLASSES = (0, 1, 2)
CLASS_NAMES = ("airplane", "automobile", "bird")
MEAN = [0.485, 0.456, 0.406]   # ImageNet 均值（ResNet18 预训练时的归一化）
STD = [0.229, 0.224, 0.225]    # ImageNet 标准差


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
    """从 CIFAR-10 取 3 类子集（教师已给）。

    CIFAR-10 原图 32×32，ResNet18 需要 224×224，故 Resize；并用 ImageNet 均值/方差归一化。
    返回 (train_loader, test_loader, num_classes)。
    """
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
    """题1 核心：加载预训练 ResNet18，冻结主干，替换分类头。

    返回 (model, 参数量信息)。
    """
    model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    # 冻结主干：所有参数的 requires_grad 设为 False
    for param in model.parameters():
        param.requires_grad = False
    # 替换最后一层分类头为 num_classes 类
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    """题1 核心：一个 epoch 的训练循环。

    返回平均 loss。注意：只训练分类头（主干已冻结，requires_grad=False）。
    """
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()
        total += inputs.size(0)
    return total_loss / total, total_correct / total


def evaluate(model, loader, device):
    """测试集准确率。"""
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
    """题2：可视化中间层特征图（教师已给，可直接调用）。

    用 forward hook 抓取指定层的输出，显示前 n_channels 个通道。
    img: 单张 (3, 224, 224) 的 tensor。
    """
    setup_chinese_font()
    activation = {}

    def hook_fn(module, inp, out):
        activation["out"] = out.detach()

    layer = dict(model.named_modules())[layer_name]
    handle = layer.register_forward_hook(hook_fn)
    model.eval()
    with torch.no_grad():
        model(img.unsqueeze(0))
    handle.remove()

    feat = activation["out"][0]              # (C, H, W)
    n = min(n_channels, feat.size(0))
    fig, axes = plt.subplots(1, n, figsize=(n * 2.8, 3.2))
    for i in range(n):
        f = feat[i].cpu().numpy()
        lo, hi = np.percentile(f, [2, 98])     # 用 2%~98% 分位裁剪增强对比度
        axes[i].imshow(f, cmap="viridis", vmin=lo, vmax=hi)
        axes[i].set_title(f"ch{i}")
        axes[i].axis("off")
    plt.suptitle(f"ResNet18 {layer_name} 前 {n} 个通道的特征图（不同通道检测不同特征）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"已保存特征图到 {out_path}")


# ---------- 进阶题（选做加分） ----------
# 注：不引入「从零训练」——CPU 上全网络训练（反向更新 11.18M 参数）太慢。
# 改为对比不同深度层的特征图，强化「CNN 层级表征」理解：
#   浅层 layer1 检测边缘/纹理，深层 layer4 检测更抽象的语义部件。
# 学生用自己写的 visualize_features 分别可视化 layer1 与 layer4 即可。


# ---------- 从零训练备注（可选加分，需显卡） ----------
# 从零训练 ResNet18（weights=None，不冻结，全网络反向更新 11.18M 参数）在 CPU 上很慢
# （几百张图也要十几分钟以上），建议有独立显卡的同学自愿尝试。
#
# PyTorch 对各厂商显卡的设备选择：
#   NVIDIA        → device="cuda"；torch.cuda.is_available()
#                   安装：pip install torch --index-url https://download.pytorch.org/whl/cu121
#   Apple Silicon → device="mps"；torch.backends.mps.is_available()（torch 2.0+ 内置）
#   AMD (ROCm)    → device="cuda"（ROCm 兼容 CUDA 接口）；torch.cuda.is_available()
#                   安装：pip install torch --index-url https://download.pytorch.org/whl/rocm6.1
#   华为昇腾 NPU  → device="npu"；import torch_npu 后 torch_npu.npu.is_available()
#                   安装：昇腾 CANN 工具链 + pip install torch_npu
#   Intel 显卡    → device="xpu"；import intel_extension_for_pytorch 后 torch.xpu.is_available()
#                   安装：pip install intel-extension-for-pytorch


def get_device():
    """自动检测可用显卡，回退 CPU（教师已给）。"""
    if torch.cuda.is_available():                 # NVIDIA 或 AMD(ROCm)
        return torch.device("cuda")
    if torch.backends.mps.is_available():         # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def train_from_scratch(device, n_train=400, n_test=100, epochs=10, batch_size=32):
    """从零训练 ResNet18（随机初始化，全网络训练）——供有显卡的同学参考。

    与迁移学习的区别：weights=None、不冻结主干、optimizer 用 model.parameters()。
    """
    train_loader, test_loader, _ = load_cifar_subset(n_train=n_train, n_test=n_test, batch_size=batch_size)
    model = models.resnet18(weights=None)     # 随机初始化（不加载预训练）
    model.fc = nn.Linear(model.fc.in_features, 3)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # 全网络参数
    criterion = nn.CrossEntropyLoss()
    for ep in range(epochs):
        loss, acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  [从零] epoch {ep+1}: loss {loss:.4f}, 训练准确率 {acc:.3f}")
    return evaluate(model, test_loader, device)


def main():
    device = "cpu"   # 学生统一用 CPU；本机可改 "mps" 加速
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

    # 题2 特征图可视化
    img, _ = test_loader.dataset[0]
    visualize_features(model, img)

    # 题3 进阶：对比不同深度层的特征图（浅层边缘纹理 vs 深层语义部件）
    print("\n[题3·进阶] 对比 layer1（浅层）vs layer4（深层）特征图：")
    visualize_features(model, img, layer_name="layer4", out_path="feature_maps_layer4.png")


if __name__ == "__main__":
    main()
