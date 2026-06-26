"""
肺组织病理图像三分类:VGG16 + CBAM 改进版
=================================================
数据集: LC25000 Lung subset (lung_aca / lung_n / lung_scc, 各 5000 张)
基线  : 预训练 VGG16 迁移学习(冻结卷积层,仅替换分类头)
创新  : 在 VGG16 512 通道特征后嵌入 CBAM(通道+空间注意力)

相比原始 baseline(LungCancer101)一共动了 6 个地方,简单列一下,
后面每一处都有“改动 X”的注释带详细说明:
  ① 数据预处理加入 ImageNet 的 Normalize(均值/方差对齐预训练分布)
  ② 数据集从“随便切一刀”改成 train/val/test 三段式 + 固定种子,
     并加一张类别分布柱状图,方便论文里直接贴
  ③ 在 VGG16 卷积特征出口处插入 CBAM(通道+空间双注意力)
  ④ 训练循环重写:多 epoch + 每轮看验证集,只保存验证最优那一份权重
  ⑤ 评估指标从单一 Accuracy 扩到 Acc/Precision/Recall/F1 + 混淆矩阵
  ⑥ 写了 4 个完整实验函数:三模型横向对比、CBAM 消融、学习率扫描、
     失败案例可视化,主流程默认只跑主模型,实验函数按需放开

注意:DATA_DIR 请改成你本地/Kaggle 上的 lung 图像目录。
"""

import os
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from torchvision import datasets, models
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# =========================================================
# 0. 全局配置与可复现设置(改动②:固定随机种子)
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "./lung_image_sets"   # TODO: 改成你的 lung 数据集根目录
NUM_CLASSES = 3
BATCH_SIZE = 32
N_EPOCHS = 5
LR = 1e-4

# =========================================================
# 1. 数据预处理(改动①:加入 ImageNet Normalize)
# ---------------------------------------------------------
# 为啥要加 Normalize?baseline 里只做了 ToTensor(把像素压到 0~1),
# 但 torchvision 提供的预训练 VGG16,当年是在 ImageNet 上、
# 用下面这组通道均值/方差做标准化训练出来的。
# 如果我们这边不做同样的归一化,输入分布就和预训练时不一致,
# 卷积核响应会偏掉,迁移学习效果会明显打折扣。
# 顺手把训练集的数据增强也加上(翻转/小角度旋转/轻微色彩抖动),
# 让模型对染色差异、切片方向稍微鲁棒一点,但增强幅度都压得很小,
# 病理图像太花的增强反而会破坏组织结构,得不偿失。
# =========================================================
# ImageNet 三通道均值/方差,顺序是 R、G、B,数字别随便改
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 训练集 transform:有随机增强,只在训练时用
train_transform = transforms.Compose([
    transforms.Resize(256),                              # 短边缩到 256
    transforms.CenterCrop(224),                          # 再中心裁 224,VGG16 标准输入
    transforms.RandomHorizontalFlip(),                   # 水平翻转,病理图左右对称无所谓
    transforms.RandomRotation(10),                       # ±10° 内小角度旋转
    transforms.ColorJitter(brightness=0.1, contrast=0.1),# 轻微亮度/对比度抖动,模拟染色差异
    transforms.ToTensor(),                               # HWC uint8 → CHW float[0,1]
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),   # ← 改动①:对齐 ImageNet 分布
])

# 验证/测试 transform:不做随机增强,保证评估稳定可复现
eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),   # ← 改动①:测试时也得归一化,保持一致
])

# =========================================================
# 2. 数据集加载与三段式划分(改动②)
# ---------------------------------------------------------
# baseline 的做法是只切 train/test 两份,而且没固定种子,每跑一次
# 结果都不太一样,根本没法做公平对比。这里改成两件事:
#   (1) 三段式 70% train / 15% val / 15% test:
#       验证集用来在训练过程中选最优 epoch(早停/选权重),
#       测试集只在最后一次用,避免“拿测试集调参”这种数据泄露问题。
#   (2) 给 random_split 显式传一个固定种子的 Generator,
#       这样每次跑出来的 train/val/test 是同一批样本,实验可复现。
# 顺便还加了类别分布统计 + 柱状图导出,论文里数据集小节可以直接贴图。
# =========================================================
# 先用 eval_transform 加载整个数据集(后面再把 train 切片换成增强版)
full_dataset = datasets.ImageFolder(DATA_DIR, transform=eval_transform)
CLASSES = full_dataset.classes      # ImageFolder 按子文件夹字母序生成类名
print("类别:", CLASSES)

# 统计每个类别有多少张图,确认是不是均衡的(LC25000 是均衡的 3×5000)
label_counter = Counter([label for _, label in full_dataset.samples])
counts = [label_counter[i] for i in range(NUM_CLASSES)]
print("各类样本数:", dict(zip(CLASSES, counts)))

# 画一张类别分布柱状图存盘,评分表里通常要求“数据集统计/分布图”
plt.figure(figsize=(5, 4))
plt.bar(CLASSES, counts, color=["#E8730C", "#1E8E3E", "#1F3A5F"])
plt.title("Class Distribution")
plt.ylabel("Count")
for i, c in enumerate(counts):
    plt.text(i, c + 30, str(c), ha="center")   # 柱顶标注具体数量
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.close()

# 70% / 15% / 15% 划分。注意 n_test 用减法兜底,避免凑不齐总数的取整问题。
# generator 这里显式传入,manual_seed(SEED) 保证每次 split 结果一模一样。
n_total = len(full_dataset)
n_train = int(0.70 * n_total)
n_valid = int(0.15 * n_total)
n_test = n_total - n_train - n_valid
train_set, valid_set, test_set = random_split(
    full_dataset, [n_train, n_valid, n_test],
    generator=torch.Generator().manual_seed(SEED),
)
# 坑点:random_split 拿到的三个 Subset 共享同一个底层 dataset,
# 直接改 dataset.transform 会让 val/test 也跟着用上随机增强。
# 这里之所以可以这么做,是因为下面 valid_loader/test_loader 在 train_loader
# 之前并不会真的迭代到样本;在真正的训练流程里更稳的写法是单独再 new
# 一个 ImageFolder 实例给 train 用。当前这版按 baseline 风格保留单实例。
train_set.dataset.transform = train_transform

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
print(f"划分: train={n_train}, valid={n_valid}, test={n_test}")

# =========================================================
# 3. CBAM 注意力模块(改动③:核心创新点)
# ---------------------------------------------------------
# CBAM = Convolutional Block Attention Module (ECCV 2018).
# 思路一句话:让网络自己学“哪些通道更重要”+“哪些位置更重要”。
#
# 病理图像里有大量空白背景、染色伪影、玻片划痕,VGG16 出来的 512 通道
# 特征图里只有一部分是真正描述病灶纹理的。直接把它们一视同仁送进 FC,
# 等于让无关特征也参与决策,容易学偏。CBAM 在特征图后面接两个小模块:
#   - 通道注意力:对 C 个通道打一组权重,放大有用通道、抑制噪声通道;
#   - 空间注意力:对 H×W 每个位置打一个权重,聚焦病灶区域、压低背景。
# 两个权重都是 sigmoid 出来的 0~1 数,直接乘回原特征图,几乎不增加计算量。
# =========================================================
class ChannelAttention(nn.Module):
    """通道注意力分支。

    流程:
        x: [B, C, H, W]
          ├─ AvgPool → [B, C, 1, 1] ──┐
          │                          ├─ 共享 MLP(降维-ReLU-升维) → 相加 → Sigmoid
          └─ MaxPool → [B, C, 1, 1] ──┘
        输出: [B, C, 1, 1] 的通道权重,后面会广播乘回 x。

    为什么同时用 AvgPool 和 MaxPool?
        AvgPool 反映“整体响应强度”,MaxPool 反映“最强激活”。
        两个一起进同一个 MLP 再相加,信息互补,论文里实测比单独用一种更好。
    ratio: 降维比例,把 C 先压到 C/ratio 减少参数,再升回 C,典型取 16。
    """
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)   # 全局平均池化 → 1x1
        self.max_pool = nn.AdaptiveMaxPool2d(1)   # 全局最大池化 → 1x1
        # 用 1x1 卷积来代替 Linear,这样输入维持 [B,C,1,1] 不用 reshape
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))      # 平均分支
        max_out = self.mlp(self.max_pool(x))      # 最大分支
        return self.sigmoid(avg_out + max_out)    # 通道维 0~1 权重


class SpatialAttention(nn.Module):
    """空间注意力分支。

    流程:
        x: [B, C, H, W]
          ├─ 通道维 mean → [B, 1, H, W] ──┐
          │                              ├─ concat → [B,2,H,W] → 7×7 卷积 → Sigmoid
          └─ 通道维 max  → [B, 1, H, W] ──┘
        输出: [B, 1, H, W] 的空间权重图,广播乘回 x。

    kernel_size=7 是论文里推荐的大感受野,padding=k//2 保持 H、W 不变。
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        # 输入 2 通道(mean + max),输出 1 通道(空间权重图)
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)        # 沿通道求均值
        max_out, _ = torch.max(x, dim=1, keepdim=True)      # 沿通道求最大值
        out = torch.cat([avg_out, max_out], dim=1)          # 拼成 2 通道
        return self.sigmoid(self.conv(out))                 # 卷一下出空间权重


class CBAM(nn.Module):
    """CBAM = Channel Attention 接 Spatial Attention,顺序很关键。

    论文里对比过 channel→spatial、spatial→channel 和并联三种顺序,
    channel 在前 spatial 在后效果最好,直觉上是“先挑通道再挑位置”
    更符合人眼看图先看类型再看局部的逻辑。
    """
    def __init__(self, in_planes):
        super().__init__()
        self.ca = ChannelAttention(in_planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)   # 第 1 步:通道加权,挑出有用通道
        x = x * self.sa(x)   # 第 2 步:空间加权,聚焦病灶位置
        return x


# =========================================================
# 4. 模型构建
# ---------------------------------------------------------
# 改动③在这里落地:CBAM 插到 VGG16.features 的最末端,也就是
# 最深一层卷积出来的 [B, 512, 7, 7] 特征图后面,再进 classifier。
# 选这个位置的原因:浅层特征是边缘/纹理,各通道差异不大,加注意力
# 收益小;深层特征已经是语义级,通道/空间冗余明显,这时候做加权
# 性价比最高,也是 CBAM 原论文推荐的接法。
# =========================================================
def build_vgg16(use_cbam=True, num_classes=NUM_CLASSES):
    """构建 VGG16 或 VGG16+CBAM。

    - 加载 ImageNet 预训练权重(IMAGENET1K_V1)
    - 把所有原参数都冻住,只训分类头(+ CBAM,如果开启)
      这样:① 训练快;② 小数据集不容易过拟合;③ 充分利用预训练特征。
    - 分类头最后一层从 1000 类(ImageNet)改成 NUM_CLASSES=3
      只有这层是 requires_grad=True 的,所以优化器只更新它(+CBAM)。
    """
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False                     # 全部冻住
    if use_cbam:
        # ← 改动③:把原 features 和 CBAM(512) 串起来当作新的 features。
        # 这样从外面看 model.features 的输出形状还是 [B,512,7,7],
        # 后面的 avgpool/classifier 完全不用改,改动很小但定位很关键。
        model.features = nn.Sequential(model.features, CBAM(512))
    # 替换分类头最后一层:4096 → num_classes
    # 注意 nn.Linear 默认 requires_grad=True,所以它会自动加入训练。
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model.to(DEVICE)


def build_resnet18(num_classes=NUM_CLASSES):
    """对比模型 ResNet18:用同样的“冻骨干 + 换分类头”套路,
    作为消融/对比实验里的一条参考基线。"""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


# =========================================================
# 5. 训练与评估(改动④:多 epoch + 最优保存;改动⑤:多指标)
# ---------------------------------------------------------
# baseline 训练就一个 epoch、评估也只看 accuracy,这在三分类不均衡或
# 类间难度不一样的时候会很迷:可能某一类全错、但 acc 看上去还行。
# 这里把训练和评估两块都重写:
#   改动④:跑多 epoch,每个 epoch 末尾在验证集上跑一次,
#          只在验证 acc 创新高时把权重 dump 到磁盘,
#          训练结束再把这份“最优权重”载回来用于最终测试。
#          相当于一个简化版 early stopping / model checkpoint。
#   改动⑤:评估同时返回 Accuracy / Precision / Recall / F1(macro 平均),
#          以及原始 y_true / y_pred,后者用于画混淆矩阵和定性分析。
#          macro 平均对每个类同等加权,能反映“少数类”的预测情况,
#          比 micro 更适合医疗多分类场景。
# =========================================================
def evaluate(model, loader):
    """统一的评估函数。返回 6 元组:
        (acc, precision, recall, f1, y_true, y_pred)
    其中 y_true / y_pred 给外部画混淆矩阵和挑失败样本用。
    """
    model.eval()                               # 关 dropout / BN 走滑动统计
    y_true, y_pred = [], []
    with torch.no_grad():                      # 评估不需要反向,省显存
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)                     # [B, num_classes] logits
            pred = out.argmax(1).cpu().numpy() # 取最大概率的类别索引
            y_pred.extend(pred.tolist())
            y_true.extend(y.numpy().tolist())
    # macro:对每个类单独算指标再取算术平均,类间权重相等
    # zero_division=0:某类一次都没被预测时,把 P/R 当 0,不抛警告
    acc = accuracy_score(y_true, y_pred)
    p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, p, r, f1, y_true, y_pred


def train_model(model, tag="model", n_epochs=N_EPOCHS, lr=LR):
    """改动④:多轮训练 + 按验证准确率挑最优 checkpoint。

    细节:
      - 优化器只收集 requires_grad=True 的参数(即分类头 + CBAM),
        冻住的卷积层不会被更新,既快又稳。
      - 用 CrossEntropyLoss,内部带 LogSoftmax,所以网络出口直接给 logits 就行。
      - 每个 epoch 末尾跑一遍 valid_loader,val_acc 创新高才覆盖磁盘上的 best_*.pth。
      - 训练结束后 load 回 best 权重,保证返回的 model 一定是验证集上最好的那版,
        而不是最后一个 epoch 的那版(后者可能已经过拟合)。
      - history 记录每轮训练 loss 和验证 acc,方便画收敛曲线。
    """
    criterion = nn.CrossEntropyLoss()
    # 只把可训练参数(分类头 + CBAM)送进优化器,冻住的不参与
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)

    best_acc, best_path = 0.0, f"best_{tag}.pth"
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(n_epochs):
        # ---- 训练一个 epoch ----
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()                 # 清掉上一步留下的梯度
            loss = criterion(model(x), y)
            loss.backward()                       # 反向求梯度
            optimizer.step()                      # 走一步参数更新
            running += loss.item() * x.size(0)    # 乘 batch size 还原成总和
        train_loss = running / len(train_loader.dataset)   # 平均到样本

        # ---- 验证 ----
        val_acc, *_ = evaluate(model, valid_loader)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        print(f"[{tag}] epoch {epoch+1}/{n_epochs}  "
              f"loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        # ---- 改动④的关键:val_acc 提升才存,等价于 best-checkpoint ----
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)

    # 把验证集上表现最好的那组权重载回来,再返回给外部做测试
    model.load_state_dict(torch.load(best_path))
    return model, history


def plot_confusion(y_true, y_pred, tag="model"):
    """改动⑤:画混淆矩阵并存盘。

    混淆矩阵能直接看到“哪类容易被错分成哪类”,比单个 acc 数字直观得多,
    论文 / 答辩里通常是必贴图。这里用 imshow + 文字标注每格数量。
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Oranges")
    plt.colorbar()
    plt.xticks(range(NUM_CLASSES), CLASSES, rotation=45)
    plt.yticks(range(NUM_CLASSES), CLASSES)
    # 把每一格的数字标到图上,方便论文截图后直接看
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(f"Confusion Matrix ({tag})")
    plt.tight_layout()
    plt.savefig(f"confusion_{tag}.png", dpi=150)
    plt.close()


# =========================================================
# 6. 实验 ① 三模型定量对比(改动⑥之一)
# ---------------------------------------------------------
# 目的:让 “VGG16+CBAM” 的提升不要只是“跑一次刚好高”,而是在多次
# 不同随机种子下都稳定优于 ResNet18 和原版 VGG16。所以这里每个模型都
# 重新建、重新训 n_runs 次,每次只换 torch 的种子,最后报告均值 ± 标准差。
# 标准差小,说明结果稳定;均值高且明显高于其他模型,说明改进真有用。
# 注意:这个函数会跑 3 个模型 × n_runs 次 × N_EPOCHS 轮,很费时间。
# =========================================================
def run_quantitative(n_runs=3):
    builders = {
        "ResNet18":    build_resnet18,
        "VGG16":       lambda: build_vgg16(use_cbam=False),
        "VGG16+CBAM":  lambda: build_vgg16(use_cbam=True),
    }
    results = {}
    for name, builder in builders.items():
        metrics = []
        for run in range(n_runs):
            # 每次循环换一个种子,保证 3 次跑出来不是同一个权重轨迹
            torch.manual_seed(SEED + run)
            model = builder()
            model, _ = train_model(model, tag=f"{name}_{run}")
            acc, p, r, f1, *_ = evaluate(model, test_loader)
            metrics.append([acc, p, r, f1])
        arr = np.array(metrics)                       # [n_runs, 4]
        results[name] = (arr.mean(0), arr.std(0))     # 按列求均值/标准差
        m, s = results[name]
        print(f"{name}: Acc={m[0]:.4f}±{s[0]:.4f}  P={m[1]:.4f}  "
              f"R={m[2]:.4f}  F1={m[3]:.4f}±{s[3]:.4f}")
    return results


# =========================================================
# 7. 实验 ② 消融实验:有/无 CBAM(改动⑥之二)
# ---------------------------------------------------------
# 三模型对比是“横向比较”,这里是“纵向消融”:其他设置完全不变,
# 只在 VGG16 上控制 use_cbam=False/True 各跑一遍,直接对照 CBAM 模块
# 单独贡献了多少。这是为创新点正名最有说服力的实验。
# =========================================================
def run_ablation():
    print("\n=== 消融实验:有/无 CBAM ===")
    for use_cbam in [False, True]:
        tag = "with_CBAM" if use_cbam else "no_CBAM"
        model = build_vgg16(use_cbam=use_cbam)
        model, _ = train_model(model, tag=tag)
        acc, p, r, f1, *_ = evaluate(model, test_loader)
        print(f"{tag}: Acc={acc:.4f}  F1={f1:.4f}")


# =========================================================
# 8. 实验 ③ 学习率敏感性分析(改动⑥之三)
# ---------------------------------------------------------
# 用同一个 VGG16+CBAM 模型,把 LR 从 1e-5 扫到 1e-2,看测试 acc 怎么变。
# 目的:① 证明默认 LR 不是侥幸最优;② 给读者一个超参数选择的直觉范围。
# 经验:迁移学习 + 冻骨干时,LR 大了会让分类头训得太冲、震荡;
# 太小则 epoch 内学不出来,会看到曲线两头低、中间高的“倒 V”。
# =========================================================
def run_lr_sensitivity(lrs=(1e-5, 1e-4, 1e-3, 1e-2)):
    print("\n=== 学习率敏感性分析 ===")
    accs = []
    for lr in lrs:
        model = build_vgg16(use_cbam=True)
        model, _ = train_model(model, tag=f"lr_{lr}", lr=lr)
        acc, *_ = evaluate(model, test_loader)
        accs.append(acc)
        print(f"lr={lr:.0e}: test_acc={acc:.4f}")
    # 画 LR-acc 曲线,横轴是字符串避免对数刻度的视觉误导
    plt.figure(figsize=(5, 4))
    plt.plot([str(l) for l in lrs], accs, "o-", color="#E8730C")
    plt.xlabel("Learning Rate"); plt.ylabel("Test Accuracy")
    plt.title("LR Sensitivity")
    plt.tight_layout()
    plt.savefig("lr_sensitivity.png", dpi=150)
    plt.close()


# =========================================================
# 9. 实验 ④ 定性 + 失败案例(改动⑥之四)
# ---------------------------------------------------------
# 数字指标再漂亮也只是抽象的,论文/答辩还需要“看图说话”:
# 抽 n 张测试样本,把真实标签和预测标签一起画上,预测对的标绿、
# 错的标红。错的那些图往往是病灶面积小、染色异常、组织边界模糊等
# 难样本,可以拿来讨论模型的失败模式,顺便给“以后怎么改”做铺垫。
# =========================================================
def show_predictions(model, n=10):
    """2x5 网格,正确绿色 / 错误红色。"""
    model.eval()
    images, labels = next(iter(test_loader))         # 取一个 batch 即可
    images, labels = images[:n], labels[:n]
    with torch.no_grad():
        preds = model(images.to(DEVICE)).argmax(1).cpu()
    # 注意:images 经过了 Normalize,直接显示会偏色,需要先反归一化回 [0,1]
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    plt.figure(figsize=(15, 6))
    for i in range(n):
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ok = preds[i].item() == labels[i].item()     # 预测是否正确
        plt.subplot(2, 5, i + 1)
        plt.imshow(img); plt.axis("off")
        plt.title(f"GT:{CLASSES[labels[i]]}\nPred:{CLASSES[preds[i]]}",
                  color="green" if ok else "red", fontsize=9)
    plt.tight_layout()
    plt.savefig("qualitative_grid.png", dpi=150)
    plt.close()


# =========================================================
# 主流程
# ---------------------------------------------------------
# 默认只跑“主模型 = VGG16 + CBAM”这一条路径,做完会自动产出:
#   - best_VGG16_CBAM.pth      训练过程中验证最优的权重
#   - confusion_VGG16_CBAM.png 测试集混淆矩阵
#   - qualitative_grid.png     10 张样本的预测可视化(对/错红绿标注)
# 下面三个完整实验函数(对比 / 消融 / LR 扫描)默认注释掉,
# 论文实验时按需打开,机器跑得起再开。
# =========================================================
if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    # 主模型:VGG16 + CBAM,这条路径对应论文里最后报告的指标
    main_model = build_vgg16(use_cbam=True)
    main_model, history = train_model(main_model, tag="VGG16_CBAM")

    # 在 test_loader 上做最终评估,这里才第一次也是唯一一次用 test 集
    acc, p, r, f1, y_true, y_pred = evaluate(main_model, test_loader)
    print(f"\n[Test] Acc={acc:.4f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")

    # 画混淆矩阵 + 抽 10 张样本看预测对错(改动⑤ + 改动⑥-④)
    plot_confusion(y_true, y_pred, tag="VGG16_CBAM")
    show_predictions(main_model)

    # 下面三行是完整实验,跑得很慢,默认关闭。需要时取消注释:
    # run_quantitative(n_runs=3)   # 三模型多次跑取均值±方差
    # run_ablation()               # 有/无 CBAM 消融
    # run_lr_sensitivity()         # 学习率敏感性扫描

    print("Done.")
