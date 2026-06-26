


LungCancer Enrich — VGG16 + CBAM 肺组织病理图像分类

在 Kaggle baseline LungCancer101 基础上改进的肺癌病理图像三分类项目。

数据集：LC25000 肺部子集 (lung_aca 肺腺癌 / lung_n 正常 / lung_scc 肺鳞癌，各 5000 张)。

相比 Baseline 的 6 处改动
#	改动	说明
①	数据预处理加归一化	transforms.Normalize 对齐 ImageNet 输入分布
②	三段式划分 + 统计可视化	70/15/15 + 固定种子 42 + 类别分布直方图
③	核心创新：CBAM 注意力	在 VGG16 512 通道特征后嵌入通道 + 空间注意力
④	多 epoch + 最优保存	由 1 轮改为多轮，按验证准确率保存最优权重
⑤	多指标评估	Accuracy / Precision / Recall / F1 (宏平均)+ 混淆矩阵
⑥	完整实验	三模型对比 / 消融 / 学习率敏感性 / 失败案例

快速开始
pip install torch torchvision scikit-learn matplotlib numpy
# 修改 vgg16_cbam_lung.py 中的 DATA_DIR 为你的 lung 数据集目录
python vgg16_cbam_lung.py
run_quantitative() / run_ablation() / run_lr_sensitivity() 为完整实验函数，在主流程中按需取消注释开启。

模型结构
输入 224×224×3
  → VGG16 卷积块(冻结,ImageNet 预训练)→ 512×7×7
  → CBAM(通道注意力 → 空间注意力)         ← 创新模块
  → AdaptiveAvgPool → 分类头 4096-4096-3
  → 3 类概率


参考文献
S. Woo, J. Park, et al. CBAM: Convolutional Block Attention Module. ECCV 2018.
K. Simonyan, A. Zisserman. Very Deep Convolutional Networks (VGG). ICLR 2015.
LC25000 Lung and Colon Cancer Histopathological Images Dataset, Kaggle.