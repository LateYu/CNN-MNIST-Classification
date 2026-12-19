![MNIST 测试准确率 98.77%，两张真实标签为 8 的样本分别被识别为 8 和 2](assets/mnist.svg)

# 基于 PyTorch CNN 的手写数字识别实训

[![自动测试](https://github.com/LateYu/CNN-MNIST-Classification/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/LateYu/CNN-MNIST-Classification/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45%2B-C53940)

用两层卷积网络识别 0–9 的手写数字。仓库附带[训练好的权重](weights/mnist_cnn.pth)和 [11 张测试样本](images/)，安装依赖后就能用 Streamlit 上传图片、查看前三名预测和混淆矩阵，无需先下载完整数据集。

**[图解模型原理](#图解模型原理) · [快速开始](#快速开始) · [识别案例](#识别案例) · [实验结果](#实验结果) · [九课学习路线](#九课学习路线) · [常见问题](docs/09-常见问题.md)**

## 图解模型原理

![数字 8 经过两次卷积与池化，得到 32 张 7 × 7 的特征图，最终预测为 8](assets/forward.png)

看中间两组小图，同一张 8 在不同通道里亮起来的地方各不相同。第一组还能看出笔画轮廓，第二组只剩下一些亮块。模型把这 32 张小图展平成 1,568 个数，综合这些信息给 0–9 打分。

### 卷积核如何提取特征

![卷积核与输入小块逐项相乘，求和并加上偏置，得到 1.43](assets/convolution.png)

卷积核每次看一小块像素。把对应位置的数相乘，再把 9 个乘积加起来，最后加上偏置，就得到 **1.43**。向右移动一格，重复计算，就得到下图中的 **1.95**。

### ReLU 与最大池化

![ReLU 将负数变为零，最大池化从每个彩色区域中取出最大值](assets/pooling.png)

看中间图左上角的绿色区域。ReLU 把负数变成 0，正数保持不变。最大池化从每组 4 个数中只留下最大的那个，所以绿色区域留下了 **1.95**。这样，整张特征图的宽和高都缩小了一半。

[跟着数字算一遍卷积和池化](docs/04-网络结构.md) · [看看模型认错时的分数](docs/07-图片预测.md)

## 快速开始

建议使用 Python 3.10 或 3.11，先在终端创建虚拟环境。

```bash
git clone https://github.com/LateYu/CNN-MNIST-Classification.git
cd CNN-MNIST-Classification
python -m venv .venv
```

macOS 和 Linux 执行 `source .venv/bin/activate`，Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`。若系统只有 `python3`，创建环境时用它代替 `python`。

```bash
python -m pip install -r requirements.txt
python check_project.py
python -m streamlit run app.py
```

打开终端显示的本地地址，选择数字或上传单个数字的 PNG、JPG 图片。切换到「测试结果」可以查看各数字的误判去向。

## 识别案例

![两张 8 的前三名预测对比，第一张识别正确，第二张被误判为 2](assets/scores.png)

**两张 8，为什么一张被认成了 2？** 在界面中依次选择「8」和「误判案例」，对照上半圈的开口和下方的笔画。也可以在终端复现。

```bash
python predict.py images/8.png --weights weights/mnist_cnn.pth
python predict.py images/error.png --weights weights/mnist_cnn.pth
```

| 测试集索引 | 真实标签 | 第一名 | 分数 |
| --- | --- | --- | --- |
| [61](images/8.png) | 8 | 8 | 99.98% |
| [582](images/error.png) | 8 | 2 | 98.57% |

第二张图里，真实类别 8 只得到 1.06%。Softmax 分数反映模型在十个候选数字之间的偏好。即使输入超出训练范围，模型仍会选出一个数字。

## 实验结果

在 CPU 上用仓库权重评估 [MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) 官方测试集。下表来自[完整报告](results/report.json)，每次重新训练的结果可能不同。

| 准确率 | 正确 | 错误 | 模型参数 |
| :---: | :---: | :---: | :---: |
| **98.77%** | 9,877 | 123 | 206,922 |

最常见的三种误判是 **7 → 2（15 张）**、**4 → 9（7 张）**，以及并列第三的多种组合（各 6 张）。[查看完整混淆矩阵](docs/06-模型评估.md)。

### 复测与重新训练

在仓库根目录执行。首次运行会下载 MNIST 到 `data/`。

```bash
# 复测随仓库发布的模型，报告写入 outputs/report.json
python evaluate.py

# 从头训练 3 轮，评估新权重
python train.py
python evaluate.py --weights checkpoints/mnist_cnn.pth --output outputs/local.json
python predict.py images/7.png --weights checkpoints/mnist_cnn.pth
```

`train.py` 会覆盖 `checkpoints/mnist_cnn.pth`，保留 `weights/` 下的发布权重。界面和默认评估使用发布权重，命令行预测优先使用本地训练权重。省略图片路径时，`predict.py` 会预测 MNIST 测试集前 5 张图片。

## 九课学习路线

| 课程 | 动手任务 |
| --- | --- |
| [01 环境配置](docs/01-环境配置.md) | 检查解释器、依赖和权重 |
| [02 数据集](docs/02-数据集.md) | 读取测试集并核对样本标签 |
| [03 图像预处理](docs/03-图像预处理.md) | 对比白底黑字和黑底白字 |
| [04 网络结构](docs/04-网络结构.md) | 推算每层输出和参数量 |
| [05 模型训练](docs/05-模型训练.md) | 跟踪一次参数更新 |
| [06 模型评估](docs/06-模型评估.md) | 用混淆矩阵计算召回率 |
| [07 图片预测](docs/07-图片预测.md) | 复现高分误判 |
| [08 对照实验](docs/08-对照实验.md) | 控制随机性，对比 Dropout |
| [09 常见问题](docs/09-常见问题.md) | 排查路径、下载与预测偏差 |

[贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md)
