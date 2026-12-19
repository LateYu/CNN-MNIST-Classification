# CNN 手写数字识别

使用 PyTorch 在 MNIST 数据集上训练卷积神经网络，识别 0 到 9 的手写数字。`model.py` 定义了两层卷积和两层全连接层组成的 SimpleCNN。

## 训练与预测

在项目根目录执行以下命令，建议使用 Python 虚拟环境。

```bash
python -m pip install -r requirements.txt
python train.py
python predict.py
```

首次运行需要联网下载 MNIST 到 `data/`。训练脚本优先使用 CUDA，也可在 CPU 上运行。每轮结束后会打印训练集和测试集的损失与准确率。

训练 3 轮后，脚本会将权重保存到 `checkpoints/mnist_cnn.pth`，覆盖同名文件。仓库不包含预训练权重，请先完成训练再运行预测脚本。预测脚本会输出测试集前 5 张图片的真实标签、预测类别和置信度。
