import torch

# 导入 PyTorch 神经网络模块，并命名为 nn
import torch.nn as nn


# 定义一个简单的卷积神经网络，继承 nn.Module
class SimpleCNN(nn.Module):

    # 初始化函数：创建神经网络的各个网络层
    def __init__(self):
        # 调用父类 nn.Module 的初始化方法
        super().__init__()

        # ==============================
        # 第一部分：特征提取层
        # 主要负责从图片中提取特征
        # ==============================

        # 使用 Sequential 将多个网络层按顺序组合
        self.features = nn.Sequential(

            # 第一层卷积层
            # 输入通道：1（灰度图像）
            # 输出通道：16（提取16种特征）
            # 卷积核大小：3×3
            # padding=1：边缘填充1圈，保持图像尺寸不变
            nn.Conv2d(
                1, 16,
                kernel_size=3,
                padding=1
            ),

            # ReLU激活函数
            # 将负数变成0，增加网络的非线性表达能力
            nn.ReLU(),

            # 最大池化层
            # 池化窗口为2×2
            # 将特征图的宽和高缩小为原来的一半
            nn.MaxPool2d(kernel_size=2),

            # 第二层卷积层
            # 输入通道：16
            # 输出通道：32
            # 卷积核大小：3×3
            # padding=1，保持空间尺寸不变
            nn.Conv2d(
                16, 32,
                kernel_size=3,
                padding=1
            ),

            # ReLU激活函数
            nn.ReLU(),

            # 第二次最大池化
            # 特征图尺寸再次缩小一半
            nn.MaxPool2d(kernel_size=2)
        )

        # ==============================
        # 第二部分：分类层
        # 根据提取的特征判断图片属于哪个类别
        # ==============================

        self.classifier = nn.Sequential(

            # 展平层
            # 将三维特征图转换为一维向量
            # 32×7×7 = 1568个特征
            nn.Flatten(),

            # 第一个全连接层
            # 输入1568个特征，输出128个神经元
            nn.Linear(32 * 7 * 7, 128),

            # ReLU激活函数
            nn.ReLU(),

            # Dropout随机失活
            # 训练时随机丢弃20%的神经元
            # 用于降低过拟合风险
            nn.Dropout(p=0.2),

            # 输出层
            # 输出10个数值，分别对应数字0~9
            # 这些数值是分类得分（Logits）
            nn.Linear(128, 10)
        )

    # 前向传播函数
    # 定义输入数据经过神经网络的计算过程
    def forward(self, x):

        # 第一步：通过卷积层和池化层提取图像特征
        x = self.features(x)

        # 第二步：将提取的特征送入分类层
        # 输出10个类别的预测得分
        return self.classifier(x)



if __name__ == "__main__":

    # 创建CNN模型
    model = SimpleCNN()

    # 模拟输入一批MNIST图片
    x = torch.randn(1, 1, 28, 28)

    # 输出原始图片尺寸
    print("输入尺寸：", x.shape)

    # 查看特征提取后的尺寸
    features = model.features(x)
    print("特征提取后：", features.shape)

    # 查看展平后的尺寸
    flatten = nn.Flatten()(features)
    print("展平后：", flatten.shape)

    # 查看最终分类结果
    output = model(x)
    print("最终输出：", output.shape)
