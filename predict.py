# 导入 PyTorch 和数据处理模块
import torch
from torchvision import datasets, transforms
# 导入自定义 CNN 模型
from model import SimpleCNN

def main():
    # 选择运行设备：优先使用 CUDA，否则使用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 图像预处理，与训练时保持一致
    transform = transforms.Compose([
        transforms.ToTensor(),  # 转换为张量
        transforms.Normalize((0.1307, ), (0.3081, ))  # 标准化
    ])

    # 加载 MNIST 测试集
    test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)

    # 创建模型并加载训练好的权重
    model = SimpleCNN().to(device)
    checkpoint = torch.load("./checkpoints/mnist_cnn.pth", map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 切换到评估模式，关闭 Dropout
    model.eval()

    # 依次预测测试集中的前 5 张图片
    for index in range(5):
        # 获取图片及其真实标签
        image, label = test_set[index]
        # 预测时关闭梯度计算，减少资源消耗
        with torch.no_grad():
            # 增加批次维度，将图片送入模型
            logits = model(image.unsqueeze(0).to(device))
            # 使用 Softmax 将分类得分转换为概率
            probabilities = torch.softmax(logits, dim=1)[0]
            # 获取概率最大的类别
            prediction = probabilities.argmax().item()

        # 输出图片编号、真实标签、预测类别和置信度
        print(f"Test image index: {index}")
        print(f"True label: {label}")
        print(f"Predicted label: {prediction}")
        print(f"Confidence: {probabilities[prediction].item():.2%}")
        print("-" * 50)

# 程序入口
if __name__ == "__main__":
    main()
