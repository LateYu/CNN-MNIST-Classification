import torch
from pathlib import Path
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 导入自定义的 CNN 模型
from model import SimpleCNN

# 运行一轮训练或测试，返回平均损失和准确率
def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)  # 训练模式或评估模式
    total_loss, correct, total = 0.0, 0, 0  # 累计损失、正确数、样本数

    for images, labels in loader:  # 按批次读取图片和标签
        images, labels = images.to(device), labels.to(device)  # 移到 CPU 或 GPU

        if training:
            optimizer.zero_grad()  # 清空上一步的梯度

        with torch.set_grad_enabled(training):  # 测试时不计算梯度
            logits = model(images)  # 前向传播，得到分类得分
            loss = criterion(logits, labels)  # 计算分类损失

            if training:
                loss.backward()  # 反向传播计算梯度
                optimizer.step()  # 更新模型参数

        total_loss += loss.item() * images.size(0)  # 累计本批次损失
        correct += (logits.argmax(dim=1) == labels).sum().item()  # 统计预测正确数
        total += labels.size(0)

    return total_loss / total, correct / total  # 平均损失、准确率

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先使用 GPU
    print(f"Using device: {device}")

    # 图像预处理：转张量并标准化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307, ), (0.3081, ))
    ])

    # 下载并加载 MNIST 训练集和测试集
    train_set = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST("./data", train=False, download=True, transform=transform)
    # 每批读取 64 张图片，训练集打乱顺序
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)

    model = SimpleCNN().to(device)  # 创建 CNN 模型
    criterion = nn.CrossEntropyLoss()  # 多分类交叉熵损失
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器

    epochs = 3  # 训练 3 轮
    for epoch in range(epochs):
        # 分别计算训练集和测试集的损失、准确率
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        test_loss, test_acc = run_epoch(model, test_loader, criterion, None, device, False)

        print(
            f"Epoch {epoch + 1} / {epochs} | "
            f"train loss: {train_loss:.4f}, train acc: {train_acc:.2%} | "
            f"test loss: {test_loss:.4f}, test acc: {test_acc:.2%}"
        )

    # 保存训练好的模型参数
    output_path = "./checkpoints/mnist_cnn.pth"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict":model.cpu().state_dict()}, output_path)
    print(f"Saved model to : {output_path}")


# 直接运行本文件时执行 main()
if __name__ == "__main__":
    main()