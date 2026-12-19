"""识别单张数字图片，或查看 MNIST 测试集的前五个样本。"""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps, ImageStat
from torchvision import datasets, transforms

from model import SimpleCNN

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/mnist_cnn.pth"
LOCAL = ROOT / "checkpoints/mnist_cnn.pth"
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


def load_model(path=WEIGHTS, device="cpu"):
    model = SimpleCNN()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval()


def prepare(image):
    """统一为黑底亮字。保留原始 MNIST 图像，其他尺寸按比例缩放居中。"""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    canvas = Image.new("RGB", rgba.size, "white")
    canvas.paste(rgba, mask=rgba.getchannel("A"))
    gray = canvas.convert("L")
    if ImageStat.Stat(gray).mean[0] > 127:
        gray = ImageOps.invert(gray)
    if gray.getextrema()[1] - gray.getextrema()[0] < 15:
        raise ValueError("图片对比度过低，请换一张背景干净、笔迹清晰的数字图片。")
    if gray.size == (28, 28):
        return gray
    gray = ImageOps.autocontrast(gray)
    box = gray.point(lambda x: 255 if x > 60 else 0).getbbox()
    digit = ImageOps.contain(gray.crop(box), (20, 20), Image.Resampling.LANCZOS)
    result = Image.new("L", (28, 28))
    result.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return result


@torch.inference_mode()
def scores(model, image):
    batch = TRANSFORM(image).unsqueeze(0).to(next(model.parameters()).device)
    return model(batch).softmax(1)[0].cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    path = args.weights or (LOCAL if LOCAL.exists() else WEIGHTS)
    model = load_model(path)
    print(f"权重 {path}")
    if args.image:
        with Image.open(args.image) as image:
            samples = [(args.image.name, prepare(image))]
    else:
        test = datasets.MNIST(ROOT / "data", train=False, download=True)
        samples = [(f"#{i} 真实数字 {label}", image)
                   for i, (image, label) in enumerate(test[j] for j in range(5))]
    for name, image in samples:
        values, indices = scores(model, image).topk(args.top_k)
        print(name, "  ".join(f"{i} ({v:.2%})" for i, v in zip(indices, values)))


if __name__ == "__main__":
    main()
