"""在完整 MNIST 测试集上评估指定权重。"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST

from predict import ROOT, TRANSFORM, WEIGHTS, load_model


@torch.inference_mode()
def evaluate(model, loader):
    matrix = torch.zeros(10, 10, dtype=torch.long)
    for images, labels in loader:
        predictions = model(images).argmax(1)
        matrix += torch.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
    correct = int(matrix.diag().sum())
    total = int(matrix.sum())
    return dict(total=total, correct=correct, accuracy=correct / total,
                parameters=sum(p.numel() for p in model.parameters()),
                confusion_matrix=matrix.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/report.json")
    args = parser.parse_args()
    test = MNIST(ROOT / "data", train=False, download=True, transform=TRANSFORM)
    report = evaluate(load_model(args.weights), DataLoader(test, batch_size=128))
    report["sha256"] = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['correct']}/{report['total']}  准确率 {report['accuracy']:.2%}")
    print(args.output)


if __name__ == "__main__":
    main()
