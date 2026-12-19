"""离线校验仓库自带的权重、评估报告和预测样本。"""
import hashlib
import json

from PIL import Image

from predict import ROOT, WEIGHTS, load_model, prepare, scores


def main():
    report = json.loads((ROOT / "results/report.json").read_text())
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("仓库权重与评估报告不匹配")
    model = load_model()
    for name, expected in [(str(i), i) for i in range(10)] + [("error", 2)]:
        with Image.open(ROOT / f"images/{name}.png") as image:
            result = scores(model, prepare(image))
        if result.argmax().item() != expected:
            raise ValueError(f"{name}.png 预测与报告不符")
    print("离线自检通过，权重与报告一致，11 张样本预测符合预期。")


if __name__ == "__main__":
    main()
