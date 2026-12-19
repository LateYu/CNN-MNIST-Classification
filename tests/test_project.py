import json
import unittest

import torch
from PIL import Image, ImageOps
from streamlit.testing.v1 import AppTest

from evaluate import evaluate
from predict import ROOT, load_model, prepare
from train import run_epoch


class ProjectTest(unittest.TestCase):
    def test_training_step(self):
        model = load_model()
        x, y = torch.rand(2, 1, 28, 28), torch.tensor([1, 7])
        self.assertEqual(tuple(model(x).shape), (2, 10))
        before = model.classifier[-1].bias.detach().clone()
        run_epoch(model, [(x, y)], torch.nn.CrossEntropyLoss(),
                  torch.optim.Adam(model.parameters()), "cpu", True)
        self.assertFalse(torch.equal(before, model.classifier[-1].bias))

    def test_matrix_axes(self):
        report = evaluate(torch.nn.Identity(), [(torch.eye(10)[:2], torch.tensor([0, 7]))])
        self.assertEqual(report["accuracy"], 0.5)
        self.assertEqual(report["confusion_matrix"][7][1], 1)

    def test_report(self):
        report = json.loads((ROOT / "results/report.json").read_text())
        matrix = torch.tensor(report["confusion_matrix"])
        self.assertEqual(int(matrix.sum()), report["total"])
        self.assertEqual(int(matrix.diag().sum()), report["correct"])
        self.assertEqual(report["correct"] / report["total"], report["accuracy"])

    def test_image(self):
        with Image.open(ROOT / "images/7.png") as im:
            large = im.resize((100, 150))
            self.assertEqual(prepare(large).size, (28, 28))
            self.assertEqual(prepare(large), prepare(ImageOps.invert(large)))
        with self.assertRaises(ValueError):
            prepare(Image.new("L", (100, 100)))

    def test_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "7")
        app.radio[0].set_value("误判案例").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "2")
