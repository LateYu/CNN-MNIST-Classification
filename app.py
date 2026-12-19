"""运行 python -m streamlit run app.py。"""
import json

import streamlit as st
from PIL import Image

from predict import ROOT, load_model, prepare, scores

st.set_page_config(page_title="手写数字实验室", page_icon="✍️")
st.caption("MNIST   /   PYTORCH   ·   SimpleCNN")
st.title("手写数字实验室")
demo, report = st.tabs(["数字识别", "测试结果"])


@st.cache_resource
def get_model():
    return load_model()


def recognize():
    file = st.file_uploader("上传一张只含单个数字的图片，或选择下方样本", type=["png", "jpg", "jpeg"])
    if file is None:
        choice = st.radio("测试样本", [str(i) for i in range(10)] + ["误判案例"],
                          horizontal=True, index=7)
        file = ROOT / "images" / ("error.png" if choice == "误判案例" else choice + ".png")
        st.caption(f"真实标签为 {'8' if choice == '误判案例' else choice}")
    try:
        with Image.open(file) as image:
            digit = prepare(image)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        st.warning(f"无法读取数字。{exc}")
        return
    values, labels = scores(get_model(), digit).topk(3)
    left, right = st.columns([2, 3])
    left.image(digit.resize((224, 224), Image.Resampling.NEAREST), caption="模型输入 · 28 × 28")
    right.metric("识别结果", str(labels[0].item()))
    for label, value in zip(labels, values):
        right.progress(float(value), text=f"数字 {label.item()}　{value:.2%}")
    st.caption("模型只认识 0–9。即使图片不含数字，也可能得到很高的分数。")


with demo:
    recognize()

with report:
    data = json.loads((ROOT / "results/report.json").read_text())
    a, b, c = st.columns(3)
    a.metric("测试准确率", f"{data['accuracy']:.2%}")
    b.metric("识别正确", f"{data['correct']:,}")
    c.metric("识别错误", data["total"] - data["correct"])
    st.subheader("混淆矩阵")
    st.caption("行是真实数字，列是预测数字。选择一个数字查看误判去向。")
    matrix = data["confusion_matrix"]
    st.table({str(i): [row[i] for row in matrix] for i in range(10)})
    y = st.selectbox("真实数字", list(range(10)), index=7)
    row = matrix[y]
    st.write(f"共 {sum(row)} 张，识别正确 {row[y]} 张。")
    st.write("误判为 " + "、".join(f"{i}（{v} 张）" for i, v in
             sorted(enumerate(row), key=lambda x: -x[1]) if i != y and v))
