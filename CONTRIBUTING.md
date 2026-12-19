# 参与贡献

请在独立分支中修改，提交前从仓库根目录执行离线检查。

```bash
python check_project.py
python -m unittest discover -s tests -v
```

修改预处理时，请附上能复现问题的样本或合成输入。变更发布权重时，请同时更新评估报告、示例结果和首页指标。请勿提交完整数据集、本地训练目录或虚拟环境。
