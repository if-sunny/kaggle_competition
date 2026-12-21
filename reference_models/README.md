# 基础网络与品类权重

在仓库根目录运行 `python -m experiments.hybrid_nine`，比较加入时间卷积和门店图网络前后的预测误差。

- [nine.py](../experiments/nine.py) 定义两个新增网络。
- [hybrid_nine.py](../experiments/hybrid_nine.py) 加载本目录的模型，按历史窗口选择权重。

修改本目录的 Python 文件或 `config.json` 后，混合实验会切换缓存目录。
