# 自适应截线法（ALS）

[English](../README.md) · [实验复现](reproduction.md) · [数据集与对比方法出处](sources.csv)

给定运行设计域（ODD）、邻域半径和最低样本数，ALS 定位样本不足的区域，估计这些区域占整个 ODD 的体积比例，并计算覆盖图的空间误差上界。

![在同一空间分区上使用截线裁剪后，灰色未确定区域的占比从 55.5% 降至 19.9%。](clipping.png)

图中八个圆心是合成观测点，覆盖条件为半径内至少有一个观测。绿色表示覆盖，橙色表示缺口，灰色表示需要进一步判断的区域。两幅图使用相同的初始分区。

## 快速运行

在 Linux 或 WSL2 中安装 Python 3.12 和支持 C++17 的 g++，然后在仓库根目录执行以下命令。首次运行会在源码目录内编译动态库。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

示例在单位正方形中心放置一条观测，覆盖半径为 0.25。未覆盖比例的解析值约为 0.80365046，可用来检查计算结果。无需下载视觉数据集。

## 用自己的数据评估

每行代表同一目标类别的一条观测。先按任务定义将坐标归一化到单位区间。当前接口支持二维和四维输入，可通过 `boxes` 指定内部互不重叠的多个合法区域。若第一个坐标是周期为 1 的角度，可指定 `periodic=(0,)`。

```python
from als import ALS

model = ALS([[0.01, 0.5], [0.05, 0.5]], k=2, rho=0.1, periodic=(0,), nodes=255)
print(model.predict([[0.99, 0.5], [0.50, 0.5]], verify=True))
print(model.bounds())
print(model.estimate(lines=4096, seed=42))
print(model.spatial_error())
print(model.witnesses()[:3])
```

- `True` 表示半径内观测数少于 k。距离恰好等于半径的观测也计入。开启 `verify` 后，数值上无法确定的查询会回查原始样本。
- `bounds()` 给出未覆盖比例的上下界，`estimate()` 对尚未确定的区域做随机化截线积分。
- `spatial_error()` 返回固定覆盖图的空间误差上界及 IoU 下界。该保证要求区域分类正确、候选观测及周期副本完整、数值误差界有效。随机积分的估计误差需另行评估。
- `witnesses()` 返回已确定的缺口及其中的代表点。体积很小的缺口仍可能完全落在未确定区域内。

## 核验论文结果

直接执行 `python scripts/verify_results.py` 即可离线核验论文表 XII 和表 XVI 的核心结果。执行 `python scripts/check_rerun.py` 可对照另一次独立计时。两条命令仅依赖 Python 标准库。

本仓库提供上述两组实验的代码、参数、计时记录和统计结果。数据来源为 LARD V2、Causal3DIdent、SHIFT 和 T-LESS，原始数据由用户按各自条款获取。评估对象是场景参数空间中的数据覆盖情况。实验未测量识别模型准确率或系统安全性的变化。

项目原创代码采用 [GPL-3.0-only](../LICENSE) 许可。
