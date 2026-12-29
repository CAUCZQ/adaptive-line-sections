# 自适应截线法

ALS 在连续多维空间中识别样本支持不足的区域。查询点半径 `rho` 内的观测不足 `k` 条时，该点属于缺口。当前实现支持论文采用的二维和四维归一化坐标，可处理周期轴和由多个长方体构成的区域。

## 快速运行

在 Linux 或 WSL2 上使用 Python 3.12 和支持 C++17 的 g++。进入仓库根目录，在可写环境中执行下列命令。首次运行会自动编译本机动态库。

```bash
python -m pip install -r requirements.txt
python example.py
python run_case.py tless_15_00_natural
python run_case.py causal_0_00_axis_5_replace --revision
python check_data.py
python -m unittest discover -s tests -v
```

单份数据输出未覆盖体积占比估计值、上下界、空间误差上界和两处已确认的缺口示例。返回的各个区域可能属于同一个连通缺口。对比两个版本时，保留、删除、新增记录分别编码为 0、1、2。输出是修订后新出现的缺口所占体积的上下界。

`data/tasks.json` 给出 64 组主实验输入，`data/revisions.json` 给出 384 次修订的行号。公开包带有三个基准的归一化坐标。SHIFT 需要使用本地有权访问的标注运行转换程序。数据来源、授权和转换步骤见[数据说明](../data/README.md)。

`model.spatial_error()` 使用论文的解析计算，`model.audit()` 对编码后的表示独立复核。两者分别输出，适用条件见[方法说明](method.md)。所有体积指标以 0 到 1 的比例表示。该方法评估数据覆盖情况，不直接评价识别模型的性能。
