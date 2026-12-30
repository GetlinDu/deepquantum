# 将 GKP 内码接入外码译码器

[多轮 GKP 纠错](gkp_bargmann_cn.md)完成后，可以把每轮的连续观测交给外码，也可以从六组独立制备的探针实验得到逻辑通道。两条路径回答不同的问题。

| 外码需要什么 | 入口 | 使用方式 |
|---|---|---|
| 本次测量的置信度 | `run.analog_information()` | 用残差和对数似然比（LLR）为本次译码加权 |
| 不同比特和轮次的对应关系 | `OuterBatch.from_runs` | 按逻辑编号对齐，保留换模、缺测和失败 |
| 每轮的实时修正 | `run_concatenated` | 在内码恢复后读取外码校验位，返回增量 Pauli 帧 |
| 完整单比特逻辑映射 | `LogicalChannel.from_runs` | 用 PTM、Choi、Kraus 和保留率检查噪声与泄漏 |
| 每个逻辑块的无条件随机错误 | `PauliNoiseModel` | 独立采样或在 Stim 指定位置插入噪声 |

下列代码按顺序运行。前四段只依赖 DeepQuantum 及其运行依赖。最后一段需要另行安装 `stim` 和 `pymatching`。

## 导出单个 GKP 比特的观测

```python
import json
import math

import torch

from deepquantum.photonic.qec.channels import LogicalChannel, PauliNoiseModel
from deepquantum.photonic.qec.feedback import run_concatenated
from deepquantum.photonic.qec.outer import OuterBatch
from deepquantum.photonic.qec.trajectory import GKPQECSimulator

options = dict(state='ideal', strategy='fukui', shots=2, num_rounds=3, data_sigma=0.12, sigma_eff=0.35)
left = GKPQECSimulator(protocol='knill', seed=11, **options).run(logical_id='left')
single = left.analog_information()
row = single.observations[0][0][0]
print(row.logical_id, row.input_mode, row.output_mode, row.residual, row.llr)
assert row.output_mode == 2
```

轴序为 q、p。残差已经补偿输入帧。`llr` 为 log(P(正确)/P(错误))，值越小表示标准判决的风险越高。
Hard 使用给定噪声宽度的平均风险，Fukui 还利用本次残差。示例中的宽度只为演示，实际使用前需要标定。
若有可见的制备计数图样，可从 `row.event` 读取，并用 `model_id`、`sigma_eff` 检查使用的标定。
`risk_basis='hypothetical_standard'` 表示实际动作与标准判决有别，此时不能把风险解释为实际动作的错误率。

## 对齐多个逻辑比特和内外轮次

```python
right = GKPQECSimulator(protocol='steane', seed=31, **options).run(logical_id='right')
batch = OuterBatch.from_runs({'left': left, 'right': right}, outer_rounds=(1, 1, 2))
assert batch.llr.shape == (2, 3, 2, 2)  # 轨迹、内轮、逻辑比特、轴
assert batch.logical_ids == ('left', 'right')
assert batch.valid_mask.all()
payload = json.dumps(batch.to_dict(), allow_nan=False)
assert OuterBatch.from_dict(json.loads(payload)) == batch
```

离线示例把前两轮归到同一外轮。请按实验调度配对轨迹。模式号局限于各自的内码，Knill 换模后逻辑编号保持不变。
`correlation_groups` 可标记可能相关的来源。独立调用 `run` 时，请像上例一样分配互不重叠的种子区间。
在线调用 `run_concatenated` 时，未指定种子的块按传入顺序自动分配互不重叠的区间，同时避开已指定的区间。
显式种子始终保留，相同种子可能产生相同的噪声。每条轨迹使用块的起始种子加从零开始的轨迹下标，可从 `result.manifest['seed']` 复核起始值。
使用 `valid_mask` 排除缺失轴和未完成轮次，零残差仍是有效观测。序列化后缺失项为 null，正无穷 LLR 为字符串 `+inf`。

## 逐轮回传三比特重复码的修正

以逻辑零态为例。中间一块的 q 位移为一个格距，对应单个 X 错误。外部提供 Z₀Z₁ 和 Z₁Z₂ 的校验位，1 表示校验失败。
这里只模拟各块独立的 GKP 演化和经典反馈，联合稳定子测量由外部完成。

```python
blocks = {
    f'q{i}': GKPQECSimulator(
        protocol='steane', state='ideal', strategy='fukui', seed=50 + i,
        displacement=(math.sqrt(math.pi) if i == 1 else 0.0, 0.0),
    )
    for i in range(3)
}

def repetition(rows, checks):
    site = {(1, 0): 0, (1, 1): 1, (0, 1): 2, (0, 0): None}[checks]
    return {row.logical_id: (int(i == site), 0) for i, row in enumerate(rows)}

runs = run_concatenated(blocks, repetition, syndromes=[[[1, 1]]])
shot = runs['q1'].trajectories[0]
assert shot.outer_receipts[0].correction == (1, 0)
assert shot.readout['logical_error'].item() < 1e-10
```

每个完成的内轮调用一次译码器。校验位按 [轨迹、轮次、校验] 排列，也可传入接收本轮观测、返回校验位的函数。
校验位必须对应内码恢复后的参考帧。`row.pauli_frame` 已包含内码更新，回调只返回需要额外异或的 (X, Z)，保持时返回 (0, 0)。
所有比特的答复验证通过后，更新软件帧供下一轮和末端读出使用。回调拿不到量子态、隐藏错误和未来记录。
请勿在回调中重新启动参与本轮的模拟器、嵌套联合译码或修改光路单位。输入校验失败时，本轮不会提交外码帧。
若某一块超时或失败，本条轨迹停止联合译码，已提交的回执保留。被中止的同伴块可通过 `result.summary['outer_incomplete']` 统计。
单块也可直接调用 `sim.run(outer_decoder=..., outer_syndromes=...)`。

## 从六个探针得到逻辑通道

```python
probes = {
    label: GKPQECSimulator(protocol='knill', state='ideal', initial_logical=label, num_rounds=2, seed=71).run()
    for label in ('0', '1', '+', '-', '+i', '-i')
}
channel = LogicalChannel.from_runs(probes)
torch.testing.assert_close(channel.ptm, torch.eye(4, dtype=torch.double))
model = channel.effective_pauli_channel()
print(channel.retention, channel.leakage, model.probabilities, model.rounds)
restored = LogicalChannel.from_dict(json.loads(json.dumps(channel.to_dict(), allow_nan=False)))
torch.testing.assert_close(restored.choi, channel.choi)
```

本例的理想双轮过程给出单位通道。PTM 和概率按 I、X、Y、Z 排列。Choi 采用输入在前、输出在后的约定，保迹时迹为 2。
`from_runs` 要求六组相同条件下的完整随机采样。有限能量输入须使用共同的等距编码（`isometric=True`）。
固定读数、后选择或外部控制的实验需要独立核对权重，再把保留投影损失的 2 × 2 输出矩阵传给 `from_probes`。
重构会校验线性一致性、完全正性和迹不增。绝对容差上限为 1e-7，低保留率分支的一致性、厄米性和完全正性检查会按平均保留率收紧。有限样本误差超出容差时会报错，接口不会自动拟合物理通道。

非保迹映射不能直接用作无条件 Pauli 噪声。保迹的非 Pauli 映射只有在明确指定 `twirl=True` 后才做近似，`twirl_error` 记录舍弃的 PTM 非对角部分的范数。
`model` 描述整个双轮块。不要把它重复注入每一轮，也不要把 `row.pauli_probs` 当作新噪声。后者是独立轴假设下的判决风险。

## 在其他程序中读取交换文件

将 `to_dict()` 的结果用 `json.dump(..., allow_nan=False)` 写入 UTF-8 文件。接收方先检查 `schema`，再调用对应的 `from_dict`。

| schema | 约定与关键字段 |
|---|---|
| `deepquantum.qec.observations/1` | `logical_ids` 给出列序，`outer_rounds` 标记外轮。`observations` 保留逐轴时间（秒）、内码恢复后的帧及可选的 `outer_correction` 增量。按 `units`、`hbar` 和 `kappa` 解释读数 |
| `deepquantum.qec.logical/1` | `choi` 的形状为 4 × 4 × 2，最后一维依次为实部和虚部。`ptm` 以输出为行、输入为列。`encoding` 指定编码，`shots` 为每个探针的样本量。可从读回的对象取得 Kraus 算符和泄漏率 |
| `deepquantum.qec.pauli/1` | `probabilities` 给出整块无条件概率。`scope` 标识作用位置，`rounds` 和 `duration_s` 分别为轮数和总时长（秒），未知时长为 null |

例如，以下 `noise.json` 给出某一块的 1% X 噪声，接收端可以直接使用 `PauliNoiseModel.from_dict(json.loads(path.read_text(encoding='utf-8')))`，其中 `path` 为指向该文件的 `pathlib.Path` 对象。

```json
{
  "schema": "deepquantum.qec.pauli/1",
  "order": "IXYZ",
  "probabilities": [0.99, 0.01, 0, 0],
  "scope": "q1",
  "rounds": 1,
  "duration_s": null,
  "twirl_error": null
}
```

## 可选联验 · Stim 校验位与 PyMatching 权重

用 Stim 独立复现上面的确定性 X 故障并产生校验位。PyMatching 使用三个 q 轴 LLR 作为本轮匹配权重。两侧模拟同一次故障，GKP 轨迹中只施加一次位移。

```python
import numpy as np
import pymatching
import stim

circuit = stim.Circuit()
PauliNoiseModel((0, 1, 0, 0), scope='q1').append_to_stim(circuit, 1)
circuit += stim.Circuit('MPP Z0*Z1 Z1*Z2')
bits = circuit.compile_sampler().sample(1).reshape(1, 1, 2)
matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)

def match(rows, checks):
    matcher = pymatching.Matching(matrix, weights=[row.llr[0] for row in rows])
    flips = matcher.decode(np.asarray(checks, dtype=np.uint8))
    return {row.logical_id: (x, 0) for row, x in zip(rows, flips, strict=True)}

matched = run_concatenated(blocks, match, syndromes=bits)
assert matched['q1'].trajectories[0].outer_receipts[0].correction == (1, 0)
```

此例只覆盖单轮、理想校验和有限权重。实际外码需要单独处理缺测、零噪声导致的无限权重、相关错误及测量错误。
若模拟随机故障，校验位与内码观测必须来自同一次试验，不能用两次独立采样拼接。
