# 从 GKP 制备到多轮纠错和逻辑读出

下列示例按顺序运行。
前两个示例使用指定的零差原始读数，直接检查条件态和恢复动作。
后续示例展示随机采样、噪声、多轮接续、预示信息和离线回放。
所有物理操作均使用制备时的光路单位。
运行期间保持 `hbar`、`kappa` 不变，建议在独立 Python 进程中执行全文。

## 制备数据态与 Bell 对

以逻辑加 i 态和两份 qunaught 为例。双路原始读数经过平衡光路标定后用于格点判决。这里选择软件帧，返回的量子态保留待处理的 Pauli 位。演示所用的阻尼、读数和噪声宽度只用于核对接口。

```python
import math

import deepquantum as dq
import deepquantum.photonic as dqp
from deepquantum.photonic.qec.simulator import EventRule, Herald, condition_gkp

# 采用真空方差 1/2。库不会主动修改调用方的单位。
dqp.set_hbar(1.0)
dqp.set_kappa(2**-0.5)
a = math.sqrt(math.pi * dqp.hbar / 2) / dqp.kappa
cir = dq.QumodeCircuit(3, 'vac', backend='bargmann')
cir.gkp(0, label='+i', epsilon=0.45)
cir.gkp_bell([1, 2], epsilon=0.45)
joint = cir()
out, record = condition_gkp(
    joint, (a / math.sqrt(2), 0.0), protocol='knill',
    recovery='frame', strategy='fukui', sigma_eff=0.35, max_terms=1_000_000,
)
assert out.nmode == 1 and record.output_wire == 0
assert record.frame_delta.tolist() == [1, 0]
assert abs(out.norm().item() - 1) < 1e-8
print(record.raw_samples, record.scaled_samples, record.p_error)
```

原来的第二条 Bell 臂现在是输出模 0。继续演化时使用 `out`，并在后续运算和末端读出中传播 `frame_delta`。再次执行原制备线路会重新生成输入。当前固定读数入口不会自动接管前一轮的软件帧。

## 从预示态进入 Steane 纠错

下例用分束器从一个网格态分出少量光子。通过 `post_select` 取得指定光子数事件的归一化条件态，再添加逻辑加态、逻辑零态作为 q、p 辅助模。这个光路用于验证预示输入接续，实际设备的标定参数应由独立批次获得。

```python
source = dq.QumodeCircuit(2, 'vac', backend='bargmann')
source.gkp(0, label='+', epsilon=0.4, env_cutoff=0.01)
source.bs([0, 1], inputs=[0.31, 0.0])
source()
data, probability = source.post_select([1], [2], detector='pnrd')
event = Herald(source='tap-pnrd', wire=0, pattern=(2,), probability=probability.item())

anc = dq.QumodeCircuit(2, 'vac', backend='bargmann')
anc.gkp(0, label='+', epsilon=0.54, env_cutoff=0.06)
anc.gkp(1, label='0', epsilon=0.54, env_cutoff=0.06)
prepared = data.tensor_product(anc())
rules = {('steane', 'tap-pnrd', 0, (2,)): EventRule('demo', (0.26, 0.48), (0.65, 0.9))}
args = dict(protocol='steane', strategy='fukui', sigma_eff=0.35, herald=event, event_rules=rules)
standard, score = condition_gkp(prepared, (0.27, -0.2), **args)
changed, action = condition_gkp(prepared, (0.27, -0.2), apply_gain=True, **args)
assert score.model_id == 'demo' and not score.gain_applied
assert action.gain_applied and not action.fallback
assert abs(changed.norm().item() - 1) < 1e-8
print(probability.item(), score.densities, score.displacement, action.displacement)
```

- `probability` 是制备事件概率。已归一化的条件态无需再除以该概率。
- `densities` 依次给出第一路读数的密度和给定第一路后的第二路条件密度。两者之积是联合密度。
- `hard` 使用固定噪声标定计算静态风险。`fukui` 使用本次残差，并允许按协议、光源、输入模及图样查表。未匹配时使用 `sigma_eff`，通过 `fallback` 标明。
- `p_error` 和 `llr` 只描述高斯位移模型下标准判决的风险。对非高斯预示资源需要单独验证近似精度。使用 `apply_gain=True` 后，不能将该评分当作已执行动作的实测错误率。
- 指定读数下的变化只验证控制逻辑。评估多轮收益时，动作不同的分支必须从各自余态重新采样。

单轮入口可接收一个归一化 Bargmann 或 Bosonic 联合态，或一条制备该联合态的光路。传入光路会重新运行制备。每轮接受一份可见的预示标定。两种协议都支持主动位移、软件帧和仅输出。`max_terms` 限制迹计算中的高斯分量数，无法替代对辅助求导轴和峰值内存的完整预算。示例使用小规模截断，正式实验需要独立的收敛检查。



## 随机双轮、固定前缀和逻辑读出

`GKPQECSimulator` 每轮将上一轮的数据模与新辅助资源组合。
用 `protocol='memory'` 在相同时间内只执行数据信道，可作为没有中间纠错的对照。
`feedback_mode='output_only'` 依然测量和换模。
它给出建议但禁止新恢复，不能代替存储对照。

```python
import torch
from deepquantum.photonic.qec.simulator import DeviceNoise, HomodyneDetector
from deepquantum.photonic.qec.trajectory import GKPQECSimulator

settings = dict(
    initial_logical='+', num_rounds=2, shots=2, seed=401,
    epsilon=0.54, env_cutoff=0.06, sigma_eff=(0.33, 0.36),
    displacement=(0.16, -0.09), data_eta=0.99, period_s=0.5,
    strategy='fukui', feedback_mode='frame',
)
device = DeviceNoise(
    gate_variance=(0.0004, 0.0004),
    detector=HomodyneDetector(efficiency=0.98, noise_var=0.001),
)
test = GKPQECSimulator(protocol='knill', noise=device, **settings)
result = test.run()
assert result.summary['completed'] == 2
trajectory = result.trajectories[0]
assert trajectory.state.nmode == 1 and len(trajectory.rounds) == 2
print(result.summary['logical_error'].full, result.summary['retention'])
print(trajectory.readout['measurement'].x, trajectory.readout['leakage'])

# 只固定第一轮的 q。其余读数均按各自的物理条件态抽取。
partial = test.run(outcomes=[(0.16, None), (None, None)])
memory = GKPQECSimulator(protocol='memory', **settings).run()
assert partial.summary['failed'] == 0 and not memory.trajectories[0].rounds
```

- `data_eta` 每个时间段施加一次。两段累计透射率为 `data_eta**2`。
- `resource_eta` 对应制备后的两臂。在线门透射率、分布式 OPA 透射率、探测效率和主动位移耦合分别配置。电子噪声方差在增益前定义。
- Knill 记录中的 `raw_samples` 是探测器原始值，`advice[i].calibrated` 已扣除偏置、增益和探测效率的影响。`scaled_samples` 再按分束器的数据臂投影换算到格点尺度，`advice[i].y` 还包含待处理帧。平衡时两轴均乘 √2，非平衡时 q、p 分别除以 cos θ、sin θ，再乘各轴 `calibration`。这一步没有消除辅助臂失配。
- `condition_gkp(..., axes='p', wires=(0, 1))` 可只用数据和零态辅助执行 Steane 的 p 步。仅测一个轴时没有四维联合概率。
- `diagnostics` 保存每轮的模式编号、物理矩和分量数，`resources` 保存制备尝试、等待及能量。使用 `Arrival` 指定每轮每份辅助的相对到达时间。超时和制备失败的轨迹保留已发生的成本。
- `summary['logical_error'].full` 用所有完成轨迹估计末端逻辑读出错误，另列失败数。`selected` 只统计可靠窗口内的轨迹。硬判决不开启可靠窗口。X、Z 本征态分别使用 p、q 格点积分，其他探针另查看投影和重叠。
- 用 `isometric=True` 固定同一个 Gram 正交化编码，比较六个逻辑探针。输出 `rho` 的迹为码空间保留率，`fidelity` 是投影成功后的条件保真度。`missing` 为有限积分窗口未覆盖的概率质量。多轨迹的 `summary['fidelity']` 用总重叠除以总码空间保留量。`code_retention` 是投影保留率，`retention` 是可靠窗口保留率。
- 测量或评分中止时检查 `failure`、`partial_samples` 和 `partial_receipts`。此时没有完整输出态，`state` 为 `None`。超时则停在已经经历等待损耗的数据态。

## 用制备事件决定是否改变下一步反馈

下面将第一段 Steane 预示光路的光子数事件接到多轮入口。
`ResourceSpec` 说明目标、批次和端口角色。
`postselect_resource` 使用已有的光路输出，保存成功概率和保留模。
示例沿用人为设置的增益，只检验控制逻辑。

```python
from deepquantum.photonic.qec.resources import ResourceSpec, postselect_resource

spec = ResourceSpec('data-1', 'tap-pnrd', 'evaluation', 'data', '+')
resource = postselect_resource(source, spec, (1,), (2,))
runner = GKPQECSimulator(
    protocol='steane', strategy='fukui', initial_logical='+', feedback_mode='active',
    decoder_mode='apply', sigma_eff=0.35, seed=42,
)
trial = runner.run(resource, event_rules=rules, outcomes=[(0.27, -0.2)])
first = trial.trajectories[0].rounds[0]
assert first.gain_applied and len(first.receipts) == 2
torch.testing.assert_close(first.displacement, action.displacement)
print(first.records[0].event, first.advice[0].candidate_displacement, first.receipts[0])
```

实际使用时可以用 `qec.heralding.EventCalibration.fit` 在独立批次冻结条件宽度和增益，传入 `event_rules`。
有质量标定但图样缺失、未见或晚到时回退到质量与等待时间分组。
该分组也不可用时回退到协议基准。
在 `trajectory.diagnostics` 中检查实际使用的分组和原因。
`compare_only` 保持标准动作。
只有明确选择 `apply` 才用匹配的 Steane 增益替换标准动作。
切换策略后不能复用另一条分支的后续读数来估计物理收益。

## 制备图样能否改善 Steane 反馈

给定相同的 q 综合征，知道辅助态制备时探测到的光子数，能否降低末端 Z 误判率？
可以在仓库根目录用当前分支的源码运行 `python examples/benchmarks/gkp_heralded_feedback.py` 复现实验。

辅助模自身的波动也会进入零差读数。对同一个残差 $r$，若某类辅助态给出的读数更值得信任，就可以施加更大的位移。
高斯位移模型下的增益推导见 [Zhang 等的 ME-Steane 分析](https://arxiv.org/pdf/2112.14447#page=4)。
这里直接从有限能量条件态采样，用独立标定集选择使末端误判率最低的增益，将其写入 `EventRule.gain`。
这与 `EventCalibration.fit` 的位移均方误差目标不同。仅调整 `sigma_eff` 会改变风险评分，标准位移仍相同。

### 固定制备和测量，只改变反馈

数据态等概率取逻辑零、逻辑一。对逻辑加态分光，在抽头端位移后做光子数分辨探测。
仅接受 $n=0,1$，对应概率约为 0.3600 和 0.2856。下文按两者的实际概率混合，结果以制备被接受为条件。
固定光源、等待时间和理想 SUM 门。所有策略共享相同的输入和噪声，打乱组只在每个测试批次内置换提供给控制器的光子数。

先对数据模施加标准差为 0.32 的高斯随机位移。记位移后的数据模位置为 $x$，给定 $n$ 的辅助模位置为 $z$。
取格距 $a=\sqrt{\pi}$，零差读数为 $y=x+z$，用 `gkp_decode` 得到中心残差 $r\in[-a/2,a/2)$。
控制器只使用 $r$ 和允许看到的图样，施加 $-g r$。末端位置为 $x-g r+w$，其中 $w$ 为独立的反馈后位移。
若最近格点的奇偶与输入比特不同，记一次 Z 读出错误。控制器看不到输入比特。

这里测量的辅助模 q 与末端数据模 q 对易，因此可以直接采样两个输入态的 q 边缘分布。
脚本用 `condition_gkp(..., axes='q', apply_gain=True)` 核对实际位移，并检查零差密度与输出条件密度的乘积是否等于直接采样所用的联合密度。
该简化只适用于这里的单轴读出，不能直接用于后续 p 测量或多轮轨迹。

### 如何识别图样本身的贡献

每种噪声条件分别用 262,144 个标定样本，在 0 到 1 之间按 0.05 的步长选择增益，然后冻结参数。
下表是 32 个独立模拟测试批次、每批 32,768 次的示例。所有数字均为末端 Z 误判率，越低越好。

| 反馈策略 | 立即读出 | 反馈后再加标准差 0.32 的高斯位移 |
| --- | ---: | ---: |
| 无位移，$g=0$ | 2.791% | 8.519% |
| 标准位移，$g=1$ | 8.400% | 11.218% |
| 统一标定，不看图样 | 2.791% | 7.608% |
| 按真实图样标定 | 2.791% | 7.527% |
| 使用同一张表，打乱图样 | 2.791% | 7.718% |

立即读出时，统一标定和按图样标定都选了零增益。
加入后续噪声时，统一增益为 0.30，零光子和一光子分别为 0.20 和 0.40。
例如同样测得 $r=0.43$，两种图样对应的位移分别为 $-0.086$ 和 $-0.172$。
与统一标定相比，真实图样使误判率降低了约 0.081 个百分点，按批次配对的 95% 置信区间为 [0.058, 0.103] 个百分点。
打乱后约 49.3% 的报告发生变化，真实图样相对打乱组降低了约 0.190 个百分点。
区间只反映本次标定冻结后的测试抽样波动。该结果不涵盖重新标定、其他光源、双轴或多轮逻辑错误率。

## 只读回放和理想格点

```python
from deepquantum.photonic.qec.records import VisibleRecord, pauli_probs, replay_records

saved = trajectory.rounds[0].records
again = replay_records(saved, strategy='fukui')
torch.testing.assert_close(pauli_probs(again), trajectory.rounds[0].pauli_probs)
item = VisibleRecord('steane', 'q', 1.25 * a, spacing=a, sigma=0.35)
single, = replay_records([item], strategy='fukui')
assert math.isclose(single.suggested_displacement.item(), -0.25 * a)
assert pauli_probs([single]) is None

ideal = GKPQECSimulator(
    protocol='steane', state='ideal', displacement=(0.1, 0.0),
    num_rounds=2, strategy='hard', sigma_eff=0.35,
).run()
assert ideal.trajectories[0].rounds[0].raw_samples is None
assert ideal.trajectories[0].state.photon_number_mean_var() == (None, None)
cases = GKPQECSimulator.matrix(num_rounds=2, seed=401)
assert len(cases) == 16
```

独立回放不生成物理态，也不提交新动作。用 `reference` 指定原始读数、探测端校准值、格点值、已补偿值或残差。仅有残差时不推断绝对峰号。
严格理想态使用格距 √π 的解析模型，只定义模格读数和奇偶。
需要真实衰减时显式给出 `epsilon_reg`，再用更小阻尼比较结果。
有限能量光源的压缩度与阻尼可按 `epsilon = math.atanh(10**(-db / 10))` 换算。

## 数值范围

本页选用较小的梳齿展开以缩短运行时间。
正式仿真需要独立收紧制备截断，增加样本数，并检查逻辑读出的积分范围和阶数。
`sigma_eff` 使用格点读数的单位，需要从独立数据或可验证的噪声模型获得。
`max_bytes` 是单次核展开预算，不包含全部工作区和梯度存储。
默认保持无剪枝参考。可选 `prune_threshold` 或 `max_components` 仅对纯态作近似截断，密度矩阵仅精确合并。
随机读数本身不沿逆 CDF 求导。随机期望梯度需计入读数对数密度的得分项。
不要跨越半格判决、筛选和剪枝边界做连续梯度检查。
