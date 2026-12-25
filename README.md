# kspace_NQS

用 JAX 在动量 Fock 空间中求解二维正方晶格 Hubbard 模型。仓库包含神经网络波函数、守恒采样、完整局部能量、MARCH 训练、断点续训和冻结测量。所有示例都可从随机初始化开始，无需下载预训练权重。

## 选择模型

| 目标 | 命令选项 | 实现 |
|---|---|---|
| 最初的动量空间 NTB | `original` | 正弦位置编码、全局 Transformer、复行列式求和，默认 64 个行列式 |
| 不做自旋投影的改进版 | `c2` | C4v 等变主干、B₁ 表示、源动量分辨单对转移，6×6 有 57 个转移参数 |
| 总自旋单重态 | `c1 --singlet` | 38 个转移参数的 C1 源态加完整 $P_0$ 投影，支持冻结测量和投影 MARCH |

`global` 可单独训练 C1 和 C2 共用的 C4v 全局主干，也可用作对照。`c1` 不带 `--singlet` 时用于预训练源态。投影算子也适用于 `c2 --singlet`。所有模型都以自旋分辨的二值占据为输入，先排全部上自旋动量，再排全部下自旋动量。空轨道也参与注意力计算。

## 安装与快速检查

建议使用 Python 3.11 或 3.12 和独立虚拟环境。在仓库根目录执行以下命令。

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m kspace_nqs.run --help
```

历史 GPU 实验使用 JAX 和 jaxlib 0.5.0。使用 GPU 时先安装与本机 CUDA 兼容的 JAX，再安装本包。可用 `python -c "import jax; print(jax.devices())"` 确认设备。命令行使用 float32 和 complex64，关闭 x64，并将矩阵乘法精度设为 `highest`。

下面的 2×2 示例用于检查数据流。`--small` 会缩小网络，极短的采样没有物理精度保证。每个 `--out` 目录须为新路径。

```bash
python -m kspace_nqs.run original --size 2 --small --chains 4 --mh 2 --burn 1 --batch 8 --steps 1 --blocks 2 --out runs/smoke
```

## 6×6 工作流

默认采用半填充、18↑ 和 18↓、总动量 $K=(0,0)$，$t=1$、$t'/t=0.7069182207891135$、$U/t=23.99363030955439$。可用 `--size`、`--tp`、`--u` 修改。C4v 主干有 2 层全局注意力、16 个头、64 维隐藏层、256 维前馈层。6×6 的主干有 453872 个实参数。示例步数仅用于说明如何衔接各阶段。

### 1. 训练共享主干和 C2

```bash
python -m kspace_nqs.run global --chains 256 --steps 500 --out runs/base
python -m kspace_nqs.run c2 --init runs/base/latest.npz --chains 256 --steps 500 --out runs/c2
python -m kspace_nqs.run c2 --resume runs/c2/latest.npz --chains 256 --steps 200 --out runs/c2-more
python -m kspace_nqs.run c2 --init runs/c2-more/latest.npz --chains 256 --burn 256 --blocks 64 --seed 781
```

`--init` 只载入权重，重新初始化链和优化器。从 `global` 载入时，新增转移参数为零。`--resume` 同时恢复链、随机数、更新计数、动量和二阶统计量，需沿用相同的模型、链数、MH 和投影设置。`--steps` 总是表示本次新增的更新次数。`--save-every` 默认为 10，每次原子替换 `latest.npz`，末步也会保存。目录内还有 `config.json` 和 `metrics.jsonl`。

### 2. 训练 C1 源态并冻结测量单重态能量

```bash
python -m kspace_nqs.run c1 --init runs/base/latest.npz --chains 256 --steps 500 --out runs/c1
python -m kspace_nqs.run c1 --init runs/c1/latest.npz --singlet --chains 256 --burn 256 --blocks 64 --draws 768 --replicas 4 --seed 940 --out runs/c1-ref
```

`--mh` 默认为每块 32 次提议，`--burn 256` 相当于每条链热化 8192 次提议。`--blocks 64` 在冻结参数下再记录 64 块。单独测量时不传 `--steps`。若训练后在同一命令中测量，可用 `--freeze-burn` 指定额外热化块数。

### 3. 用起点的投影能量做短程 MARCH 训练

下面的 Python 代码读取上一步冻结结果中的 `t_site`。参考能量要与源态、模型参数和格点数对应。

```python
import json
from pathlib import Path
from kspace_nqs.run import main

last = Path('runs/c1-ref/metrics.jsonl').read_text(encoding='utf8').splitlines()[-1]
ref = json.loads(last)['frozen']['t_site']
main(['c1', '--init', 'runs/c1/latest.npz', '--singlet', '--reference', str(ref),
      '--chains', '128', '--budget', '192', '--steps', '200', '--out', 'runs/c1-s0'])
```

训练结束后换种子，独立热化新链并测量。

```bash
python -m kspace_nqs.run c1 --init runs/c1-s0/latest.npz --singlet --chains 256 --burn 256 --blocks 64 --draws 768 --replicas 4 --seed 941
```

## 数值方法与注意事项

- **波函数**　`original.py` 实现正弦位置编码版本。`trunk.py` 和 `global_ntb.py` 用动量点群轨道编码位置与相对注意力偏置。各群像共享同一次主干计算，按 B₁ 特征标加权 8 个复行列式。采样和局部能量复用第一层二值注意力缓存，求导时使用稠密前向。
- **单对转移**　`transfer.py` 在每个群像构造完整的复轨道表 $T$。设 $M$ 为已占据行组成的矩阵，使用 $TM^{-1}$ 的二阶子式计算双行替换比。令 $A_r=w_r(q)+v_r(p)$，其中 $p=k_\downarrow+q-k_\uparrow$。$s_1,s_2$ 是两个源动量上 $\cos k_x+\cos k_y$ 和 $2\cos k_x\cos k_y$ 的均值。C1 权重为 $A_0+[s_1+(t'/t)s_2]A_1$，C2 为 $A_0+s_1 A_1+s_2 A_2$。每组傅里叶基保留一个共享常数，阶数为 $\min(3,L/2)$。接近奇异的占据矩阵会影响子式稳定性。
- **采样**　`sampling.py` 从固定粒子数和总动量的合法双粒子移动中均匀选择，允许同自旋和异自旋。每次提议执行一次 Metropolis–Hastings 检验，含合法邻居数比 $d(x)/d(y)$。`hubbard.py` 和 `global_ntb.py` 计算动能及所有合法异自旋 Hubbard 散射，并处理费米符号。`--batch` 控制显存分块，不截断散射。
- **优化**　`optimizer.py` 实现 MinSR 和 MARCH。命令行训练使用 MARCH，动量 0.95、二阶衰减 0.995、阻尼 0.045、20 步预热。未投影与投影步长的度量上限分别为 0.015 和 0.001。
- **单重态**　`singlet.py` 对 $2m$ 个单占据动量保持电荷分布不变。$m\le4$ 时枚举所有平衡自旋配置，其他扇区精确计入原构型和全翻转项，再随机估计内部交换。每个目标都重新计算完整网络。物理态是 $P_0\Psi$，从 $|\Psi|^2$ 采样，令 $r=(P_0\Psi)/\Psi$。由投影幂等性及 $[H,P_0]=0$，冻结能量用 $\operatorname{Re}\langle r^* E_{\rm loc}\rangle/\operatorname{Re}\langle r\rangle$ 估计。训练从 $P_0\partial_\theta\Psi$ 构造投影切向量。内层随机估计会给度量带来噪声，固定参考能量在波函数离开起点后也会引入近似。投影训练属于实验功能，需实测是否降能。
- **统计口径**　训练日志 `source_t_site` 记录更新前的未投影源态批均值。比较投影能量请使用 `frozen` 字段。`mev_site` 和 `t_site` 均按每格点报告，不含固定 $t_0$ 偏移，换算用 $1t=2.642184$ meV。标准误按独立链的时间均值和比值线性化估计。应检查不同种子和热化长度，单次标准误无法排除未混合造成的偏差。

命令行目前面向单设备，支持偶数边长的半填充方格。8×8、10×10 的收敛性和多卡耗时需另行验证。仓库不包含训练数据、历史检查点或集群配置。

`linear.py` 中的两个线性层函数源自 LaQX。相应版权和 MIT 许可见 [LICENSE-LaQX.txt](LICENSE-LaQX.txt)。

## 方格 Hubbard 冻结态与 DMRG

1. [动量配对初态可作为能量基线。](benchmarks/square_hubbard/README.md#动量配对态) 相比手工构造并做一步跃迁修正的 [π-flux 初态](benchmarks/square_hubbard/pi_flux/results/pi_flux.csv)，6×6、8×8、10×10 的每格能量分别低 0.0322t、0.0466t、0.0645t。
2. [4×4 NTB 经对称性投影和续训，可以得到高保真度的基态近似。](benchmarks/square_hubbard/README.md#随机初始化与投影续训) 随机初态训练 20,000 步后，ED 基态保真度为 1.85%；同一末态投影到 A₁、S=0 后升至 25.04%，再训练 385 步达到 97.99%。
3. [6×6 的 NTB 训练效果有限，低能动量配对态可作为续训起点。](benchmarks/square_hubbard/pairing/L6_energy.json) 独立样本测得每格能量为 (−0.20252 ± 0.00026)t。[下载 6×6 配对态检查点](benchmarks/square_hubbard/pairing/L6_direct.npz)

下载 6×6、8×8、10×10 的动量配对态，以及经过 ED 核验的 4×4 NTB 权重。目录内还提供 SU(2) DMRG 代码、能量对照与波函数读取示例。[实验结果与使用说明](benchmarks/square_hubbard/README.md)
