# 方格 Hubbard 模型的变分态与基准

所有结果采用周期边界、半填充、最近邻跃迁 $t=1$、两条对角线跃迁 $t'=1/\sqrt{2}$ 和 $U=24$。能量均为每格 $E/(L^2t)$。本目录保存此前实验的冻结态、测量和独立读取代码。仓库主程序的默认哈密顿量参数略有差别，对照时请显式指定参数。

## 动量配对态

给定一个动量占据构型 $C=(K_\uparrow,K_\downarrow)$，设 $N=L^2$，$X$ 为 $N/2$ 个上自旋格点，$\bar X$ 为补集。定义

$$
A(X)=\frac{1}{M}\sum_{a=1}^M w_a\det f_a[X,\bar X],\qquad
F_{kr}=N^{-1/2}e^{-ik\cdot r}.
$$

电子波函数的未归一化振幅为

$$
\Psi(C)=G(C)\sum_X A(X)\det F[K_\uparrow,X]\det F[K_\downarrow,\bar X].
$$

$A$ 由三组配对表产生，分别采用基础配对、调整跨小方块的最近邻配对、加入较长程配对尾项。平移和点群投影把每组展开成多张表。文件中的 96 张表已包含这一步，权重含配对混合系数和对称性符号。每个隐藏格点恰有一个电子。最后在物理动量基底乘上可调滤波因子

$$
G(C)=\sum_b c_b\exp[-\tau_{b1}T_1(C)-\tau_{b2}T_2(C)+r_b(n_\Gamma(C)-n_Q(C))].
$$

这里 $Q=(\pi,\pi)$，$n_k$ 对两种自旋求和。$T_1,T_2$ 是所有占据动量上的最近邻和次近邻色散之和，单粒子色散分别是 $-2(\cos k_x+\cos k_y)$ 和 $-2\sqrt{2}\cos k_x\cos k_y$。不同构型因而得到不同振幅。动能滤波在实空间可产生虚跃迁和双占据。这一构造的配对表与滤波权重可以直接做变分优化。

| 尺寸和分支 | 进入该次动量优化 | 优化后 | 冻结态文件（pairing/） |
|---|---:|---:|---|
| 6×6，直接系数优化 | −0.19856(17) | −0.20252(26) | L6_direct.npz |
| 8×8，直接初猜，20,000 步 | −0.19452(18) | −0.19607(24) | L8_direct.npz |
| 8×8，A₁ 分支，独立复测 | −0.19949(25) | −0.20079(35) | L8_A1.npz |
| 10×10，直接初猜 | −0.19779(46) | −0.2005(15) | L10_direct.npz |
| 10×10，继承配对表，A₁ | −0.19955(41) | −0.19931(77) | L10_A1.npz |
| 10×10，继承配对表，B₁ | −0.20170(45) | −0.20178(52) | L10_B1.npz |

括号是末位的一个采样标准误。同一行表示同一起点的前后对照。10×10 继承分支从实空间训练过的配对表出发。B₁ 行的配对能量差为 $-0.00008\pm0.00036$。各分支采用的检查点、样本和优化自由度有差别。6×6 的 L6_energy.json 另列固定滤波和小网络对照；直接优化系数及小网络给出的末态能量分别为 −0.20252(26) 和 −0.20250(26)。

在 pairing/ 下用 Python 和 NumPy 可直接查看任一 NPZ。table、chars 对应 $f_a,w_a$，filters、contrast、c 对应 $\tau_{bi},r_b,c_b$。格点和动量均以 $x+Ly$ 编号，每个自旋的指标按升序排列。以下例子计算一个构型的滤波因子及隐藏求和中的一项。完整的和有 $\binom{L^2}{L^2/2}$ 项，大尺寸的能量采用抽样收缩。

```python
import numpy as np
from state import PairState

state = PairState("L6_direct.npz")
up_k = np.arange(0, 36, 2)
down_k = np.arange(0, 36, 2)
up_sites = np.arange(18)
print(state.filter(up_k, down_k))
print(state.summand(up_k, down_k, up_sites))
```

投影配对波函数和动能滤波在 Hubbard 变分研究中都有先例。[量子数投影与配对态，Tahara 与 Imada](https://doi.org/10.1143/JPSJ.77.114701) · [非对角变分算符，Yanagisawa 等](https://doi.org/10.1143/JPSJ.67.3867) · [二维 Hubbard 变分态，Baeriswyl 等](https://doi.org/10.1088/1367-2630/11/7/075010)。

## 4×4 动量 NTB

ntb4/ 内含原生 PyTorch 权重、网络定义、投影与归一化读取器、逐轮记录和冻结后 ED 核验。网络用两层 Transformer 生成 256 个行列式。物理初态由自旋排布和虚跃迁构造，随后在 $K=(0,0)$ 块上以 Hubbard 能量和残差方向做 12 轮更新。ED 基态用于训练后的比较。

| 指标 | 投影初态 | 第 12 轮 | ED |
|---|---:|---:|---:|
| 每格能量 | −0.205388986 | −0.206631358 | −0.206655500 |
| 与 ED 的保真度 | 0.97342317 | 0.99988091 | 1 |
| 总能量残差范数，单位 $t$ | 0.4761521 | 0.0964946 | 0 |

全动量块含 10,353,252 个构型。以下命令在 ntb4/ 下运行，需要 NumPy 和支持 weights_only=True 的 PyTorch。输出为指定构型的归一化复振幅。

```bash
python -c "from load_state import Network4; print(Network4()(list(range(8)), list(range(8))))"
```

## 实空间 DMRG

dmrg/search.py 实现同一 Hubbard 模型的 SU(2) 单态 DMRG。默认按 2×2 小方块排列格点，先优化孤立小方块，再恢复全部周期跃迁并逐级提高 bond dimension。dmrg/audit.py 可重新载入保存的 MPS，复算能量、双占据、自旋结构因子和键调制。历史计算使用 Linux、NumPy、SciPy 和 block2 0.5.4（Python 导入名为 pyblock2）。以下在 dmrg/ 下运行。

```bash
python -m pip install numpy scipy block2==0.5.4
python search.py 2 /tmp/hubbard-check --dims 32 --threads 2
python search.py 6 run6 --dims 64 160 320 512 --sweeps 4 --threads 6
python audit.py 6 run6 512 --threads 6
```

2×2 检查按每对格点一条键的约定计数，并与该四格哈密顿量的 ED 核对。6×6、8×8、10×10 每格有四个最近邻和四个对角邻居。search.py 保存的 stages.json 包含每阶段的每格能量和磁关联；MPS 写入运行目录的 mps/。

## π-flux 初态对照

[π-flux 能量表](pi_flux/results/pi_flux.csv) 和 [尺寸对照图](pi_flux/results/pi_flux_sizes.png) 给出同一哈密顿量下的另一种构造。先对 π-flux Slater 态做单占据投影，再施加一次 $(1-\alpha T)$。6×6、8×8、10×10 的最低候选每格能量分别为 −0.16639(7)、−0.14793(9)、−0.13328(7)。8×8 两种零模填法的能量差与采样误差相当。pi_flux/results/states/ 保存这四个初态的动量轨道与 $\alpha$；其中动量编号为 $Lk_x+k_y$。可在 pi_flux/ 下运行 `python pi_flux/summarize.py`，从所附独立链记录重建能量表和初态文件。
