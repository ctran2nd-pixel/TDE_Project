Complete package: start with [QUICKSTART.md](QUICKSTART.md) for installation, simulation, and density-video commands.

# PerTDE binary stars with dynamical tides

这个版本把原 PerTDE 的恒星本征模、overlap integral 和位移重建用于两颗可变形恒星，并联立积分轨道与两颗星的振动。轨道上的潮汐反作用由同一个作用量导出。模型保留 Newtonian 单极–四极耦合和全部五个实 STF 分量。

已提供两个实际积分案例及关闭潮汐的对照。数值文件、静态图和动画位于 `results/`，交互播放页面为 `report.html`。完整推导见 `THEORY.md`，分项审查记录见 `audits/`。

## 运行

建议 Python 3.10 或更新版本。解压后进入本目录。

```bash
python -m pip install -r requirements.txt
python run_examples.py --case all
python make_figures.py --gif
python make_report.py
python -m unittest discover -s tests -v
```

打开 `report.html` 可以播放已存储的轨迹，不需要服务器或网络。运行脚本会更新同名结果。模拟本身只依赖 NumPy 与 SciPy，绘图使用 Matplotlib 与 Pillow。

## 两个主案例

两颗星均使用原始 `MAMS0p15Msun` 模型，质量 \(0.15M_\odot\)，半径 \(0.185126R_\odot\)。每颗星保留提供的全部 11 个径向阶数，包括一个 f mode 和十个 p modes。每个径向阶数包含五个角向分量，因此总状态维数为 226。

| 参数或结果 | 束缚双星 | 首次遭遇捕获 |
|---|---:|---:|
| 初始轨道 | \(a=6R_\star,\ e=0.4\) | \(r_{p,0}=3R_\star,\ v_\infty=7.86297\,\mathrm{km\,s^{-1}}\) |
| 初始位置 | 远心点 \(8.4R_\star\) | 入射段 \(60R_\star\) |
| 模态初值 | 瞬时静态潮汐及其时间导数 | 有限初始距离处 \(u=p=0\) |
| 积分范围 | 八个初始 Kepler 周期，47.535 小时 | 出射至 \(60R_\star\)，30.360 小时 |
| 实际首个近心点 | \(3.59526R_\star\) | \(2.99600R_\star\) |
| 主要结果 | 持续束缚，平均近心点进动约 \(0.720^\circ\)/周期 | 出射轨道能量为负 |

这里 \(R_\star\) 指第一颗星的半径。初始标记 \(r_{p,0}\) 来自点质量双曲线，潮汐反作用后实际最近距离由事件定位得到。

捕获案例以 \(E_\star=GM_\star^2/R_\star\) 为能量单位，有

\[
E_{\rm orb,in}/E_\star=+1.00000\times10^{-4},\qquad
E_{\rm orb,out}/E_\star=-5.32869\times10^{-4}.
\]

两颗星出射时的总振动能量约 \(2.91724\times10^{37}\,\mathrm J\)。关闭潮汐的同初始轨道仍然非束缚。总能量必须包括轨道、模态与相互作用三项，不能只把前两项相加来判断守恒。

**这里建立的是 first-pass tidal capture。** 模拟只到第一次遭遇后的出射测量面。根据该处轨道元推算的周期约 484 天，但没有积分到远心点或下一次遭遇。保守模态可以在下一次遭遇中向轨道返还能量，因此永久捕获、圆化和最终结局均未建立。

## 修改参数

```bash
python run_examples.py --case capture --vinf-kms 20 --rp-rstar 3.5 --output results_trial
python run_examples.py --case binary --star1 MAMS0p15Msun --star2 MAMS0p3Msun --a-rstar 12 --eccentricity 0.2 --periods 2 --output results_unequal
python run_examples.py --case binary --star1 MAMS1Msun --star2 MAMS1Msun --a-rstar 10 --eccentricity 0.2 --periods 1 --output results_solar
```

`--a-rstar`、`--rp-rstar`、`--start-rstar` 以第一颗星的半径为单位。`--modes` 支持 `all`、`f`、`g`、`p`、`none`。`all` 指输入文件提供的全部模态，不表示无限模态谱完备。大质量或低频 g modes 可能需要更长时间积分，不能由低质量星的 f-mode 主导性质推广到全部模型。

Python 接口也支持一般三维轨道与初始自由振动。

```python
from binary_tides import Star, BinaryTideCalculator
import numpy as np

s1 = Star.load("MAMS0p15Msun")
s2 = Star.load("MAMS0p3Msun")
system = BinaryTideCalculator(s1, s2)
a = 4 * (s1.radius + s2.radius)
y0 = system.eccentric_initial_state(a, eccentricity=0.2)
period = 2 * np.pi * np.sqrt(a**3 / system.total_mass)
result = system.run(y0, 2*period, max_step=0.02)
result.save("results_custom/binary.npz")
```

`circular_initial_state(separation)` 返回自洽的周期性驱动模态及潮汐修正后的轨道角速度。它选取与 Kepler 解相连、位于最低非零耦合模态共振以下的弱潮汐分支。零耦合模态不限制该分支，全部耦合为零时返回 Kepler 圆轨道。`eccentric_initial_state(..., eccentricity=0)` 的瞬时静态初始化不等同于这个精确周期解。

严格圆轨道没有唯一近心点。浮点误差可能使近心点事件记录出现径向速度的零点，不应据此计数轨道周期或测量近心点进动。

## 单位与输出

程序采用 \(G=M_\odot=R_\odot=1\)。时间单位为 \(1592.8584656\,\mathrm s\)，速度单位为 \(436.761969\,\mathrm{km\,s^{-1}}\)，能量单位为 \(3.793110905\times10^{41}\,\mathrm J\)。

每个 `.npz` 存储 `t`、`y` 和以 `diag_` 开头的诊断数组，同名 `.json` 存储模型、积分器、事件和测量结果。`y` 的布局为

\[
y=\left(\mathbf R,\mathbf V,\{u_{An,a}\},\{p_{An,a}\}\right),\qquad a=0,\ldots,4.
\]

模态按恒星 1、恒星 2 的顺序排列，每颗星内部遵循 `mode_orders`。五个正交归一 STF 基底见 `binary_tides.BASIS`。`p` 是模态正则动量，轨道状态存的是相对速度而不是轨道正则动量。

`Simulation.save` 保存轨迹和诊断，不会把完整恒星模型写入结果文件。若手工构造或修改 `Star`，应另外保存所用的质量、半径、径向背景、频率、本征函数以及 `N`、`D` 等模型数据。结果中的恒星名称和径向阶数不足以重建自定义模型。

| 字段 | 含义 |
|---|---|
| `E_orb`, `E_modes`, `E_interaction`, `E_total` | 轨道能、逐星模态能、耦合能及其总和 |
| `J_orb`, `J_modes`, `J_total` | 三维角动量矢量 |
| `eccentricity` | 由瞬时位置与速度定义的 Kepler osculating eccentricity |
| `quadrupoles` | 两颗星的物理 STF 质量四极矩，形状 `(time,2,3,3)` |
| `rms_displacement_fraction` | 模态正交假设下的质量加权 RMS 位移除以各星半径 |
| `surface_displacement_sampled` | 14 个表面方向的位移最大值，是采样估计 |
| `surface_displacement_upper_bound` | 对全部方向成立的谱范数上界，按保存时刻计算 |
| `surface_enclosure_gap` | 两颗变形星的保守包围球间隙，按保存时刻计算 |
| `pericenter_*` | 积分器根定位得到的近心点事件，JSON 字段 |

`energy_error_over_reference_scale` 的分母为初始轨道能量绝对值与峰值模态能的较大者。`energy_error_over_exchange_scale` 的分母为本次轨道能或总模态能相对初值的最大变化。两者均设 \(10^{-30}\) 的分母下限。无潮汐对照中真实能量交换为零，应使用绝对误差或前者评价守恒，不应解读后者。

## 物理范围

恒星背景球对称且不自转，演化的是线性、无阻尼、\(\ell=2\) 的动力学潮汐。两颗星均有反作用，模态携带角动量。模型不包含背景自旋演化、黏滞耗散、辐射阻尼、GR/GW、四极–四极相互作用、\(\ell>2\)、质量转移、破坏或非线性流体动力学。

触碰停止事件使用未变形的半径之和。保存的表面包围球诊断对两个主案例均给出正间隙，但不是任意参数下的连续变形表面碰撞检测。小振动能、较小位移和数值守恒不能单独证明非线性效应或高阶多极矩可忽略。捕获案例的谱上界约为 \(0.092R_\star\)，因此应把它作为本截断模型中的演示，并用更完整的流体模型检验物理精度。

原 PerTDE 的黑洞破坏阈值 `gamma` 仅保留在数据中，没有用于判定双星破坏或捕获。

离散本征函数在原始径向网格上并非严格正交。直接对重建位移进行密度加权积分，与主案例保存的模态范数 RMS 相差约 \(7\times10^{-5}\) 或更小。这里的正交模态作用量是模型假设，有限网格的重叠残差另见审查记录。

对已保存状态重建内部位移梯度后，捕获案例的最大采样主应变约为 \(0.19\)，集中在外层。这个数值进一步要求保留线性模型的适用范围限定。它不能用很小的积分误差为非线性流体行为提供保证。

## 数据与原代码

输入是用户提供的 `PerTDE-main.zip`。`legacy/TDECalculator.py` 和 `legacy/README.md` 保留原文件作对照，旧笔记本与完整原始 HDF5 数据没有重复打包。原代码、恒星模型和论文归属保持不变。本包新增双星联立积分器，没有将原来的预设黑洞轨道响应直接作为有反作用的双星解。

`data/` 包含由输入转换得到的全部 25 个恒星模型，共 794 个径向模态。`data/manifest.json` 记录单位、源文件 SHA-256、模型清单与特殊数据处理。原始 HDF5 中的真实径向阶数、密度界面重复坐标和 overlap 符号均保留。零点四太阳质量模型的缺失元数据由其 MESA 文件恢复。

如需从原始解压目录重新生成数据：

```bash
python -m pip install -r requirements-build.txt
python build_stellar_models.py --source /path/to/PerTDE-main --output data_rebuilt
```

转换器针对当前输入的绝热实本征函数和归一化执行校验，其他来源的数据可能需要单独的转换适配。已经提供的 `.npz` 可直接运行，无需安装 pygyre、astropy 或 h5py。

原始论文与引用见 `legacy/README.md`。此扩展是当前任务中的数值原型，不代表上游官方发布。
