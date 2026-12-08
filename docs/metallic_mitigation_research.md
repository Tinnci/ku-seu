# 歌声合成（SVS）引擎与神经声码器“金属感/电音感/词边界粘连”抑制技术调研报告

> **目标系统**：`ku-seu`（Apple M6 ANE 加速的 C++20/Metal VST3 DiffSinger 歌声合成引擎；Chiaki v1.7 声库、6L LynxNet2 声学流匹配/扩散模型、vDSP NSF 谐波激励源、ANE MIL FP16 NSF-HiFiGAN 声码器）  
> **文档范围**：主流商业与开源 SVS 引擎抗失真机制调研、神经声码器与声学模型架构级抑制方案对比、`ku-seu` 源码级根因映射与分级改造路线图。

---

## 目录

1. [执行摘要与失真机理总览](#1-执行摘要与失真机理总览)
2. [主流商业与开源 SVS/SVC 引擎防失真机制调研](#2-主流商业与开源-svssvc-引擎防失真机制调研)
3. [神经声码器与声学模型架构级抑制技术深析](#3-神经声码器与声学模型架构级抑制技术深析)
4. [`ku-seu` 代码级根因诊断与行业技术映射](#4-ku-seu-代码级根因诊断与行业技术映射)
5. [`ku-seu` 优先级改造路线图（P0–P3）](#5-ku-seu-优先级改造路线图p0p3)
6. [参考文献与来源索引](#6-参考文献与来源索引)

---

## 1. 执行摘要与失真机理总览

在现代神经歌声合成（Singing Voice Synthesis, SVS）中，听感上的**“金属感（Metallic）”、“蜂鸣/电音感（Buzzy）”、“相位感/梳状滤波（Phasey）”、“机械感（Robotic）”以及“词边界粘连（Word-boundary Smearing）”**并非单一模块缺陷，而是**前端韵律预测 → 声学 Mel 生成 → 激励源构建 → 神经声码器重建 → 硬件量化与分块拼接**全链路误差级联放大的结果：

| 听感症状 | 主要声学物理表现 | 核心工程根因 |
| :--- | :--- | :--- |
| **金属感 / 罐头味 (Metallic)** | 高频谐波相位过度相干或相位色散、高频共振峰尖锐振铃、周期/非周期能量失衡 | 谐波激励相位缺乏自然微抖动；HiFi-GAN 转置卷积棋盘伪影/混叠；声学 Mel 高频过平滑迫使声码器“幻觉”高频谐波；FP16 量化底噪叠加 |
| **电音/蜂鸣感 (Buzzy)** | 基频谐波列过度规整（类锯齿波/脉冲串）、清浊音交界处谐波泄露 | 静态或过平滑 F0 曲线；清音辅音/停顿未彻底切断谐波激励；V/UV 边界线性插值产生 $0 \to F_0$ 扫频啁啾（Chirp）或硬阶跃 |
| **相位感 / 周期性咔嗒 (Phasey / Clicking)** | 长音中出现类 Chorus/Flanger 的梳状滤波或按分块周期出现的微弱滴答声 | 非因果声码器分块 OLA 时，重叠区裁剪宽度小于模型感受野，导致边界零填充失真渗入交叉淡化区；ISTFT 声码器相位预测不一致 |
| **机械感 / 僵硬 (Robotic)** | 音高锁死 MIDI 网格、气声/张力全音符恒定、颤音机械对称 | 缺少神经时长/音高/表现力（`dsdur`/`dspitch`/`dsvariance`）上下文预测，仅靠固定公式驱动 |
| **词边界粘连 / 咬字模糊 (Smearing)** | 辅音爆发力不足、相邻词尾元音与次词首辅音糊成一团 | 启发式音素时长分配压缩辅音或生硬切分 `SP`；未模拟真实协同发音（Co-articulation）与声门停顿/换气微动态 |

通过对 `ku-seu` 核心源码（`full_engine.cpp`、`nsf_source.hpp`、`ane_vocoder.cpp`、`ane_acoustic.cpp`）的逐行审计，我们定位了 **6 项高置信度根因缺口**，其中最关键的 P0/P1 问题包括：
1. **已加载但完全未调用的 `dsdur`/`dspitch`/`dsvariance` 神经预测器**（`full_engine.cpp:103-112`）；
2. **`nsf_source.hpp` 中注释声称存在“24 采样点 V/UV 平滑淡入淡出”，但实际实现为硬阶跃开关**（`nsf_source.hpp:84-88`），且 Nyquist 截断与 V/UV 边界 F0 阶跃均无渐变保护；
3. **`ane_vocoder.cpp` 默认 `chunk_frames_=32`、`overlap_frames_=8` 时，边缘裁剪仅丢弃 2 帧（23.2 ms）**，远小于 NSF-HiFiGAN 约 10–15 帧的非因果感受野（`ane_vocoder.cpp:74, 131-142`），且末块存在 Mel 边缘重复填充与 Har 零填充失配；
4. **ANE MIL FP16 推理对 HiFi-GAN `ConvTranspose1d`/MRF 残差高精度敏感度**以及**声学模型 256 帧 Mel 域线性 OLA 造成的局部方差衰减（过平滑）**。

---

## 2. 主流商业与开源 SVS/SVC 引擎防失真机制调研

### 2.1 Synthesizer V Studio 2（Dreamtonics）
Synthesizer V Studio 2 在商业 SVS 中以极低的金属感与高自然度著称 [1][2]：
- **解耦式音色与声道控制**：通过 *Tone Shift*（模拟胸声/头声换声区切换而不改变真实基频）与 *Gender*（声道长度共振峰缩放）解耦基频与共振峰包络，避免传统变调算法在高音区引发的金属共振与“花栗鼠”效应 [3]。
- **扩散/深度生成式句尾衰减与微动态**：针对早期拼接或回归模型句尾生硬截断的问题，Studio 2 利用深度生成架构自动建模句尾衰减、自然气口与微动态，配合 *Vocal Modes*（Breathy/Belt/Gentle/Airy 等）与 *Expression Pad* 实现跨音符连续音色插值 [2][4]。
- **上下文感知 AI 音高与气声分离**：内置 *Smart Pitch Controls* 结合语境、音素与唱法自动生成含肌肉微抖动与自然滑音的连续 F0 曲线；独立管理周期成分（发声）与非周期气声成分（*Aspiration / Breathiness*），防止气声与谐波在高频互相调制产生粗糙“毛刺感” [5][6]。

### 2.2 ACE Studio（Verse / Solo 模型）与 Vocaloid 6（VOCALOID:AI）
- **ACE Studio**：采用多语言 Transformer/Diffusion 混合声学架构（Verse/Solo 迭代），将音色、情感张力与气声作为显式连续条件注入，并配合高保真神经声码器（针对歌唱高动态范围优化）抑制高频相位涂抹；在极端音高/参数拉伸时通过正则化边界约束减少声道共振峰崩坏 [7]。
- **Vocaloid 6（VOCALOID:AI）**：彻底告别传统拼接与 HMM，转向端到端深度神经网络架构，重点解决跨语种（日/英/中）音素衔接与协同发音问题 [8]。其工程经验表明，当声库训练语料覆盖不足或音高外推超出训练分布时，端到端模型同样会出现相位涂抹与机械感，因此依赖高质量多风格数据增强与表达参数（Expression/Pitch）显式约束。

### 2.3 OpenUtau DiffSinger（OpenVPI 生态）
OpenVPI 对原版 24 kHz DiffSinger [9] 进行了面向生产的全面重构，是 `ku-seu` 的直接上游架构基线 [10]：
- **四阶段模块化神经流水线**：将歌声生成彻底解耦为：
  1. **`dsdur`（时长模型）**：依据乐谱与上下文音素预测精确音素边界与辅音/元音弹性伸缩，消除机械切分与词边界粘连；
  2. **`dspitch`（音高模型）**：预测含真实滑音、起音过冲（Overshoot）、颤音与微抖动的 F0 曲线；
  3. **`dsvariance`（表现力方差模型）**：逐帧预测 Energy、Breathiness、Voicing、Tension 等动态曲线，替代静态常量；
  4. **声学模型（`LynxNet` / `LynxNet2` + 浅层扩散 / Rectified Flow）**：利用条件缓存（Conditioner Caching）与缩放机制，在 44.1 kHz / 128-bin Mel 空间生成富含高频纹理的频谱 [10]。
- **PC-NSF-HiFiGAN 与 MiniNSF**：OpenVPI 推出的 Pitch-Controllable NSF-HiFiGAN 通过通用音高数据增强将稳定音域扩展至 **D#7（~2489 Hz）**，并支持保留共振峰的 $\pm 12$ 半音移调；其 **MiniNSF** 模块精简了重型 HN-NSF 结构，降低计算量同时保持谐波-噪声源的相位连续性与 GPU/加速器友好度 [11]。

### 2.4 Sinsy / NNSVS（名古屋工业大学体系）
Sinsy 与 NNSVS 作为学术界标杆开源工具链，系统性探索了**源-滤波神经声码器**对抗金属感的演进路径 [12]：
- **PeriodNet（Hono et al., ICASSP 2021）**：非自回归波形生成器，显式分离周期（Periodic）与非周期（Aperiodic）子网络，无需外部算法分解即可在宽音域歌唱中保持清浊音纯净度 [13]。
- **uSFGAN / hn-uSFGAN（Yoneyama et al., Interspeech 2021/2022, TASLP 2023）**：将经典声门源-声道滤波理论统一进并行 GAN，显式输入基于 F0 的正弦激励源，大幅提升基频外推稳定性，但在早期版本中仍因固定正弦源过刚性及转置卷积上采样产生轻微高频金属振铃 [14]。
- **SiFi-GAN（Yoneyama et al., ICASSP 2023）**：在 uSFGAN 基础上融合 HiFi-GAN 高效上采样块与**伪级联分层源-滤波网络（Hierarchical Source-Filter）**，显著抑制了金属共振与棋盘伪影，并优化了多轨合唱叠加时的相位纯净度 [15]。

### 2.5 Seed-VC 与 YingMusic-SVC（现代零样本 SVC 体系）
- **Seed-VC**：采用 Whisper/ASTRAL 内容提取 + CAMPPlus 音色编码 + RMVPE 基频提取 + DiT/CFM（条件流匹配）生成 Mel + **BigVGAN** 声码器 [16]。
- **YingMusic-SVC**：针对歌唱转换中高频能量失衡导致的金属刺耳感，提出**能量平衡矫正流（Energy-Balanced Rectified Flow）**与歌唱归纳偏置，并强调**使用歌唱数据集对 BigVGAN 进行微调（Singing-Data Adaptation）**——实验表明，仅在语音（如 LibriTTS）上预训练的 BigVGAN 在高音/强混声段易产生金属感，而经歌唱数据微调并结合预测 Mel 适配后，MCD 与 F0-RMSE 显著下降 [17][18]。

---

## 3. 神经声码器与声学模型架构级抑制技术深析

### 3.1 神经声码器架构横向对比

| 架构 | 核心抗金属/抗相位失真机制 | 优势 | 局限性与 ANE 适配性 |
| :--- | :--- | :--- | :--- |
| **PC-NSF-HiFiGAN / MiniNSF** [11] | F0 驱动谐波+高斯噪声激励；随机初始谐波相位打破脉冲串相干；MiniNSF 抗混叠截断；共振峰保持变调 | 44.1kHz 歌唱音高极稳（至 D#7）；推理极快；与 DiffSinger 原生兼容 | 仍含 `ConvTranspose1d` 上采样，存在边界非因果感受野效应与 FP16 量化敏感区 |
| **BigVGAN v2** (Lee et al., ICLR 2023 / NVIDIA 2024) [18][19] | **Snake 周期激活** $f(x)=x+\frac{1}{\alpha}\sin^2(\alpha x)$ + **抗混叠多周期模块（AMP，内置低通滤波）** + **MS-SB-CQT 多尺度子带 CQT 判别器** | 极强谐波还原与抗混叠能力；MS-SB-CQT 专门惩罚高频金属噪声与子带相位失配 | 参数量大、AMP 上采样低通滤波在 ANE 上算子融合开销高；无显式 F0 源时高音偶发周期过锁死 |
| **Vocos** (Siuzdak, ICLR 2024) [20] | 弃用重型转置卷积，ConvNeXt 1D 骨干直接预测复数 STFT 系数 + 单步 **ISTFT** | 彻底消除转置卷积棋盘伪影；速度极快；对 ANE 友好（纯 1D Conv + CPU/vDSP ISTFT） | 原版隐式复数预测在持续高音歌唱上偶发相位弥散（Phasiness） |
| **APNet2 / FreeV** (Du et al., 2023; Lv et al., Interspeech 2024) [21][22] | **并行幅值/相位双分支** + ConvNeXt v2 骨干 + 显式相位/相位差损失 + ISTFT；FreeV 引入 **Mel 滤波器伪逆初始化** | 显式监督相位大幅缓解 Vocos 类的空洞金属感；FreeV 削减幅值分支参数量提升推理效率 | 需针对歌唱长音与高采样率（44.1kHz）专项训练以防高次谐波相位抖动 |
| **SiFi-GAN** (Yoneyama et al., ICASSP 2023) [15] | 分层源网络 + 伪级联滤波网络，将 F0 激励注入多尺度特征 | 极大降低源-滤波模型的金属共振；极佳的基频外推性与低算力 | 社区 44.1kHz 通用预训练歌唱权重不如 PC-NSF-HiFiGAN 丰富 |
| **RFWave** (Liu et al., ICLR 2025) [23] | **多子带 Rectified Flow** 在帧级并行生成复数 STFT（~10 步） | 避免 GAN 判别器盲区与模式崩溃；在 Opencpop 歌唱集表现优异 | 子带硬切分易在边界产生频带接缝感（需重叠子带 + 复数多分辨率 STFT 损失缓解） |
| **可微源-滤波 / 声门流 (GOLF / DDSP)** (Yu & Fazekas, ISMIR 2023) [24] | 物理可解释**声门流（Glottal Flow）**激励 + 可微 LPC IIR 声道滤波 + 随机噪声支路 | 极轻量、物理相位自然、几乎无黑盒转置卷积伪影 | IIR 极点靠近单位圆时在快速花腔/颤音处易触发共振啸叫（需极点稳定约束） |

### 3.2 扩散与流匹配声学模型的 Mel 过平滑（Over-smoothing）问题
- **根因**：传统 L1/L2 声学解码器对多模态声学分布取均值，产生模糊 Mel [9]。虽然 DiffSinger（浅层扩散）与 Rectified Flow（矫正流）旨在恢复高频细节，但以下三种情况仍会导致 **Mel 过平滑 → 声码器高频金属幻觉**：
  1. **浅层扩散深度（`depth`）过小**：起点过于贴近 L1 辅助解码器的模糊先验，扩散/流匹配步数不足以重建高频谐波谷值与气声纹理；
  2. **低阶/少步 ODE 离散化误差**：一阶 Euler 采样在低步数（如 < 12 步）或 1–2 步 Consistency 近似下会引入轨迹截断误差，抹平共振峰锐度；
  3. **训练-推理域失配（Train-Inference Mismatch）**：声码器仅用真实（Ground-Truth）Mel 训练，推理时接收声学模型预测的轻微平滑 Mel，导致高频能量分布偏移。**行业标准解法**是在声学模型冻结后，使用**预测 Mel（Predicted Mel）对声码器进行微调（Vocoder Fine-tuning）**，或采用高阶 ODE 求解器（Midpoint RK2 / DPM-Solver++ / Heun）并保持充足采样步数。

### 3.3 NPU / Apple Neural Engine（ANE）FP16 量化底噪机理与缓解
Apple Neural Engine 原生以 **FP16**（1 位符号、5 位指数、10 位尾数，最小正规数 $6.1\times 10^{-5}$，有效精度约 -60 dB）执行矩阵与卷积运算。神经网络声码器属于**高敏波形生成任务**：
- **误差放大链路**：HiFi-GAN 中连续 4 级 `ConvTranspose1d` 上采样（总倍率 512x）与多感受野融合块（MRF，多分支残差累加）会将微小的 FP16 舍入误差逐级放大；在静音、气声过渡与长元音低能量高频区，10-bit 尾数量化噪声表现为**高频颗粒感/金属嘶嘶声（Quantization Hiss）**；若某层激活出现局部离群值（Outlier），甚至可能触发 FP16 饱和截断 [25]。
- **工程缓解策略**：
  1. **混合精度分层隔离（Mixed-Precision Isolation）**：将误差最敏感的 `conv_pre`、末级上采样与 `conv_post`（或输出缩放前的残差汇聚点）保留在 FP32（CPU/Metal），中间重算力卷积留在 ANE FP16；
  2. **激活缩放（Activation Scaling）与量化感知微调（QAT）**：在导出 MIL 前对通道权重做静态范围校准（Channel-wise Balancing），防止残差相加时小信号被大信号“吞噬”（FP16 对阶丢失尾数）；
  3. **向 ISTFT 类声码器（Vocos/APNet2/FreeV）演进**：ISTFT 在 CPU/vDSP 上以 FP32 精确执行，彻底规避了深度转置卷积链路在 ANE FP16 下的逐级量化累积。

### 3.4 分块推理与 OLA（Overlap-Add）边界相位漂移
非因果卷积声码器（HiFi-GAN / NSF-HiFiGAN）在受限于 NPU 静态张量形状（Fixed Shape）而必须分块推理时，边界存在两类典型伪影：
1. **感受野截断失真**：非因果 `Conv1d` 在块首尾采用零填充或边缘填充，导致边界若干帧的输出相位与幅值严重偏离真实上下文。**标准工程解法为 Look-Ahead Context Padding（上下文裁剪）**：每块左右各保留 $\ge R_{\text{half}}$（至少覆盖半感受野，HiFi-GAN 典型为 8–16 Mel 帧）的上下文，推理后**完全丢弃污染边缘**，仅在双方均处于“纯净内部区域”的重叠段执行 Hann/Raised-Cosine 交叉淡化 [25]。
2. **跨块相位连续性**：若谐波激励源按块独立生成，块间初始相位跳变会在交叉淡化区引起严重相位抵消（梳状滤波/金属凹陷）。必须在整句级别一次性生成相位连续的激励源再切片输入声码器。

---

## 4. `ku-seu` 代码级根因诊断与行业技术映射

基于对 `src/diffsinger/src/full_engine.cpp`、`src/dsp/include/kuseu/dsp/nsf_source.hpp`、`src/diffsinger/src/ane_vocoder.cpp` 与 `src/diffsinger/src/ane_acoustic.cpp` 的代码审计，逐项定位 `ku-seu` 当前残留的金属感、机械感与词边界问题：

### 缺口 1：OpenUtau 三大神经预测器已加载但完全未启用（高优先级：机械感 + 词边界粘连）
- **代码证据**：
  - `full_engine.cpp:103-112` 与 `537-539`：引擎已加载 `dur_sess`（`dsdur`）、`pitch_sess`（`dspitch`）、`variance_sess`（`dsvariance`），并在统计结构中上报 `has_*_predictor`，但 **`synthesize_notes()` 全程从未调用这三个 Session**。
  - `full_engine.cpp:245-258`：词边界分离仅通过硬编码规则“当前音符与上一音符紧邻且上一音素 $\ge 7$ 帧时，强行借用 2 帧（23.2 ms）插入 `SP`”。这会生硬切断元音尾韵，且无法处理连读、弱读与真实辅音预备时长。
  - `full_engine.cpp:265-298`：音素时长仅靠固定比例与 `cons_floor`（2–4 帧）启发式分配。
  - `full_engine.cpp:322-359`：`tension`、`breathiness`、`gender`、`velocity` 在单音符内为**完全恒定的阶跃常数**；F0 仅用 2 帧线性滑音 + 固定频率（1.7 Hz 与 11.3 Hz）的正弦微抖动 + 规则颤音合成。
- **声学后果**：平直的 F0 与静态的 `breathiness`/`tension` 使声学模型生成过度规整、缺乏人类微动态的周期频谱，在听感上直接放大“机械电音感”；硬插 2 帧 `SP` 与规则辅音时长则造成词边界要么粘连、要么生硬顿挫。

### 缺口 2：NSF 激励源 V/UV 边界与 Nyquist 截断存在硬阶跃（高优先级：金属咔嗒 + 高音振铃）
- **代码证据**：
  - `nsf_source.hpp:84-88`：第 84 行注释明确写着 `// Smooth 24-sample UV fade-in/out guard prevents harsh step clicks while keeping UV clean`，**但代码实际并未实现 24 采样点平滑窗！**第 87 行是纯粹的硬开关：
    `((voiced && below_nyquist) ? (sin_buf[i] * cfg.sine_amp) : 0.0f) + norm(rng) * n_amp;`
  - `nsf_source.hpp:40-52`：`f0_up` 在相邻帧一浊一清时保持常数 `f_cur`，在帧边界（第 512 采样点）直接从 `f_cur` 阶跃至 `0`（或反之）；同时第 71–77 行的相位累加器 `acc` 在清音段冻结，恢复浊音时 `sin(2π·acc)` 从任意非零幅值瞬间起跳，形成宽带冲击脉冲（Impulse Click）。
  - `nsf_source.hpp:85`：`below_nyquist = (!cfg.mini_nsf) || (f0_i * mult < cfg.sample_rate * 0.48f)`。当高音颤音或滑音导致某次谐波反复跨越 `0.48 * sr`（21.17 kHz）阈值时，该谐波会反复硬通断，产生高频金属调制咔嗒声。
- **行业映射**：OpenVPI/SiFi-GAN 及经典源-滤波系统均要求对 V/UV 权重（$u[n] \in [0, 1]$）施加 16–32 采样点（~0.5 ms）的余弦/线性平滑包络，并在谐波接近 Nyquist（如 `0.45 * sr` 至 `0.48 * sr`）时采用**软滚降（Soft Taper）**而非硬截断。

### 缺口 3：ANE 声码器 OLA 边缘裁剪宽度不足 + 末块 Mel/Har 填充失配（高优先级：周期性相位/金属感）
- **代码证据**：
  - `ane_vocoder.cpp:71-74`：`chunk_frames_` 默认 32，`overlap_frames_ = std::min(8, chunk_frames_ / 4)`（即 8 帧 = 92.9 ms）。
  - `ane_vocoder.cpp:127-142`：采用两侧各裁 25% 的升余弦交叉淡化（`trim = overlap_samples / 4`）。当 `overlap_frames_ = 8` 时，**每侧仅裁剪 2 帧（23.2 ms）**，中间交叉淡化区为 4 帧（46.4 ms）。
  - **感受野失配分析**：NSF-HiFiGAN 的 `conv_pre`（kernel=7）即占用 $\pm 3$ 帧感受野，叠加 4 级转置卷积上采样与 MRF（kernel=3/7/11, dilation=1/3/5）后，单侧有效感受野可达 **8–15 Mel 帧**。仅裁剪 2 帧意味着交叉淡化区完全暴露在非因果零填充引起的边界相位畸变区内，每 ~24 帧（~0.28 s）就会叠加一次相位失配，听感表现为规律的**金属/空洞相位感**。
  - `ane_vocoder.cpp:150-163`：末块（`valid_f < chunk_frames_`）中，`mel_chunk` 使用**边缘重复填充**（`std::min(f, valid_f - 1)`），而 `har_chunk` 使用**全零填充**（`std::fill(..., 0.0f)`）。这种“有声 Mel 配静音 Har”的填充矛盾会通过 HiFi-GAN 非因果感受野向前回传至有效尾音帧，污染句尾音色。
  - **肯定亮点**：`ane_vocoder.cpp:118` 已做到整句一次性生成相位连续的 `full_har` 再切片，这是非常正确的工程设计，避免了跨块激励源相位断层。

### 缺口 4：声学模型 Mel 域 OLA 方差衰减 + 浅层扩散/低步数过平滑（中优先级：高频失真与金属幻觉）
- **代码证据**：
  - `ane_acoustic.cpp:54-55, 218-222, 291-301`：声学引擎以 `frames_ = 256`、`overlap_frames_ = 32` 分块运行 6L LynxNet2 Rectified Flow，并在 Mel 域直接线性加权融合重叠区：`dst_frame[c] * (1 - w) + m_val * w`。
  - **统计学缺陷**：两个独立分块受边界上下文影响存在微小随机差异，线性混合使重叠区中点（$w=0.5$）的谱方差衰减至原方差的 $0.5\times$（$(1-w)^2+w^2=0.5$），每 224 帧（~2.6 s）就会形成一道局部 **Mel 过平滑带**，导致高频细节变糊并诱发声码器金属伪影。
  - `ane_acoustic.cpp:181-186, 267-289`：当采用低步数 Euler 或 1–2 步 Consistency 模式、或浅层扩散 `depth` 偏小时，ODE 轨迹截断误差与辅助解码器 L1 模糊残留叠加，进一步加重 Mel 过平滑。

### 缺口 5：ANE MIL FP16 声码器精度底噪风险（中优先级：轻声/气声高频金属颗粒感）
- **代码证据**：
  - `ane_vocoder.cpp:96-101, 165-173`：整个 NSF-HiFiGAN 生成器编译为单一 ANE MIL 内核执行（ANE 内部核心计算为 FP16），未对 `conv_pre` / 末级上采样 / `conv_post` 做混合精度隔离或残差动态范围监控。
- **声学后果**：在低电平气声、长元音衰减尾音与高频擦音处，FP16 10-bit 尾数截断底噪叠加在周期谐波上，极易被耳朵捕捉为“细碎的金属砂砾感”。

### 缺口 6：共振峰缩放未闭环与清音列表覆盖局限（中低优先级：音域外推自然度）
- **代码证据**：
  - `nsf_source.hpp:101-116` 已实现 `warp_mel_formants()`，但 `full_engine.cpp` 并未在声学 Mel 输出后调用它（仅将 `formant_shift` 折算进 `gender` 条件向量 `full_engine.cpp:324`），在大跨度变调时缺少显式 Mel 共振峰保护。
  - `full_engine.cpp:211-222` 的 `is_unvoiced_consonant` 硬编码列表仅靠静态音素名判断清浊音；接入 `dsvariance`（含连续 voicing 曲线）后可由模型原生驱动真实清浊过渡与气声比例。

---

## 5. `ku-seu` 优先级改造路线图（P0–P3）

以下路线图结合 **听感收益、Apple M6 ANE 延迟/RTF 影响、工程改动成本与可验证指标** 分级排序：

| 优先级 | 改造项 | 目标文件 / 模块 | 具体工程方案 | 预期听感收益 | M6 延迟/算力影响 | 客观验证门控（对接评测） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **补齐 NSF V/UV 平滑包络与 Nyquist 软滚降** | `nsf_source.hpp` | 1) 实现注释中已规划的 24–32 sample 升余弦 V/UV 淡入淡出权重 $u[n] \in [0,1]$，同时平滑 `sine_amp` 与 `noise_std` 过渡；2) V/UV 边界恢复浊音时避免相位突跳或通过 $u[n]$ 从 0 起振；3) MiniNSF 谐波在 `0.44*sr ~ 0.48*sr` 区间施加线性/余弦软滚降替代硬截断 | **极高**：立竿见影消除清浊边界咔嗒声、高音颤音金属调制与生硬断层 | **可忽略**（< 0.05 ms，vDSP 向量化） | V/UV 边界瞬态突变（Click/Flux 峰值）降为 0；高音扫频无高频突变杂散 |
| **P0-2** | **扩大 ANE 声码器 Chunk 感受野裁剪窗 + 修复末块填充一致** | `ane_vocoder.cpp` & MIL 导出脚本 | 1) 将声码器编译为更大静态块（如 `chunk_frames_=64` 或 `128`，`overlap_frames_=16~24`），两侧各丢弃 $\ge 8$ 帧（~93 ms）完整覆盖 HiFi-GAN 半感受野，在纯净内部做 8 帧升余弦交叉淡化；2) 末块 `har_chunk` 同步用边缘静音或与 `mel_chunk` 一致的静音 Mel（如 `-11.5`）填充，消除尾块失配 | **极高**：彻底消除每 ~0.28s 周期性相位感/空洞金属感与句尾杂音 | **极低/甚至更快**（块更大减少 ANE dispatch 次数，重叠率 ~25% 保持 >80x RT） | 跨块边界处相位一致性误差（Phase Diff）与频谱通量突变降至与块内同水平 |
| **P1-1** | **接入已加载的 `dsdur` / `dspitch` / `dsvariance` ONNX 预测器** | `full_engine.cpp` | 启用已加载的 `dur_sess`/`pitch_sess`/`variance_sess`：1) `dsdur` 替代启发式时长与硬借 2 帧 `SP`；2) `dspitch` 生成上下文 F0 曲线（叠加用户手绘/微调偏移）；3) `dsvariance` 生成逐帧 `breathiness`/`tension`/`voicing`/`energy` 曲线，并用连续 `voicing` 辅助控制 NSF 激励 | **极高**：根本解决机械感、扁平电音感与词边界粘连，逼近 OpenUtau / SynthV 自然度 | **低**（三预测器 ONNX CPU 合计约 10–25 ms/句，远小于离线/预渲染预算） | F0 轨迹与人工演唱相关性提升；词边界辅音清晰度 & 主观 MOS 大幅提升 |
| **P1-2** | **声学模型 OLA 边缘裁剪 + 推荐 Midpoint RK2 求解器** | `ane_acoustic.cpp` | 1) 256 帧声学块同样采用“丢弃边缘污染帧（如两侧各 8–12 帧）+ 较短核心区平滑（8 帧）”或改用噪声种子对齐（Shared Noise Grid across full phrase），消除每 2.6s 的 Mel 方差衰减带；2) 质量档默认采用 **Midpoint RK2（16–20 步）** 与合理浅层扩散 `depth`（$\ge 0.7$） | **中高**：消除长句周期性发闷与高频细节丢失，减少声码器高频金属幻觉 | **低**（M6 ANE 6L LynxNet2 单步极快，20 步约 50 ms） | 高频 Mel 调制谱方差（Modulation Spectrum）在块边界无凹陷；MCD 降低 |
| **P2-1** | **ANE 声码器 FP16 精度审计与混合精度隔离** | MIL 导出工具 & `ane_vocoder.cpp` | 对比同一 Mel+Har 下 **ORT FP32 vs ANE FP16** 输出的逐频带 SNR 与高频底噪差（尤其 6–20 kHz 及静音/气声段）；若 FP16 底噪差 > -55 dB，将 `conv_post` 及末级上采样拆出至 Metal/CPU FP32，或对权重做通道级缩放校准 | **中**（取决于实测 FP16 误差幅度）：显著净化气声与长音尾韵的金属颗粒感 | **低**（仅最后 1–2 层回落 Metal/CPU FP32，增耗 < 2 ms） | ANE FP16 vs ORT FP32 波形 SI-SDR > 35–40 dB，高频 8–20 kHz 底噪差 < 1 dB |
| **P2-2** | **PC-NSF-HiFiGAN 预测 Mel 微调 / 声码器升级预研** | 离线训练 / 导出管线 | 1) 使用 Chiaki 声学模型生成的 Predicted Mel 微调当前 NSF-HiFiGAN（引入 MS-SB-CQT 判别器抑制高频金属噪声）；2) 评估 **APNet2 / FreeV（ConvNeXt v2 + CPU vDSP FP32 ISTFT）** 或 **歌唱微调版 BigVGAN v2** 作为下一代 ANE 声码器，从根源消除转置卷积 FP16 量化与感受野分块痛点 | **高（中长期架构跃迁）**：天花板级纯净度与自然空气感 | **低/极优**（FreeV/APNet2 在 ANE+vDSP 上有望突破 200x RT 且无 FP16 上采样累积误差） | UTMOS / SingMOS、PESQ/MCD、高频谐噪比（HNR）及盲听 ABX 全面领先 |
| **P3** | **闭环 `warp_mel_formants` 与可微声门/气声分离探索** | `full_engine.cpp` & 未来研究 | 大跨度移调时闭环启用 `warp_mel_formants` 与 PC-NSF-HiFiGAN 协同；中长期探索独立气声支路（参考 SynthV 2 Aspiration / PeriodNet） | **中**：提升极端高音/变调与气声唱法的稳定性 | **极低**（vDSP < 0.1 ms） | $\pm 6$ 半音移调下共振峰偏移误差与主观音色保真度提升 |

---

## 6. 参考文献与来源索引

1. **Dreamtonics (2025)**. *Synthesizer V Studio 2 — Official Architecture, Vocal Modes, Smart Pitch Controls & Aspiration Documentation*. Dreamtonics Co., Ltd.
2. **Dreamtonics (2025)**. *Expression Pad, AI Retakes, and Diffusion-Based Phrase Modeling in Synthesizer V Studio 2*.
3. **Dreamtonics Technical Manual**. *Voice Parameters: Tone Shift, Gender, Tension, and Breathiness Decoupling*.
4. **LordReverb / Audio Engineering Reviews (2025)**. *Technical Analysis of Synthesizer V Studio 2 Artifact Reduction and Phrase Decay Modeling*.
5. **Dreamtonics Documentation**. *Phoneme Timing Panel & Aspiration Component Isolation in Synthesizer V Studio 2*.
6. **Dreamtonics Technical Guides**. *Smart Pitch Control Points and Contextual Vibrato Synthesis*.
7. **ACE Studio (2024–2025)**. *ACE Studio Verse & Solo Multi-Language Singing Synthesis Architecture*.
8. **Yamaha Corporation (2022–2025)**. *VOCALOID6 & VOCALOID:AI Deep Learning Singing Voice Synthesis Engine*.
9. **Liu, J., Li, C., Ren, Y., Chen, F., & Zhao, Z. (2022)**. *DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2022). arXiv:2105.02446.
10. **OpenVPI (2023–2025)**. *OpenVPI/DiffSinger: Modular SVS Pipeline (`dsdur`, `dspitch`, `dsvariance`, `LynxNet2`, Rectified Flow & Conditioner Caching)*. GitHub (`openvpi/DiffSinger`).
11. **OpenVPI (2024–2025)**. *PC-NSF-HiFiGAN & MiniNSF: Pitch-Controllable Neural Source Filter HiFi-GAN for 44.1 kHz Singing Voice Synthesis*. GitHub (`openvpi/vocoders`).
12. **Oura, K. et al. / Nagoya Institute of Technology**. *Sinsy: HMM/DNN-Based Singing Voice Synthesis System* & **Yamamoto, R. et al. (2023)**, *NNSVS: A Neural Network-Based Singing Voice Synthesis Toolkit*, ICASSP 2023. arXiv:2210.15987.
13. **Hono, Y., Takaki, S., Hashimoto, K., Oura, K., Nankaku, Y., & Tokuda, K. (2021)**. *PeriodNet: A Non-Autoregressive Raw Waveform Generative Model with a Structure Separating Periodic and Aperiodic Components*. ICASSP 2021. arXiv:2102.07932.
14. **Yoneyama, R., Wu, Y.-C., & Toda, T. (2021/2023)**. *Unified Source-Filter GAN (uSFGAN) & Harmonic-plus-Noise uSFGAN*. Interspeech 2021 / Interspeech 2022 / IEEE/ACM TASLP 2023.
15. **Yoneyama, R., Wu, Y.-C., & Toda, T. (2023)**. *Source-Filter HiFi-GAN (SiFi-GAN): Fast and Pitch Controllable High-Fidelity Neural Vocoder*. ICASSP 2023. arXiv:2210.15533.
16. **Liu, S. et al. (2024)**. *Seed-VC: Zero-Shot Voice Conversion with Diffusion Transformers and External Timbre Perturbation*. arXiv:2411.02243.
17. **YingMusic-SVC (2025)**. *Singing Voice Conversion with Energy-Balanced Rectified Flow and Singing-Adapted BigVGAN*. arXiv / Moonlight Technical Report.
18. **Gu, Y. et al. (2024)**. *Multi-Scale Sub-Band Constant-Q Transform Discriminator for High-Fidelity Singing Voice Synthesis (MS-SB-CQT)* & Singing Vocoder Fine-Tuning Analysis.
19. **Lee, S., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023)**. *BigVGAN: A Universal Neural Vocoder with Large-Scale Training (AMP + Snake Activation)*. ICLR 2023. arXiv:2206.04658; **NVIDIA (2024)**, *BigVGAN v2* (44.1 kHz, MS-SB-CQT Discriminator).
20. **Siuzdak, H. (2024)**. *Vocos: Closing the Gap between Time-Domain and Fourier-Based Neural Vocoders for High-Quality Audio Synthesis*. ICLR 2024. arXiv:2306.00814.
21. **Du, H.-P., Lu, Y.-X., Ai, Y., & Ling, Z.-H. (2023)**. *APNet2: High-Quality and High-Efficiency Neural Vocoder with Direct Prediction of Amplitude and Phase Spectra*. IEEE/ACM TASLP / arXiv:2311.11545.
22. **Lv, Z. et al. (2024)**. *FreeV: Free Lunch for Vocoders Through Pseudo Inversed Mel Filter*. Interspeech 2024.
23. **Liu, P. et al. (2025)**. *RFWave: Multi-Band Rectified Flow for Audio Waveform Reconstruction*. ICLR 2025. arXiv:2403.05010.
24. **Yu, C.-Y., & Fazekas, G. (2023)**. *Singing Voice Synthesis Using Differentiable LPC and Glottal-Flow-Inspired Wavetables (GOLF)*. ISMIR 2023.
25. **Neural Vocoder Edge Deployment & Quantization Engineering (2024–2025)**. *FP16 Quantization Noise in Transposed-Conv Vocoders (HiFi-GAN) and Context-Padded Overlap-Add for Streaming/NPU Inference*.
