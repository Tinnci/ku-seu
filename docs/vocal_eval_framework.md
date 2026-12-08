# `ku-seu` 歌声自然度、金属感伪影与咬字清晰度评测规范

> **适用项目**：`ku-seu`（Apple Silicon ANE FP16 加速的 C++20/Metal VST3 DiffSinger 歌声合成引擎，默认 44.1 kHz / hop=512 / 128-bin Mel / Chiaki v1.7 声库）  
> **配套实现**：`tools/eval/eval_vocal.py`（Tier-1/Tier-3 本地快速信号评测）、`tools/eval/colab_perceptual_eval.py`（Tier-2 GPU 神经感知评测）、`tools/eval/test_eval_discriminative.py`（判别力回归测试）

---

## 1. 现有 4 项朴素指标的根本缺陷分析

早期音频质检脚本仅使用 **OLA 接缝通量比（OLA Seam Flux Ratio）**、**6–16 kHz 频谱平坦度（Spectral Flatness）**、**全频带自相关谐噪比（Full-band Autocorrelation HNR）** 与 **响度（LUFS）** 4 项指标。在歌声合成（SVS）与神经声码器（NSF-HiFiGAN / DiffSinger）场景下，这 4 项指标对**金属感/蜂鸣感（metallic/buzzy）**、**谐波相位撕裂（harmonic phase tearing）**、**梳状滤波（comb filtering）** 与 **扩散模型 Mel 过平滑（over-smoothing）** 存在结构性盲区：

| 朴素指标 | 数学盲区与物理失效机制 | 典型“指标合格但听感翻车”反例 |
| :--- | :--- | :--- |
| **全频带自相关 HNR** | 自相关峰值 $R(\tau_0)/R(0)$ 仅衡量信号在基频周期 $T_0$ 上是否**周期性重复**，对谐波之间的**相对相位关系**与**高频伪谐波**完全不敏感。 | 1. **零相位/固定相位锯齿波（Zero-phase buzz）**：所有谐波对齐于同一相位，听感极具刺耳电子蜂鸣/金属味，但时域周期性极强，全频带 HNR 可高达 **25–30 dB**。<br>2. **中高频失真被低频淹没**：歌声 80% 以上能量集中在基频与第一/二共振峰（< 2 kHz）；即使 3–10 kHz 存在严重 FP16 量化噪底或金属谐振，全频带 HNR 仍维持在 > 18 dB。 |
| **6–16 kHz 频谱平坦度 (SFM)** | 几何平均与算术平均之比 $\text{SFM} = \frac{\exp(\frac{1}{K}\sum \ln |X_k|)}{\frac{1}{K}\sum |X_k|}$ 仅区分“白噪声（→1）”与“尖峰谱（→0）”，无法区分**自然歌声高频谐波/清辅音摩擦**与**声码器转置卷积混叠/棋盘格伪影（checkerboard aliasing）**。 | 1. **转置卷积棋盘格伪影**：HiFi-GAN 类上采样会在 $f_s/(2\cdot s)$ 及其倍频处产生尖锐的周期性高频伪峰，反而使 SFM **偏低（看似更“纯净”）**，却造成强烈金属嘶声。<br>2. **自然气声与齿音误杀**：真实歌手的 `/s/`、`sh` 辅音和柔和气声在 6–16 kHz 本就呈现宽带噪声分布（SFM 偏高），朴素阈值极易把“真实气声”误判为失真。 |
| **OLA 接缝通量比** | 仅监测已知分块边界（chunk boundary）处的局部短时能量/谱通量突变，无法捕获分块内部因相位漂移导致的**跨帧群延迟色散**与**低频周期性梳状调制（2–15 Hz shimmer/phasing）**。 | 当 OLA 重叠相加采用平滑窗（如 Hann crossfade）但两块谐波相位未对齐（相位差 $\Delta\phi \approx \pi/2 \sim \pi$）时，接缝处能量通量并不突变，却在重叠区内引发明显的**相消干涉（梳状凹口）与空洞金属感**。 |
| **综合响度 (LUFS)** | ITU-R BS.1770 K-加权均方响度是对全曲能量的单标量积分，完全抹除时频动态结构。 | 将扩散模型严重过平滑（over-smoothed）的“糊音”或机器人平直音高波形做简单峰值/响度归一化至 -14 LUFS，LUFS 完美达标，但频谱动态方差（Global Variance）与音节咬字包络深度已严重坍塌。 |

**核心结论**：要准确量化 `ku-seu` 在 ANE FP16 推理与 DiffSinger 浅层扩散下的听感短板，必须从**相位/群延迟一致性**、**分频带谐噪结构**、**调制谱（Modulation Spectrum）**、**高频混叠/棋盘格能量**、**微韵律统计**与**神经感知模型**多个正交维度建立分层评测体系。

---

## 2. 学术界与工业界 SOTA 歌声/语音合成评测框架综述

综合 Interspeech、ICASSP、ACL、NeurIPS 及工业界语音/歌声评测基准，当前 SOTA 评测已从单一的波形保真度转向“**无参考神经感知 + 物理声学诊断 + 有参考配对失真**”三位一体架构：

1. **歌声专用 MOS 基准 — SingMOS & SingMOS-Pro**（Tang et al., 2024, *arXiv:2406.10911*; SingMOS-Pro, ICASSP 2025/2026）：
   - 首个大规模开源多语言（含中日文）歌声 MOS 标注数据集，并驱动了 **VoiceMOS Challenge 2024 Singing Track**。
   - **关键结论**：纯语音 MOS 模型直接迁移至歌声存在显著域偏移（domain gap），因歌声包含宽音域 $F_0$ 跳变、颤音（vibrato）、长元音延展与歌词清晰度；SingMOS-Pro 进一步引入**歌词准确度（Lyrics Accuracy）**与**旋律对齐度（Melody Alignment）**细粒度子维度。
2. **通用神经质量预测 — UTMOSv2、NISQA-v2、SHEET、Audiobox Aesthetics & VERSA**：
   - **UTMOSv2**（Baba et al., 2024, *arXiv:2409.09305*）：VoiceMOS 2024 Track 1 冠军，融合 SSL 语音表征与频谱图视觉分类器特征，对高保真合成语音自然度相关性最高。
   - **NISQA-v2**（Mittag et al., Interspeech 2021）：CNN + Self-Attention 架构，除总分 MOS 外可分解输出 **Noisiness（噪声）**、**Coloration（音色染色/金属感）**、**Discontinuity（断续/接缝）**、**Loudness** 四维子分，其 *Coloration* 与 *Discontinuity* 维度对声码器伪影极具诊断价值。
   - **SHEET (`sheet_ssqa`)**（Huang et al., 2024）：标准化开源主观质量估计工具包，基于优化 SSL 表征预测人类 MOS。
   - **Meta Audiobox Aesthetics**（Tjandra et al., Meta AI 2025）：覆盖语音、音乐与歌声的统一无参考美学评估，输出 **PQ（Production Quality，制作清晰度）**、**PC（Production Complexity）**、**CE（Content Enjoyment，听感愉悦度）**、**CU（Content Usefulness）**。
   - **VERSA**（Shi et al., CMU, 2024/2025, *arXiv:2412.17667*）：统一语音/音频/音乐评测套件，集成了数十种客观与神经指标，已成为 Interspeech/ICASSP SVS 论文的标准工具链。
3. **歌声转换与声码器客观基准 — SVCC 2023 & CARGAN**：
   - **SVCC 2023**（Huang et al., ASRU 2023）：确立了 SVS/SVC 必测核心指标：**MCD（Mel-Cepstral Distortion）**、**$F_0$ RMSE / $F_0$ Corr**、**Periodicity**、**ASR WER/PER** 与 **Speaker Embedding Cosine Similarity**。
   - **CARGAN 周期性与清浊音评测**（Morrison et al., ICLR 2022）：指出传统 GAN 声码器虽在 MCD 上得分不错，却容易出现基频相位漂移与蜂鸣伪影；提出 **Periodicity RMSE**、**V/UV F1** 与 **Pitch Error（cents）** 作为声码器周期保真度的黄金指标。
4. **声码器相位、混叠与过平滑专项研究**：
   - **相位失真与群延迟**：Degottex et al.（IEEE TASLP）提出 **Phase Distortion（PD）** 用于解耦声门激励与声道相位；Ai & Ling（APNet, IEEE/ACM TASLP 2023）提出**反缠绕相位/群延迟/瞬时角频率损失（Anti-wrapping Phase / Group Delay / Instantaneous Angular Frequency）**，证明群延迟色散是产生金属感与混响味的关键。
   - **转置卷积棋盘格与高频混叠**：Odena et al.（2016）与 Lee et al.（**BigVGAN**, ICLR 2023）指出 HiFi-GAN 转置卷积的不均匀重叠会在高频产生周期性棋盘格混叠能量（checkerboard aliasing），需借助抗混叠低通滤波与多分辨率频谱判别器（MRD）消除。
   - **扩散/NAR 过平滑诊断**：Ren et al.（ACL 2022, *"Revisiting Over-Smoothness in Text to Speech"*）与 Takamichi et al. 证明声学模型回归坍缩会导致 Mel 频谱的**全局方差（Global Variance, GV）**与**高频调制谱（Modulation Spectrum, MS）**能量显著塌陷。
5. **为何不单独依赖 PESQ / ViSQOL / FAD**：
   - **PESQ（ITU-T P.862）**：面向 3.1 kHz 窄带电话信道，对歌声微节奏伸缩（rubato）、宽音域基频与颤音极度敏感，微小时间偏移即触发严重误扣分。
   - **ViSQOL（Google）**：虽支持 audio 模式，但本质为全参考时频斑块相似度，依赖严格时间对齐，且无法区分“高保真但死板机械”的合成歌声。
   - **FAD（Fréchet Audio Distance，Kilgour et al., 2019）**：分布级指标，需要大样本参考集（小样本下协方差估计方差极大），对单条音频的局部爆音、破音或咬字错误完全盲目，仅适合在大规模批量模型对比时作为辅助指标。

---

## 3. `ku-seu` 三层评测架构（3-Tier Evaluation Architecture）

为兼顾**本地研发秒级闭环**、**云端 GPU 神经感知对齐**与**OpenUtau Chiaki 黄金基准 A/B 回归**，设计三层解耦评测架构：

```
Tier 1 (本地 CPU, uv, numpy+scipy, < 2s / 10s WAV)
  ├── Metallic Risk Score (0–100, 越低越好): 分频带HNR / 相位连贯性与群延迟色散 / 梳状调制峰 / 高频棋盘格混叠 / 频谱倾斜与过平滑
  ├── Pitch & Prosody Naturalness: F0提取 / 去颤音微抖动(Jitter)与微振幅抖动(Shimmer) / 颤音规律性 / 共振峰带宽代理
  └── Articulation Clarity (0–100, 越高越好): 4–8Hz音节调制深度 / 词边界谷深 / 辅音-元音爆破对比度

Tier 2 (Colab T4 GPU, tools/eval/colab_perceptual_eval.py)
  ├── 神经感知质量: SingMOS / UTMOSv2 / NISQA-v2 (Overall + Coloration + Discontinuity) / Audiobox Aesthetics (PQ, CE)
  ├── 歌词可懂度: Whisper-large-v3 Singing WER & PER
  └── 音色一致性: CAM++ / ECAPA-TDNN / WavLM-Base-SV 余弦相似度 (vs Chiaki 参考 & 乐句内部片段一致性)

Tier 3 (有参考配对 A/B, --ref openutau_chiaki.wav, 本地 CPU < 2s)
  ├── 频谱包络距离: MCD (dB, Kubichek 公式 + 可选 DTW 对齐)
  ├── 多分辨率频谱损失: MR-STFT Loss (Spectral Convergence + Log-Mag, n_fft ∈ {512, 1024, 2048})
  └── 音高与周期保真: Log-F0 RMSE (cents) / V-UV F1 / Periodicity RMSE
```

---

### 3.1 Tier 1：本地极速 DSP / 信号评测指标（`numpy` + `scipy`，单条 < 2s）

**统一预处理规范**：
- 采样率统一重采样/保持至 $f_s = 44100\text{ Hz}$，单声道 `float64`，去除直流偏置（DC removal），裁除首尾低于 $-50\text{ dBFS}$ 的纯静音段用于有效发声区统计（`active_mask`）。
- 标准 STFT 帧参数：$N_{\text{fft}} = 2048$（约 $46.4\text{ ms}$），窗函数 Hann，帧移 $H = 512$（约 $11.61\text{ ms}$，帧率 $f_{\text{frame}} \approx 86.13\text{ Hz}$，与 `ku-seu` DiffSinger 声学特征帧率严格对齐）。
- 基频与浊音掩码：采用基于归一化自相关 / YIN 差异函数的纯 `numpy/scipy` 轻量 $F_0$ 提取器（搜索范围 $80\text{--}1100\text{ Hz}$），输出逐帧基频 $f_0(t)$ 与周期强度 $p(t) \in [0, 1]$，浊音帧定义 $V = \{t \mid p(t) \ge 0.45 \land E(t) > E_{\max} - 35\text{ dB}\}$。

#### 3.1.1 金属感 / 相位 / 蜂鸣伪影检测模块（`Metallic Risk Score`）

1. **分频带谐噪比（Banded HNR）**：
   - 将音频通过 4 阶零相位 Butterworth 带通滤波器（`scipy.signal.sosfiltfilt`）划分为 3 个听觉关键子带：
     - **低频基音与基波带（Low）**：$0.08\text{--}2.0\text{ kHz}$
     - **中频共振峰与金属感敏感带（Mid）**：$2.0\text{--}6.0\text{ kHz}$（人耳对 2.5–5 kHz 歌手共振峰及金属刺耳感最敏感）
     - **高频气声与混叠带（High）**：$6.0\text{--}16.0\text{ kHz}$
   - 在浊音帧 $t \in V$ 内，按基频滞后 $\tau_0 = \text{round}(f_s / f_0(t))$ 计算各子带归一化自相关峰值 $r_b(t) = \max_{\tau \in [\tau_0-2, \tau_0+2]} \frac{R_b(t,\tau)}{R_b(t,0)}$，则子带 HNR 为：
     $$\text{HNR}_b(t) = 10 \log_{10} \frac{\text{clip}(r_b(t), \epsilon, 1-\epsilon)}{1 - \text{clip}(r_b(t), \epsilon, 1-\epsilon)} \quad (\text{dB}), \quad b \in \{\text{low}, \text{mid}, \text{high}\}$$
   - 诊断特征：同时记录 `hnr_low_db`、`hnr_mid_db`、`hnr_high_db` 以及 **高频异常谐波倒挂**（若 `hnr_high_db > 14 dB` 且接近 `hnr_mid_db`，往往意味着声码器高频产生机械蜂鸣/零相位谐波而非自然气声；若 `hnr_mid_db < 8 dB` 而 `hnr_low_db > 16 dB`，则提示中频相位撕裂或量化噪声侵蚀）。

2. **谐波相位连贯性与群延迟色散（Phase Coherence & Group-Delay Dispersion, GDD）**：
   - 设 STFT 复谱为 $X(t, k) = |X(t, k)| e^{j \phi(t, k)}$，定义主值缠绕算子 $\mathcal{W}(\theta) = (\theta + \pi) \bmod 2\pi - \pi \in [-\pi, \pi)$（对齐 Ai & Ling 2023 反缠绕思想）。
   - **帧间相位连贯度（Inter-Frame Phase Coherence, IFPC）**：对浊音帧 $t \in V$ 的前 $M=12$ 次谐波对应频点 $k_m(t) = \text{round}(m f_0(t) N_{\text{fft}} / f_s)$，计算实际帧间相位差与理论基频相位增量之残差：
     $$\Delta_t \phi(t, m) = \mathcal{W}\!\left(\phi(t, k_m) - \phi(t-1, k_m) - 2\pi \frac{m f_0(t) H}{f_s}\right)$$
     $$\text{IFPC} = \frac{1}{|V| M} \sum_{t \in V} \sum_{m=1}^{M} \cos\!\left(\Delta_t \phi(t, m)\right) \in [-1, 1]$$
     自然歌声的谐波相位平滑推进，IFPC 较高；相位撕裂或 OLA 跳变会导致 IFPC 显著下降。
   - **频域群延迟色散（Group-Delay Dispersion, GDD）**：沿频率轴计算相邻频点相位一阶差分（负群延迟）：
     $$\tau_g(t, k) = -\mathcal{W}\!\left(\phi(t, k+1) - \phi(t, k)\right)$$
     在浊音帧的 1–8 kHz 显著能量频点集合 $\Omega(t)$（幅度高于该帧峰值 $-30\text{ dB}$）上，使用圆统计（circular standard deviation）计算群延迟色散：
     $$\text{GDD} = \text{median}_{t \in V} \sqrt{-2 \ln \left|\frac{1}{|\Omega(t)|} \sum_{k \in \Omega(t)} e^{j \tau_g(t, k)}\right|} \quad (\text{rad/bin})$$
     - **双重异常边界**：GDD **过高（> 1.35 rad/bin）** 代表相位随机弥散（金属混响感、相位声码器水声）；GDD **异常过低（< 0.15 rad/bin）** 则代表所有谐波强行锁相（零相位蜂鸣/电子锯齿感）。

3. **梳状滤波 / OLA 调制谱尖峰（Comb-Filter Modulation Peak, 2–15 Hz）**：
   - 取 1–6 kHz 中高频子带的对数幅度包络 $e(t) = \log_{10}(\sum_{k \in [1\text{k}, 6\text{k}]} |X(t, k)|^2 + \epsilon)$，对其在连续发声段（长度 $\ge 1.0\text{ s}$）进行去均值加窗 FFT，得到调制谱 $M(f_{\text{mod}})$（频率分辨率 $\le 0.5\text{ Hz}$）。
   - 在 **2–15 Hz**（排除自然颤音主峰 $\pm 0.8\text{ Hz}$ 邻域，或监测窄带高 Q 值尖峰）内计算**调制谱峰中比（Peak-to-Median Ratio）**：
     $$\text{CombModPeak} = 10 \log_{10} \frac{\max_{f \in [2, 15]\text{ Hz}} |M(f)|^2}{\text{median}_{f \in [2, 15]\text{ Hz}} |M(f)|^2} \quad (\text{dB})$$
   - 物理意义：OLA 分块跨接引起的周期性相位干涉、声码器帧级增益纹波（envelope ripple）会在调制谱 2–15 Hz 处产生显著孤立尖峰（> 12 dB）；同时监测 **频域梳状倒谱峰（Spectral Comb Cepstrum Peak）**，即对浊音帧 2–10 kHz 对数幅度谱做二次 FFT 检测 0.5–5 ms 固定延迟回声引起的周期性谱凹口。

4. **高频棋盘格 / 混叠能量比（HF Checkerboard / Aliasing Ratio）**：
   - 针对 NSF-HiFiGAN 转置卷积上采样（常见步长乘积 $8\times 8\times 2\times 2\times 2 = 512$）在高频（8–20 kHz）引入的周期性非谐波伪峰与棋盘格纹理：
   - 对浊音帧 8–20 kHz 频段，将频点划分为**真实谐波邻域** $\mathcal{H}(t) = \{k \mid \min_m |f_k - m f_0(t)| \le 0.15 f_0(t)\}$ 与**谐波间谷区** $\mathcal{I}(t) = \mathcal{B}_{8\text{--}20\text{k}} \setminus \mathcal{H}(t)$，同时计算高频相邻频点二阶差分尖峰能量（捕捉棋盘格交替纹理）：
     $$\text{HF\_Aliasing\_Ratio} = \frac{\sum_{t \in V} \sum_{k \in \mathcal{I}(t)} |X(t, k)|^2}{\sum_{t \in V} \sum_{k \in \mathcal{B}_{2\text{--}20\text{k}}} |X(t, k)|^2}$$
     $$\text{Checkerboard\_Index} = \text{median}_{t \in V} \frac{\text{mean}_{k \in \mathcal{B}_{8\text{--}20\text{k}}} \big| \log|X(t,k+1)| - 2\log|X(t,k)| + \log|X(t,k-1)| \big|}{\text{mean}_{k \in \mathcal{B}_{1\text{--}4\text{k}}} \big| \log|X(t,k+1)| - 2\log|X(t,k)| + \log|X(t,k-1)| \big|}$$
   - 自然歌声在 8–20 kHz 以平滑滚降气声为主，`Checkerboard_Index` 接近 0.6–1.1；转置卷积棋盘格或 FP16 量化噪底会产生剧烈的高频锯齿波动（> 1.5）。

5. **频谱倾斜度与扩散 Mel 过平滑指数（Spectral Tilt & Over-Smoothing Index）**：
   - 计算 128-bin 对数 Mel 频谱 $S_{\text{mel}}(t, b)$（40 Hz–16 kHz，与 `ku-seu` 声码器一致）：
   - **Mel 全局时间方差（Mel Global Variance, `mel_gv`）**（Ren et al., ACL 2022）：
     $$\text{Mel\_GV} = \frac{1}{B} \sum_{b=1}^{B} \text{Var}_{t \in \text{active}}\!\left(S_{\text{mel}}(t, b)\right)$$
     扩散模型推理步数不足、CFG/噪声调度失配或回归均化会导致 Mel 频谱发糊，`mel_gv` 显著塌陷。
   - **高频调制谱保留比（High-Modulation Energy Ratio, `ms_high_ratio`）**：对每条 Mel 通道的时间轨迹计算调制功率谱，统计 10–30 Hz（细微颗粒感、瞬态、共振峰快速过渡）与 1–8 Hz（宏观音节轮廓）的能量比（dB）：
     $$\text{MS\_High\_Ratio} = 10 \log_{10} \frac{\sum_{b} \sum_{f \in [10, 30]\text{ Hz}} |M_b(f)|^2}{\sum_{b} \sum_{f \in [1, 8]\text{ Hz}} |M_b(f)|^2} \quad (\text{dB})$$
     过平滑音频会抹除 10–30 Hz 细微包络起伏，使 `ms_high_ratio` 异常偏低（< -18 dB）。
   - **频谱倾斜度（Spectral Tilt, `spectral_tilt_db_oct`）**：在 0.5–12 kHz 对平均对数功率谱做关于 $\log_2 f$ 的线性回归斜率（dB/octave）。自然清唱歌声通常为 $-9$ 至 $-15\text{ dB/oct}$；高于 $-7\text{ dB/oct}$ 表示高频尖刺/金属过亮，低于 $-18\text{ dB/oct}$ 表示闷糊/低通发虚。

#### 3.1.2 音高与韵律自然度模块（Pitch & Prosody Naturalness）

1. **去颤音微抖动（Detrended Micro-Jitter & Micro-Shimmer）**：
   - **关键陷阱规避**：学术声学测量（Titze / Praat 指南）明确指出，歌手的**自然颤音（5–7 Hz 宏观周期波动）**若直接送入传统 Jitter/Shimmer 公式，会被误算为严重病理性抖动。
   - **算法规范**：在连续浊音段（长度 $\ge 150\text{ ms}$）内，对半音轨迹 $p_{\text{st}}(t) = 12 \log_2(f_0(t)/440)$ 与帧对数能量 $a_{\text{dB}}(t)$ 施加 **8 Hz 高通滤波**（或减去 Savitzky-Golay 50 ms 平滑趋势），仅提取逐周期/逐帧高频微扰动：
     $$\text{Jitter}_{\text{micro}} = \frac{\text{mean}_t |f_0^{\text{hp}}(t) - f_0^{\text{hp}}(t-1)|}{\text{mean}_t f_0(t)} \times 100\%, \qquad \text{Shimmer}_{\text{micro}} = \text{mean}_t |a_{\text{dB}}^{\text{hp}}(t) - a_{\text{dB}}^{\text{hp}}(t-1)| \quad (\text{dB})$$
   - **双侧自然边界**：
     - 过高（Jitter > 1.2% 或 Shimmer > 0.65 dB）：粗糙、破音、蜂鸣或 $F_0$ 跳变；
     - 过低（Jitter < 0.05% 且 Shimmer < 0.04 dB）：**机械死板（Robotic / Synth-like）**，缺乏人声声带自然的微观生理微扰。
2. **浊音占比与颤音规律性（V/UV Ratio & Vibrato Regularity）**：
   - 记录有效发声段内的浊音帧占比 `voiced_ratio`（自然歌唱乐句通常在 $0.60\text{--}0.92$ 之间）。
   - 对长度 $\ge 400\text{ ms}$ 的长音段 $F_0$ 残差计算 4.5–7.5 Hz 频段功率占比与主峰频率 `vibrato_rate_hz`、幅值 `vibrato_extent_cents`（自然流行/ACG 歌声颤音速率 5.0–6.8 Hz，幅度 20–80 cents）。
3. **共振峰带宽代理（Formant Bandwidth Proxy, `formant_bw_hz`）**：
   - 对浊音帧进行预加重（$\alpha=0.97$）与 16 阶 LPC（或 40 阶实倒谱平滑包络）提取 300–3500 Hz 内的前 3 个谱峰（F1–F3）的 -3 dB 半功率带宽均值。
   - 过宽（> 260 Hz）提示扩散 Mel 过平滑导致共振峰发糊、咬字不清；过窄（< 55 Hz）提示人工共振峰尖刺或金属管状染色。

#### 3.1.3 咬字与词边界清晰度模块（Articulation & Separation Clarity）

1. **音节率包络调制深度（Syllabic Modulation Depth, 4–8 Hz）**：
   - 人声语音/歌声的音节节律集中在 3–8 Hz（Greenberg et al.; Ding et al., *Nature Neuroscience* 2017）。提取 0.3–3.5 kHz 声道核心频带的均方根幅度包络 $E_{\text{vox}}(t)$，经 2–10 Hz 带通滤波后计算归一化调制深度：
     $$\text{Syllabic\_Mod\_Depth} = \frac{\text{std}(E_{\text{vox}}^{[2,10]\text{Hz}})}{\text{mean}(E_{\text{vox}}) + \epsilon}$$
   - 若相邻字词粘连（word-boundary smearing），包络趋于平坦，调制深度显著偏低。
2. **词/音节边界谷深（Word-Boundary Dip Depth, `boundary_dip_db`）**：
   - 在平滑包络 $E_{\text{vox}}(t)$ 上使用 `scipy.signal.find_peaks` 定位音节峰（最小间距 100 ms）及相邻两峰之间的能量谷值 $E_{\text{valley}}$，计算峰谷对比度中位数：
     $$\text{Boundary\_Dip\_dB} = \text{median}_i \left(20 \log_{10} \frac{\min(E_{\text{peak}, i}, E_{\text{peak}, i+1})}{E_{\text{valley}, i} + \epsilon}\right)$$
   - 清晰咬字通常在 6–18 dB；< 4 dB 表示严重吞字/连糊。
3. **辅音-元音爆破清晰度（Consonant-to-Vowel Burst Ratio, `cv_burst_ratio_db`）**：
   - 定位浊音起音前 $40\text{ ms}$ 与清音段（$t \notin V$ 且能量高于静音阈值）的高频瞬态能量 $E_{\text{HF}}(2.5\text{--}10\text{ kHz})$，与随后元音主体（$0.3\text{--}2.5\text{ kHz}$）的稳态能量对比：
     $$\text{CV\_Burst\_Ratio} = 10 \log_{10} \frac{\text{P90}_{t \in \text{onset/unvoiced}} E_{\text{HF}}(t)}{\text{median}_{t \in V} E_{\text{LF}}(t) + \epsilon} \quad (\text{dB})$$
   - 过低（< -24 dB）说明辅音被声学模型抹平、咬字发闷；过高（> -4 dB）说明齿音/爆破音刺耳或高频伪影爆发。

#### 3.1.4 Tier-1 全指标 Pass / Warn / Fail 门限表

| 维度 | 指标键名 (`eval_vocal.py`) | 单位 | PASS（理想自然） | WARN（需关注） | FAIL（明显伪影/退化） | 主要诊断目标 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **金属/相位** | `hnr_low_db` (0.08–2k) | dB | $\ge 15.0$ | $11.0 \sim 15.0$ | $< 11.0$ | 低频基音稳定性 |
| **金属/相位** | `hnr_mid_db` (2–6k) | dB | $10.0 \sim 22.0$ | $7.0 \sim 10.0$ 或 $22.0 \sim 26.0$ | $< 7.0$ 或 $> 26.0$ | 中频噪底侵蚀 / 电子蜂鸣 |
| **金属/相位** | `hnr_high_db` (6–16k) | dB | $2.0 \sim 12.0$ | $-2.0 \sim 2.0$ 或 $12.0 \sim 16.0$ | $< -2.0$ 或 $> 16.0$ | 高频纯噪 / 异常高频谐波蜂鸣 |
| **金属/相位** | `phase_coherence_ifpc` | $[-1,1]$ | $\ge 0.72$ | $0.52 \sim 0.72$ | $< 0.52$ | 谐波帧间相位撕裂 |
| **金属/相位** | `group_delay_dispersion` | rad/bin | $0.25 \sim 1.15$ | $0.15 \sim 0.25$ 或 $1.15 \sim 1.40$ | $< 0.15$（零相位蜂鸣）或 $> 1.40$（相位弥散） | 金属感 / 水声 / 零相位失真 |
| **金属/相位** | `comb_mod_peak_db` | dB | $\le 9.0$ | $9.0 \sim 13.0$ | $> 13.0$ | OLA 梳状干涉 / 2–15 Hz 颤动伪影 |
| **金属/相位** | `hf_aliasing_ratio` | ratio | $\le 0.04$ | $0.04 \sim 0.08$ | $> 0.08$ | 8–20 kHz 非谐波混叠能量 |
| **金属/相位** | `checkerboard_index` | ratio | $0.55 \sim 1.25$ | $1.25 \sim 1.55$ | $> 1.55$ | 转置卷积棋盘格高频伪影 |
| **过平滑** | `mel_global_variance` | $\text{log}^2$ | $\ge 1.80$ | $1.10 \sim 1.80$ | $< 1.10$ | 扩散 Mel 过平滑坍塌 |
| **过平滑** | `ms_high_ratio_db` | dB | $-16.0 \sim -6.0$ | $-20.0 \sim -16.0$ 或 $-6.0 \sim -3.0$ | $< -20.0$（发糊）或 $> -3.0$（高频毛刺） | 细微动态丢失 / 颗粒噪 |
| **过平滑** | `spectral_tilt_db_oct` | dB/oct | $-15.5 \sim -8.5$ | $-18.0 \sim -15.5$ 或 $-8.5 \sim -6.5$ | $< -18.0$（闷糊）或 $> -6.5$（金属过亮） | 整体频响平衡 |
| **音高/韵律** | `micro_jitter_pct` | % | $0.12 \sim 0.85$ | $0.05 \sim 0.12$ 或 $0.85 \sim 1.30$ | $< 0.05$（机械平直）或 $> 1.30$（粗糙破音） | 声带微扰自然度 |
| **音高/韵律** | `micro_shimmer_db` | dB | $0.08 \sim 0.45$ | $0.04 \sim 0.08$ 或 $0.45 \sim 0.70$ | $< 0.04$（机械）或 $> 0.70$（抖动） | 振幅微扰自然度 |
| **音高/韵律** | `formant_bw_hz` | Hz | $75 \sim 210$ | $55 \sim 75$ 或 $210 \sim 260$ | $< 55$（金属尖峰）或 $> 260$（过平滑糊音） | 共振峰锐度 |
| **咬字清晰** | `syllabic_mod_depth` | ratio | $\ge 0.22$ | $0.14 \sim 0.22$ | $< 0.14$ | 音节节奏分离度 |
| **咬字清晰** | `boundary_dip_db` | dB | $6.0 \sim 20.0$ | $3.5 \sim 6.0$ | $< 3.5$ | 词边界谷深（吞字/粘连） |
| **咬字清晰** | `cv_burst_ratio_db` | dB | $-20.0 \sim -6.0$ | $-25.0 \sim -20.0$ 或 $-6.0 \sim -3.0$ | $< -25.0$（辅音糊）或 $> -3.0$（齿音炸） | 辅音爆破清晰度 |

---

### 3.2 Tier 2：GPU / Colab 神经感知、可懂度与音色一致性评测

Tier-1 信号指标擅长快速定位物理伪影，但无法完全替代人耳对“唱得像不像真人”与“歌词听不听得清”的高层语义判断。`tools/eval/colab_perceptual_eval.py` 在 Colab T4 GPU（约 15–30s / 批次）上运行以下神经模型：

| 评测维度 | 推荐开源模型 | 输入规格 | 输出指标与范围 | `ku-seu` 目标门限 (PASS / WARN / FAIL) |
| :--- | :--- | :--- | :--- | :--- |
| **歌声专用自然度** | **SingMOS / SingMOS-Pro** (`TangRain/SingMOS-Pro` 或 VoiceMOS24 Singing baseline) | 16 kHz 单声道 | `singmos_score` (1.0–5.0) | PASS $\ge 3.8$ / WARN $3.2\text{--}3.8$ / FAIL $< 3.2$ |
| **高保真通用 MOS** | **UTMOSv2** (`sarulab-speech/UTMOSv2`) | 16 kHz 单声道 | `utmosv2_score` (1.0–5.0) | PASS $\ge 3.7$ / WARN $3.1\text{--}3.7$ / FAIL $< 3.1$ |
| **多维失真分解** | **NISQA-v2** (`gabrielmittag/NISQA`) | 48 kHz 单声道 | `nisqa_mos`, `nisqa_coloration`（金属染色）, `nisqa_discontinuity`（接缝断续）, `nisqa_noisiness` (1.0–5.0) | `coloration` & `discontinuity` PASS $\ge 3.8$ / WARN $3.2\text{--}3.8$ / FAIL $< 3.2$ |
| **美学质量（可选）** | **Audiobox Aesthetics** (`facebook/audiobox-aesthetics`) | 48 kHz | `audiobox_pq`, `audiobox_ce` (1.0–10.0) | `pq` PASS $\ge 6.5$ / `ce` PASS $\ge 6.0$ |
| **歌词可懂度** | **Whisper-large-v3**（`faster-whisper` / `openai-whisper`）+ `pyopenjtalk` / `g2p_en` | 16 kHz + 参考歌词 | `whisper_wer` (%)、`whisper_per` (%) | PER: PASS $\le 15\%$ / WARN $15\text{--}30\%$ / FAIL $> 30\%$（注：清唱歌声 ASR 基线较朗读偏高，应结合 OpenUtau 参考同测） |
| **音色与声库一致性** | **CAM++** (`damo/speech_campplus_sv_zh-cn_16k-common`) 或 **WavLM-Base-SV** (`microsoft/wavlm-base-plus-sv`) / **ECAPA-TDNN** | 16 kHz（合成 vs Chiaki 参考 / 句内前后半段） | `timbre_sim_ref` ($\cos \in [-1,1]$)、`timbre_sim_intra` | `sim_ref`: PASS $\ge 0.78$ / WARN $0.68\text{--}0.78$ / FAIL $< 0.68$；`sim_intra`: PASS $\ge 0.85$ |

---

### 3.3 Tier 3：有参考配对 A/B 回归评测（vs OpenUtau Chiaki 参考音频）

当通过 `--ref <openutau_chiaki.wav>` 提供同一 `.ustx` 乐句由官方 OpenUtau（CPU/FP32）渲染的参考音频时，`eval_vocal.py` 自动启用 Tier-3 配对指标，精准量化 `ku-seu` ANE FP16 管线与官方参考之间的声学偏差：

1. **梅尔倒谱失真（MCD, dB）**（Kubichek, 1993）：
   - 提取 24 维梅尔频率倒谱系数（排除第 0 维能量项 $d=1\dots 24$）；若两段音频帧长不一致或存在微小节奏偏移，采用动态时间规整（DTW）对齐帧序列：
     $$\text{MCD} = \frac{1}{T_{\text{align}}} \sum_{t=1}^{T_{\text{align}}} \frac{10}{\ln 10} \sqrt{2 \sum_{d=1}^{24} \left(c^{\text{gen}}_{t,d} - c^{\text{ref}}_{t,d}\right)^2} \quad (\text{dB})$$
   - 门限：同声库同参数引擎回归 **PASS $\le 4.5\text{ dB}$**，WARN $4.5\text{--}6.5\text{ dB}$，FAIL $> 6.5\text{ dB}$。
2. **多分辨率 STFT 损失（Multi-Resolution STFT Loss）**（Yamamoto et al., *Parallel WaveGAN*, ICASSP 2020）：
   - 在 3 组分辨率 $(N_{\text{fft}}, H, W) \in \{(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)\}$ 上计算频谱收敛损失 $L_{\text{sc}}$ 与对数幅度 L1 损失 $L_{\text{mag}}$ 之和的均值：
     $$L_{\text{sc}}(s) = \frac{\| |X^{\text{ref}}_s| - |X^{\text{gen}}_s| \|_F}{\| |X^{\text{ref}}_s| \|_F + \epsilon}, \qquad L_{\text{mag}}(s) = \frac{1}{N_s} \left\| \log(|X^{\text{ref}}_s| + \epsilon) - \log(|X^{\text{gen}}_s| + \epsilon) \right\|_1$$
     $$\text{MR\_STFT} = \frac{1}{3} \sum_{s=1}^{3} \left(L_{\text{sc}}(s) + L_{\text{mag}}(s)\right)$$
   - 门限：**PASS $\le 1.20$**，WARN $1.20\text{--}1.80$，FAIL $> 1.80$。
3. **对数基频均方根误差（Log-F0 RMSE, cents）**（SVCC 2023）：
   - 仅在参考与合成同时为浊音的帧集合 $V_{\text{both}} = V_{\text{ref}} \cap V_{\text{gen}}$ 上计算音分误差：
     $$\text{LogF0\_RMSE}_{\text{cents}} = 1200 \sqrt{\frac{1}{|V_{\text{both}}|} \sum_{t \in V_{\text{both}}} \left(\log_2 f_0^{\text{gen}}(t) - \log_2 f_0^{\text{ref}}(t)\right)^2}$$
   - 门限：**PASS $\le 25\text{ cents}$**（1/4 半音内），WARN $25\text{--}50\text{ cents}$，FAIL $> 50\text{ cents}$。
4. **周期性误差（Periodicity RMSE）与清浊音 F1（V/UV F1）**（Morrison et al., CARGAN, ICLR 2022）：
   - $\text{Periodicity\_RMSE} = \sqrt{\frac{1}{T}\sum_t (p^{\text{gen}}(t) - p^{\text{ref}}(t))^2}$：**PASS $\le 0.12$**，WARN $0.12\text{--}0.20$，FAIL $> 0.20$。
   - $\text{VUV\_F1} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}$：**PASS $\ge 0.90$**，WARN $0.82\text{--}0.90$，FAIL $< 0.82$。

---

## 4. 综合评分细则与 JSON Schema 规范

### 4.1 综合评分映射规则（Composite Scoring Rubric）

为便于自动化门禁与跨版本回归对比，将 Tier-1 原始物理量通过分段线性惩罚函数 $r(x) \in [0, 1]$（`PASS` 区间内为 $0$，`WARN` 边界线性增至 $0.5$，`FAIL` 边界外饱和至 $1.0$）合成为 3 项直观的 **0–100 分制综合指数**：

1. **金属感风险分 `metallic_risk_score`（0–100，越低越好）**：
   $$\text{MetallicRisk} = 100 \times \Big( 0.22\, r_{\text{GDD}} + 0.20\, r_{\text{IFPC}} + 0.18\, r_{\text{CombMod}} + 0.16\, r_{\text{Checkerboard}} + 0.14\, r_{\text{BandedHNR}} + 0.10\, r_{\text{HFAlias}} \Big)$$
   - **PASS**：$\le 25$ ｜ **WARN**：$(25, 50]$ ｜ **FAIL**：$> 50$
2. **咬字清晰度分 `articulation_score`（0–100，越高越好）**：
   $$\text{Articulation} = 100 \times \left(1 - \Big(0.35\, r_{\text{SyllabicMod}} + 0.35\, r_{\text{BoundaryDip}} + 0.20\, r_{\text{CVBurst}} + 0.10\, r_{\text{FormantBW}}\Big)\right)$$
   - **PASS**：$\ge 70$ ｜ **WARN**：$[50, 70)$ ｜ **FAIL**：$< 50$
3. **综合自然度指数 `naturalness_index`（0–100，越高越好）**：
   - 定义过平滑健康分 $S_{\text{dyn}} = 100 \times (1 - (0.45\, r_{\text{MelGV}} + 0.35\, r_{\text{MSHigh}} + 0.20\, r_{\text{Tilt}}))$ 与韵律自然分 $S_{\text{pros}} = 100 \times (1 - (0.45\, r_{\text{Jitter}} + 0.35\, r_{\text{Shimmer}} + 0.20\, r_{\text{FormantBW}}))$：
   $$\text{NaturalnessIndex} = 0.40\,(100 - \text{MetallicRisk}) + 0.25\, S_{\text{dyn}} + 0.20\, S_{\text{pros}} + 0.15\, \text{Articulation}$$
   - **PASS**：$\ge 75$ ｜ **WARN**：$[55, 75)$ ｜ **FAIL**：$< 55$

**全局门禁判定（`verdict`）**：
- `FAIL`：任意综合分落入 `FAIL` 区间，或任意核心金属项（`group_delay_dispersion`、`comb_mod_peak_db`、`checkerboard_index`、`phase_coherence_ifpc`）触发 `FAIL`；
- `WARN`：无 `FAIL` 项，但存在任意综合分或子指标落入 `WARN` 区间；
- `PASS`：全部综合分与核心子指标均为 `PASS`。

### 4.2 `eval_vocal.py` 标准 JSON 输出 Schema

`tools/eval/eval_vocal.py` 与 `tools/eval/colab_perceptual_eval.py` 必须输出严格符合以下结构的 JSON（所有浮点数须为有限实数，禁止输出 `NaN`/`Infinity`）：

```json
{
  "schema_version": "1.0.0",
  "audio": {
    "path": ".cache/test_full_e2e_singing.wav",
    "ref_path": null,
    "sample_rate": 44100,
    "duration_sec": 8.42,
    "active_duration_sec": 7.65,
    "peak_dbfs": -1.24,
    "rms_dbfs": -16.80
  },
  "tier1_dsp": {
    "metallic": {
      "hnr_low_db": 18.4,
      "hnr_mid_db": 13.2,
      "hnr_high_db": 6.1,
      "phase_coherence_ifpc": 0.79,
      "group_delay_dispersion": 0.68,
      "comb_mod_peak_db": 6.4,
      "hf_aliasing_ratio": 0.021,
      "checkerboard_index": 0.94,
      "mel_global_variance": 2.45,
      "ms_high_ratio_db": -11.8,
      "spectral_tilt_db_oct": -11.4
    },
    "prosody": {
      "f0_median_hz": 312.5,
      "voiced_ratio": 0.78,
      "micro_jitter_pct": 0.34,
      "micro_shimmer_db": 0.19,
      "vibrato_rate_hz": 5.6,
      "vibrato_extent_cents": 38.0,
      "formant_bw_hz": 128.0
    },
    "articulation": {
      "syllabic_mod_depth": 0.31,
      "boundary_dip_db": 10.2,
      "cv_burst_ratio_db": -12.6
    }
  },
  "tier2_neural": null,
  "tier3_paired": {
    "mcd_db": 3.85,
    "mr_stft_loss": 0.94,
    "log_f0_rmse_cents": 16.2,
    "periodicity_rmse": 0.082,
    "vuv_f1": 0.934
  },
  "scores": {
    "metallic_risk_score": 18.4,
    "articulation_score": 84.2,
    "naturalness_index": 82.7,
    "dynamics_score": 88.0,
    "prosody_score": 85.5
  },
  "gates": {
    "overall": "PASS",
    "metallic_risk": "PASS",
    "articulation": "PASS",
    "naturalness": "PASS",
    "failed_metrics": [],
    "warned_metrics": []
  }
}
```

> 注：当未传入 `--ref` 时，`tier3_paired` 为 `null`；当由 `colab_perceptual_eval.py` 补全或合并时，`tier2_neural` 填充 `singmos_score`、`utmosv2_score`、`nisqa_mos`、`nisqa_coloration`、`nisqa_discontinuity`、`whisper_wer`、`whisper_per`、`timbre_sim_ref`、`timbre_sim_intra` 字段。

---

## 5. 判别力验证协议（Discriminative Sanity Test Specification）

为防止评测脚本退化为“不管输入什么都打 80 分的安慰剂”，`tools/eval/test_eval_discriminative.py` 必须构造 4 类受控合成歌声样本（44.1 kHz，3–4 秒多音节模拟歌声，含共振峰滤波与音节包络），并断言评测器能以显著统计间隔将其区分：

1. **Clean Natural Vocal（基准自然歌声）**：带自然微扰（Jitter ~0.3%、Shimmer ~0.18 dB）、5.5 Hz 柔和颤音、最小相位共振峰滤波、清晰音节谷（~10 dB）与辅音瞬态。
   - **断言**：`metallic_risk_score < 30`，`naturalness_index > 70`，`articulation_score > 65`。
2. **Buzzy / Zero-Phase Metallic Vocal（零相位蜂鸣金属声）**：将各次谐波强制零相位对齐并叠加高频棋盘格周期伪峰（8–18 kHz）。
   - **断言**：`metallic_risk_score` 显著高于 Clean（差值 $\ge +25$），且 `group_delay_dispersion` 或 `checkerboard_index` 触发异常警告/失败。
3. **Comb-Filtered OLA Vocal（梳状滤波 / 分块相位干涉声）**：模拟每 100–250 ms OLA 边界相位跳变 + 2–4 ms 短延迟梳状滤波混合。
   - **断言**：`comb_mod_peak_db` 或 `group_delay_dispersion` / `phase_coherence_ifpc` 明显恶化，`metallic_risk_score` 高于 Clean（差值 $\ge +20$）。
4. **Over-Smoothed Robotic Vocal（过平滑机械平直声）**：去除微扰与颤音、沿时间轴对频谱包络强低通平滑（抹平词边界谷与 10–30 Hz 调制）、压低高频倾斜。
   - **断言**：`mel_global_variance` 与 `syllabic_mod_depth` / `boundary_dip_db` 显著低于 Clean，`articulation_score` 低于 Clean（差值 $\ge 20$），`naturalness_index` 明显低于 Clean（差值 $\ge 15$）。

---

## 6. 参考文献

1. **Tang, Y., Shi, J., Wu, Y., & Jin, Q. (2024).** *SingMOS: An Extensive Open-Source Singing Voice Dataset for MOS Prediction.* arXiv:2406.10911 (VoiceMOS Challenge 2024 Singing Track; 扩展版 **SingMOS-Pro**, ICASSP 2025/2026).
2. **Baba, K., Nakata, W., Saito, Y., & Saruwatari, H. (2024).** *The T05 System for The VoiceMOS Challenge 2024: Transfer Learning from Deep Image Classifier to Naturalness MOS Prediction of High-Quality Synthetic Speech (UTMOSv2).* arXiv:2409.09305.
3. **Shi, J., Watanabe, S., et al. (2024/2025).** *VERSA: A Versatile Evaluation Toolkit for Speech, Audio, and Music.* arXiv:2412.17667.
4. **Mittag, G., Naderi, B., Chehadi, A., & Möller, S. (2021).** *NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets.* Proc. Interspeech 2021.
5. **Huang, W.-C., Violeta, L. P., Liu, S., Shi, J., & Toda, T. (2023).** *The Singing Voice Conversion Challenge 2023 (SVCC 2023).* Proc. IEEE ASRU 2023.
6. **Tjandra, A., et al. (Meta AI, 2025).** *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound.* Meta AI Technical Report.
7. **Morrison, M., Kumar, R., Kumar, K., Seetharaman, P., Courville, A., & Bengio, Y. (2022).** *Chunked Autoregressive GAN for Conditional Waveform Synthesis (CARGAN).* Proc. ICLR 2022.
8. **Lee, S., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023).** *BigVGAN: A Universal Neural Vocoder with Large-Scale Training.* Proc. ICLR 2023.
9. **Ai, Y., & Ling, Z.-H. (2023).** *APNet: An All-Frame-Level Neural Vocoder Incorporating Direct Prediction of Amplitude and Phase Spectra.* IEEE/ACM Transactions on Audio, Speech, and Language Processing (TASLP), 31, 2145–2157.
10. **Degottex, G., & Erro, D. (2014).** *A Uniform Phase Representation for the Harmonic Model in Speech Synthesis Applications.* EURASIP Journal on Audio, Speech, and Music Processing.
11. **Ren, Y., Tan, X., Qin, T., Zhao, Z., & Liu, T.-Y. (2022).** *Revisiting Over-Smoothness in Text to Speech.* Proc. ACL 2022.
12. **Yamamoto, R., Song, E., & Kim, J.-M. (2020).** *Parallel WaveGAN: A Fast Waveform Generation Model Based on Generative Adversarial Networks with Multi-Resolution Spectrogram.* Proc. IEEE ICASSP 2020.
13. **Kubichek, R. (1993).** *Mel-Cepstral Distance Measure for Objective Speech Quality Assessment.* Proc. IEEE Pacific Rim Conference on Communications, Computers and Signal Processing.
14. **Kilgour, K., Zuluaga, M., Roblek, D., & Sharifi, M. (2019).** *Fréchet Audio Distance: A Metric for Evaluating Music Enhancement Algorithms.* Proc. Interspeech 2019.
15. **Wang, H., Zheng, S., Chen, Y., Cheng, L., & Chen, Q. (2023).** *CAM++: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking.* Proc. Interspeech 2023.
16. **Chen, S., et al. (2022).** *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing.* IEEE JSTSP.
