# `ku-seu` Tier-2 神经感知基线评测报告（Google Colab T4 GPU）

> **评测脚本**: `tools/eval/colab_perceptual_eval.py`（Schema `v1.0.0`，对齐 `docs/vocal_eval_framework.md` §4.2）  
> **运行环境**: Google Colab `Tesla T4` GPU（`PyTorch 2.14.1+cu130`，CUDA 加速，16 kHz 单声道重采样）  
> **评测样本**: `.cache/test_full_e2e_singing.wav`（**Post-P0/P1 最新 E2E**，5.98s）与 `.cache/our_time_ane_singing.wav`（早期 E2E，3.24s）  
> **算力消耗与回收**: 本次评测消耗 **`0.11` Compute Units**（`171.04 → 170.93 CU`），已完成 `colab stop --all` 并通过 `colab usage` 确认 **`Active assignments: 0`**（无残留 GPU 实例）。

---

## 1. 核心评测结果总览（Tier-2 神经感知 vs Tier-1 本地 DSP）

> 注：下表 `test_full_e2e_singing.wav` 的 Tier-1 DSP 指标系对本次上云评测的同一份 **Post-P0/P1** WAV 实测所得（`Overall = WARN`），而非早期 `docs/eval_baseline_report.md` 中的 Pre-P0/P1 历史基线。

| 指标维度 | 指标名称（模型） | 目标阈值 | `test_full_e2e_singing.wav`（Post-P0/P1） | `our_time_ane_singing.wav`（早期 E2E） | 演进变化（最新 vs 早期） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier-2 感知质量** | **UTMOS / SingMOS** (`tarepan/SpeechMOS:utmos22_strong`, 1–5) | ≥ 3.20（可用）<br>≥ 3.80（生产） | **`1.7293`** | **`1.2712`** | **`+0.4581` MOS** |
| **Tier-2 歌词清晰度** | **Whisper Singing WER** (`openai/whisper-small`) | ≤ 25.0% | **`75.00%`** | **`100.00%`** | **`-25.00 pct`** |
| **Tier-2 音素清晰度** | **Whisper Singing PER（字符级代理）** | ≤ 15.0% | **`39.13%`** | **`100.00%`** | **`-60.87 pct`** |
| **Tier-2 音色稳定性** | **WavLM 句内音色一致性 `timbre_sim_intra`** (`microsoft/wavlm-base-plus-sv`) | ≥ 0.85 | **`0.8168`** | **`0.6617`** | **`+0.1551`** |
| **Tier-2 跨句音色** | **WavLM 跨音频说话人相似度 `timbre_sim_ref`**（两音频互测） | ≥ 0.80 | **`0.7732`** | **`0.7732`** | 同一声库一致性中等 |
| **Tier-1 DSP（实测）** | `MetallicRisk` (↓) / `Naturalness` (↑) / `Articulation` (↑) | ≤ 25 / ≥ 75 / ≥ 70 | **28.47** (`WARN`) / **81.97** (`PASS`) / **90.00** (`PASS`) | **72.95** (`FAIL`) / **43.74** (`FAIL`) / **77.57** (`PASS`) | `-44.48` / `+38.23` / `+12.43` |
| **Tier-1 HNR（实测）** | `hnr_low` / `hnr_mid` / `hnr_high` (dB) | ≥15 / ≥10 / ≥2 | **20.65** (`PASS`) / **4.01** (`FAIL`) / **-7.07** (`FAIL`) | **5.65** / **-12.31** / **-12.89** | `+15.00` / `+16.32` / `+5.82` dB |
| **Tier-1 关键细项** | `IFPC` / `GDD` / `Comb` / `hf_aliasing` / `tilt` | ≥0.72 / ≤1.15 / ≤9 / ≤0.04 / [-15.5,-8.5] | **0.580** (`WARN`) / **1.03** (`PASS`) / **12.33 dB** (`WARN`) / **0.0342** (`PASS`) / **-7.58** (`WARN`) | 0.289 / 1.82 / 12.09 dB / 0.262 / -1.60 | 低频与混叠已过线，中高频与相位残留未过线 |
| **Tier-1 共振峰/边界** | `formant_bw_hz` / `boundary_dip_db` / `cv_burst_ratio_db` | 75–210 / 6–20 / -20–-6 | **430.7 Hz** (`FAIL`) / **27.03 dB** / **-18.93 dB** (`PASS`) | 473.7 Hz / 5.51 dB / -3.31 dB | 边界与爆破比改善，共振峰仍过宽 |
| **T4 推理耗时** | `elapsed_sec`（含模型加载） | — | 52.61s（冷启动下载） | 12.82s（热缓存） | — |

---

## 2. Whisper 歌唱识别逐词对比与咬字诊断

### 2.1 `test_full_e2e_singing.wav`（Post-P0/P1 最新 E2E）
- **参考歌词（Ground Truth）**:
  > `"Something is stirring shifting ground it's just begun"`
- **Whisper 识别结果（`openai/whisper-small`）**:
  > `"Something is feeling Chiffing growl It's too big... none"`
- **误差指标**: **WER = `75.0%`**，**PER（字符级编辑距离代理）= `39.13%`**

逐词对齐分析：

| 参考词 | Whisper 识别 | 错误类型 | 声学与工程归因（对应 Post-P0/P1 实测） |
| :--- | :--- | :--- | :--- |
| `Something is` | `Something is` | 正确 | 低频谐波良好（`hnr_low = 20.65 dB PASS`），句首元音与节律清晰 |
| `stirring` | `feeling` | 辅音替换 | 2–6 kHz 中频 HNR 仍严重不足（`hnr_mid = 4.01 dB FAIL`），`/st/` 擦塞簇被中高频非谐波噪声掩蔽 |
| `shifting` | `Chiffing` | 擦音硬化 + 尾塞音丢失 | 高频 HNR 仍为负值（`hnr_high = -7.07 dB FAIL`）叠加 `formant_bw_hz = 430.7 Hz (FAIL)`，导致 `/ʃ/ → /tʃ/`、`/ft/ → /ff/` |
| `ground` | `growl` | 句尾鼻音/塞音模糊 | 共振峰峰谷发宽（`430.7 Hz` vs 目标 `75–210 Hz`），句尾 `/nd/` 音色辨识度下降 |
| `it's` | `It's` | 正确 | 短促音节保留 |
| `just begun` | `too big... none` | 音节切分与清浊混淆 | 词间停顿/能量跌落偏深（`boundary_dip_db = 27.03 dB`，出现 `"big... none"` 断句）叠加残留 OLA 梳状调制（`comb_mod_peak_db = 12.33 dB WARN`） |

### 2.2 `our_time_ane_singing.wav`（早期 E2E）
- **参考歌词**: `"our time is now"`
- **Whisper 识别结果**: `"すこしです!"`（跨语种幻觉为日语，**WER = `100.0%`**，**PER = `100.0%`**）
- **诊断**: 早期版本 `voiced_ratio = 0.123`、`hnr_mid = -12.31 dB`、`IFPC = 0.289`，有效谐波几乎被高频金属噪声淹没，ASR 完全无法识别为英语歌唱。

---

## 3. Tier-1 DSP 与 Tier-2 神经感知联合解读

1. **Tier-1 与 Tier-2 方向一致，但 Tier-2 暴露了 Tier-1 综合分数的“盲区”**：
   - 从 `our_time_ane_singing.wav` 演进到 Post-P0/P1 `test_full_e2e_singing.wav`，Tier-1 `MetallicRisk` 大幅降至 `28.47 (WARN)`、`Naturalness = 81.97 (PASS)`、`Articulation = 90.00 (PASS)`；同步反映到 Tier-2，UTMOS 提升 **`+0.46 MOS`**（`1.27 → 1.73`）、Whisper PER 从 `100%` 降至 **`39.13%`**、WavLM 句内音色一致性提升 **`+0.155`**（`0.662 → 0.817`）。
   - **关键背离信号**：尽管 Tier-1 的 `Naturalness (81.97)` 与 `Articulation (90.00)` 已触发 `PASS`，但 Tier-2 神经模型给出的 **UTMOS 仅 `1.7293`**、**Whisper WER 仍高达 `75.0%`**。这说明 **P0/P1 已经修好了低频 HNR（`20.65 dB`）、群延迟（`1.03 rad`）、高频混叠（`0.0342`）和宏观音节起伏（`boundary_dip_db = 27.03 dB`、`cv_burst_ratio_db = -18.93 dB`）**，但人类感知与 ASR 最敏感的 **3 个 Tier-1 `FAIL` 项 + 3 个 `WARN` 项** 仍是硬瓶颈。

2. **为何 Post-P0/P1 的 UTMOS 仍停留在 `1.7293`（远低于 `≥ 3.2` 目标）？**
   - *注*：`utmos22_strong` 主要基于语音语料（VoiceMOS 2022）训练，对歌唱的宽音域与颤音通常存在约 `0.3–0.5 MOS` 的域偏移惩罚；但即便扣除域偏移，`1.73` 依然明确处于**听感劣化区间**。
   - **核心瓶颈 1——中高频 HNR 坍塌（`hnr_mid = 4.01 dB FAIL`，`hnr_high = -7.07 dB FAIL`）与偏平频谱倾斜（`spectral_tilt = -7.58 dB/oct WARN`）**：2–16 kHz 存在大量非谐波金属/气声底噪（对比单 chunk NSF 参考 `test_ane_nsf.wav` 的 `hnr_mid = 15.95 dB`、`hnr_high = 7.27 dB`、`tilt = -10.07 dB/oct`），直接拉低 UTMOS 并将 `stirring / shifting` 等高频辅音淹没。
   - **核心瓶颈 2——共振峰过度展宽（`formant_bw_hz = 430.7 Hz FAIL`，目标 `75–210 Hz`）**：声学 Mel 特征或频谱细节模糊，直接解释了 Whisper 出现 **PER 中等（`39.13%`）但 WER 偏高（`75.0%`）** 的现象——元音轮廓可辨，但辅音瞬态与词尾共振峰锐度不足。
   - **核心瓶颈 3——残留相位不一致与 OLA 梳状调制（`IFPC = 0.5803 WARN`，`comb_mod_peak_db = 12.33 dB WARN`）**：虽较 Pre-P0/P1 的 `14.30 dB` 有所收敛，但仍高于 `≤ 9.0 dB` 门限，造成残留金属颤振感。

3. **音色一致性（`timbre_sim_intra = 0.8168`）并非当前首要瓶颈**：
   - 句内 1.5s 滑窗 WavLM 余弦相似度已达 `0.8168`（距 `≥ 0.85` 目标仅差 `0.033`），说明 Chiaki 声库主体音色在全句中较为稳定；待中高频 HNR 与共振峰锐度修复后，预计 `timbre_sim_intra` 与跨句 `timbre_sim_ref`（`0.7732`）均可自然跨过 `0.85`。

---

## 4. 下一步可执行的工程优先级建议

结合本报告 Post-P0/P1 联合诊断，当前距离 Tier-1 `Overall = PASS`（`MetallicRisk ≤ 25`、`hnr_mid ≥ 10 dB`）与 Tier-2 达标的核心动作聚焦于以下两点：

1. **P0（攻克 `hnr_mid = 4.01 dB FAIL` / `hnr_high = -7.07 dB FAIL` 与 `formant_bw_hz = 430.7 Hz FAIL`）**：
   - 结合 ANE FP16 vs ORT FP32 / `dsvariance` / 求解器（RK2）对照实验定位 2–16 kHz 非谐波噪声与 Mel 过平滑的精确来源，将 `hnr_mid` 推升至 `≥ 10 dB`、`hnr_high` 推升至 `≥ 2 dB`、`formant_bw_hz` 收窄至 `≤ 210 Hz`、`spectral_tilt` 回到 `[-15.5, -8.5] dB/oct`。
2. **P1（收敛残留 `comb_mod_peak_db = 12.33 dB` 与 `IFPC = 0.5803`）**：
   - 进一步抑制多 chunk 拼接处的相位离散与周期性调制（目标 `comb_mod_peak_db ≤ 9.0 dB`、`IFPC ≥ 0.72`），同时避免过深停顿切分（`boundary_dip_db = 27.03 dB → 6–20 dB`），将 `MetallicRisk` 从 `28.47` 压降至 `≤ 25`。
3. **Colab T4 复测门禁**：
   - 当本地 Tier-1 达到 `Overall = PASS` 后，复跑 `colab_perceptual_eval.py` 验收 **UTMOS ≥ 3.20**、**Whisper WER ≤ 25%**、**Whisper PER ≤ 15%**、**WavLM `timbre_sim_intra` ≥ 0.85**。

---

## 5. 算力审计与可复现信息

- **运行前余额**: `171.04 compute units`（`Active assignments: 0`）
- **运行后余额**: `170.93 compute units`（`Usage rate: 0.00/hr`，**`Active assignments: 0`**）
- **净消耗**: `0.11 compute units`
- **原始输出摘要**:
  - `test_full_e2e_singing.wav` (Post-P0/P1): `utmosv2_score=1.7293`, `singmos_score=1.7293`, `whisper_wer=75.0`, `whisper_per=39.13`, `timbre_sim_intra=0.8168`, `timbre_sim_ref=0.7732`
  - `our_time_ane_singing.wav` (Earlier E2E): `utmosv2_score=1.2712`, `singmos_score=1.2712`, `whisper_wer=100.0`, `whisper_per=100.0`, `timbre_sim_intra=0.6617`, `timbre_sim_ref=0.7732`
