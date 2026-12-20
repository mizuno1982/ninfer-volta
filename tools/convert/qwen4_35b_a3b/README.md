# Qwen4-35B-A3B artifact conversion (W16 / W8G128 / DF2 chain)

[中文](#中文) | English

This package converts the Qwen4-35B-A3B source checkpoints into NInfer `.ninfer`
containers, including the experimental **W16 hyper-connection** profile. It is
ported from [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN)
v0.4.1 (source checkout `6d0a2539`), where the chain is documented in
`docs/qwen4-release.md`.

## What is here

| Module | Role |
|---|---|
| `convert.py` | Stream the native RadixArk Qwen4 NVFP4 words into the sole `.ninfer` product container. No source tensor is dequantized or requantized. |
| `pack.py` | QPN/Volta packing primitives: `VOLTA_K4_PAIRS`, NVFP4 code/scale packing, HC up-projection tile order, draft W2 packing, TP4 W13 repack. |
| `w8g128.py` | W8G128 projection tiling, W13/W2 packing pass (`--tile-main-projections --pack-w13 --pack-mtp-w2`). |
| `hcx_w16.py` | **W16 step**: convert the packed W13 + draft W2 artifact to the W16 hyper-connection profile (`experimental/hcx-w16`, contiguous-le-v1 direct layout). |
| `dflash2.py` | DFlash2 companion attach (FP8 projections); requires PyTorch CPU tensors. |
| `mtp_fc32.py` | FC32 MTP hidden-factor correction profile. |
| `head_index.py`, `moe_controls.py` | Head-index and MoE control re-packing companions. |
| `_v2/` | Vendored NInfer **v2** artifact library (`container.py`, `layouts.py`, `layout_metadata.py`, `numeric.py`), byte-identical to the v100xN `tools/artifact/` originals. Namespaced under this package so it never collides with this fork's v3 `tools/artifact/` library. |

The ported modules are byte-identical to their v100xN originals except for the
import lines, which were rewritten to the relative package layout (`._v2.*`,
`.pack`, …). No conversion logic was changed.

## Source checkpoints

- Target model: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- DFlash2 companion (only for the DF2 attach step):
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

Both are Apache-2.0. `convert.py` reads an HF safetensors directory
(`model.safetensors.index.json` plus the NVFP4 expert `weight_scale` /
`weight_scale_2` / `input_scale` tensors and the frontend resource files).

## Requirements

- Python 3.11, run from the repository root.
- `numpy` (packing primitives).
- `torch` with CPU BF16/FP8 tensor support — **only** for the `dflash2 attach`
  step (`quantize_projection`). The core chain `convert → w8g128 → hcx_w16`
  does not import torch.

## Conversion chain

`TARGET` and `COMPANION` are local checkpoint directories. The W16 step uses
filesystem reflinks: keep every intermediate on the **same reflink-capable
filesystem** and allow space for the target plus the combined container.

```bash
python3.11 -m tools.convert.qwen4_35b_a3b.convert --model "$TARGET" --out native.ninfer
python3.11 -m tools.convert.qwen4_35b_a3b.w8g128 native.ninfer packed.ninfer \
  --tile-main-projections --pack-w13 --pack-mtp-w2
python3.11 -m tools.convert.qwen4_35b_a3b.hcx_w16 packed.ninfer w16.ninfer
# Optional DF2 companion step (needs torch):
python3.11 -m tools.convert.qwen4_35b_a3b.dflash2 attach \
  w16.ninfer "$COMPANION" qwen4_35b_a3b_df2_fp8.ninfer --profile fp8-projections-v1
```

The destination identity of the W16 profile is
`qwen4-35b-a3b / nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft`. Each step
records its report next to the output (`.conversion.json`).

## Container format status — read before serving

The chain above produces **NInfer v2** containers (`NINFER\x00\x02`), the format
of the v100xN 0.4.1 runtime. This fork's C++ runtime loads **v3** entries only
(`src/artifact/reader.cpp`), and `tools/upgrade_ninfer_v2_to_v3.py` currently
covers only the seven known official v2 inputs (Qwen3.6/3.8 family); the Qwen4
W16 identities and layouts are not in its whitelist yet.

Running the W16 profile in this fork therefore still requires the pending
runtime integration: the `gated_residual_w16{,_tp2}` kernel ports, the engine
wiring and opt-in flags (`--qwen4-hcx-w16` and companions), and a v2→v3 path
for the Qwen4 W16 identities (extending the upgrade tool or a native v3
producer). Until then this package is the reference producer of the W16
packing layouts the ported kernels must match byte-for-byte.

Topology notes from the upstream documentation: the published TP4 FC32 W16
artifact requires four NVLink-connected SM70 GPUs; the two-GPU experiment is a
separate, text-only MTP4 profile with prompts through 2051 tokens. W16
hyper-connections and the FC32 draft factors are numerical experiments that can
change outputs — they are not a lossless-conversion claim.

## Verification performed in this repository

- `python3.11 -m compileall tools/convert/qwen4_35b_a3b/` — clean.
- All seven CLI modules answer `--help` (`convert`, `w8g128`, `hcx_w16`,
  `head_index`, `moe_controls`, `mtp_fc32`, `dflash2`).
- `pack.py` primitives smoke-tested at runtime (`pack_codes`, `pack_scales`,
  `repack_tp4_w13`, `VOLTA_K4_PAIRS`) with valid N32/K16 block sizes.
- A full conversion run was **not** performed here: this environment has no
  source checkpoints and no GPU. The ported files are byte-identical (SHA-256
  verified) to the v100xN originals that produced the known-good host
  conversion.

---

## 中文

本包将 Qwen4-35B-A3B 源检查点转换为 NInfer `.ninfer` 容器，含实验性
**W16 超连接（hyper-connection）** profile。移植自
[tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) v0.4.1
（源码 `6d0a2539`），上游文档见其 `docs/qwen4-release.md`。

**内容**：`convert.py`（RadixArk NVFP4 → 原生容器，全程不反量化/重量化）、
`pack.py`（QPN/Volta 打包原语）、`w8g128.py`（W8G128/W13/W2 打包）、
`hcx_w16.py`（**W16 步骤**）、`dflash2.py`（DF2 伴随，需 torch CPU 张量）、
`mtp_fc32.py`、`head_index.py`、`moe_controls.py`，以及 `_v2/` 下字节一致
vendored 的 v2 artifact 库（与本 fork 的 v3 `tools/artifact/` 不冲突）。
除导入行改为相对包路径外，移植文件与上游字节一致，未改任何转换逻辑。

**源检查点**（Apache-2.0）：
[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)；
DF2 伴随（仅 DF2 步骤需要）：
[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。

**依赖**：Python 3.11、`numpy`；`torch`（CPU BF16/FP8）仅 `dflash2 attach`
步骤需要，核心链路 `convert → w8g128 → hcx_w16` 不导入 torch。

**转换链**（在仓库根目录运行；W16 步骤使用 reflink，所有中间文件须留在
同一支持 reflink 的文件系统上，并预留目标与合并容器的空间）：

```bash
python3.11 -m tools.convert.qwen4_35b_a3b.convert --model "$TARGET" --out native.ninfer
python3.11 -m tools.convert.qwen4_35b_a3b.w8g128 native.ninfer packed.ninfer \
  --tile-main-projections --pack-w13 --pack-mtp-w2
python3.11 -m tools.convert.qwen4_35b_a3b.hcx_w16 packed.ninfer w16.ninfer
python3.11 -m tools.convert.qwen4_35b_a3b.dflash2 attach \
  w16.ninfer "$COMPANION" qwen4_35b_a3b_df2_fp8.ninfer --profile fp8-projections-v1
```

**容器格式现状——服务前必读**：本链产出 **v2** 容器（`NINFER\x00\x02`，
v100xN 0.4.1 运行时格式）。本 fork 的 C++ 运行时只加载 **v3**
（`src/artifact/reader.cpp`），且 `tools/upgrade_ninfer_v2_to_v3.py` 目前仅
覆盖七个已知官方 v2 输入（Qwen3.6/3.8 系列），Qwen4 W16 身份与布局不在其
白名单中。因此在本 fork 中运行 W16 仍需待办的运行时集成：
`gated_residual_w16{,_tp2}` 内核移植、引擎接线与可选标志
（`--qwen4-hcx-w16` 等）、以及 Qwen4 W16 身份的 v2→v3 通路。在此之前，本包
是 W16 打包布局的参考生产器，移植内核必须与其字节一致。

拓扑说明（上游文档）：公开的 TP4 FC32 W16 工件需要四张 NVLink 互联的
SM70；双卡实验是独立的纯文本 MTP4 profile，提示词上限 2051 token。W16
超连接与 FC32 draft 因子是可能改变输出的数值实验，不构成无损转换声明。

**本仓库已验证**：`compileall` 通过；七个 CLI 模块 `--help` 正常；
`pack.py` 原语以合法 N32/K16 块尺寸完成运行时冒烟测试。完整转换**未**在
本环境执行：无源检查点、无 GPU；移植文件经 SHA-256 校验与产出已知良好宿主
转换的 v100xN 原件字节一致。