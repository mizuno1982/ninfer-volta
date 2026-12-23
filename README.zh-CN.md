# NInfer-volta

[English](README.md) ｜ 中文

NInfer-all 的 **Volta 专用**分支：同一套从零编写的 C++/CUDA 推理引擎，裁剪到只面向 NVIDIA Tesla
V100（compute capability 7.0），并为双卡参考主机而构建 —— 2× V100-SXM2-16GB 经 NVLink 以张量并行 2
运行。它保留基座在 `sm_70` 上能运行的全部模型家族（Qwen3.5 家族、Qwen3.8-Flash-Next、dense Qwen4、
Qwen4-35B-A3B、Edge0、Gemma 4、Flint、DeepSeek-V4.1-Flash、Inkling 2 Mini、Ternary Bonsai 2 与 2.5）
及其 `.ninfer` v3 工件，并在一块或两块 V100 上（Linux）提供 OpenAI、Anthropic 与 llama.cpp API。

它还集成了 [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) 的 Volta 技术 —— W16
hyper-connections、快速 NVFP4 解码、INT8 长注意力、融合 allreduce 尾声、MTP 前缀复用 —— 作为**可能改变输出、默认关闭**的可选路径。每一项候选技术的来源都被追溯、分级，并列于
[V100 sources](#v100-开源项目集成) 与[集成研究记录](docs/maintainer/volta-integration-research.md)。

**[更新内容](#更新内容)** · [快速开始](#快速开始) · [支持的 GPU](#支持的-gpu) · [支持的模型](#支持的-模型) ·
[性能](#性能) · [功能特性](#功能特性) · [V100 sources](#v100-开源项目集成) · [构建](#构建) ·
[文档](docs/README.md)

NInfer-volta 经由 NInfer-3090 系列延续 NInfer-all，上溯至
[NInfer](https://github.com/Neroued/ninfer)；[CONTRIBUTORS.md](CONTRIBUTORS.md) 列出了每个上游分支的贡献者。本分支自身的历史始于 2026-12-20。

> [!NOTE]
> **状态。** 本分支源码完整，可针对单一 `sm_70` 目标用 CUDA 12.8 或 12.9 编译。已在 V100 主机上运行：在两块 Tesla V100-SXM2-16GB 上，它与同一引擎的生产 `ninfer-all` 镜像表现一致（[性能](#性能)）。继承自上游的每一个性能数字都在其他 GPU 上测得，并已如此标注。**W16 模型尚未测试**：已移植的 `gated_residual_w16_tp2` 内核仅经编译验证，尚无任何引擎路径引用它，也没有在任何主机上服务过 W16 工件。
> 构建标识为 `Ninfer-volta v0.1.4 build <日期>-<变更次数>`；[VERSION](VERSION) 文件记录每次变更的时间与次数，[scripts/volta-bump-version.sh](scripts/volta-bump-version.sh) 负责推进它。

内置的 [Web 监控面板](docs/server-endpoints.md#web-monitor) 在 `/monitor` 提供服务：一个静态页面，没有 sidecar。仪表盘卡片在浏览器端由 `GET /metrics` 解析；Recent requests 与 Model log 卡片由引擎从请求历史服务（`GET /monitor/requests` 与 `GET /monitor/log`，受 key 保护，启动时从 `--request-log-jsonl` 种子化）；Chat 标签页在浏览器里把输入的提示词用页面持有的 key 发到 `POST /v1/chat/completions`。卡片可拖动排序，浏览器记住布局。双卡参考主机上，生成中与 Chat 标签页：

![NInfer-volta Web 监控面板，生成中：解码 141.8 t/s，MTP 草稿接受率 75.5%，前缀缓存命中 100%，Recent requests 由引擎的请求历史服务](docs/assets/monitor-dashboard.png)

![NInfer-volta Web 监控面板 Chat 标签页：在浏览器里用页面的 API key 提问并得到回答](docs/assets/monitor-chat.png)

## 更新内容

<!-- 仅记录新颖性：新模型、家族、工件、平台、选项、端点、格式或模式，或某条已打通路径的实测加速。不记录任何修复（崩溃、错误输出、启动失败、漏判情形、回归及其挽回速度的加速、随之而来的选项与默认值），不记录 guards、诊断、内部、CI、构建、测试或文档变更，也不记年表：没有新颖性的日期不占一行。每个日期一行，每项数词，各链接到载有细节的文档；条目不作解释：无描述、机制、条件、选项值、模型列表、测量或硬件。完整规则见 CONTRIBUTING.md "Documentation describes the current state"。 -->

- **2026-12-23：** [Muse、DeepSeek-V4.1 与 Mistral 5 家族更新](docs/maintainer/volta-family-porting.md)；[Mistral 5 适配器](docs/adapters.md#lora-adapters-on-mistral-5)；[DeepSeek-V4.1 loop 适配器](docs/looped-deepseek.md#running-deepseek-v41-with-the-adapter)；[按实测选择路由](docs/device-profiles.md#where-profiles-come-from)。
- **2026-12-22：** [运行时模型默认值](docs/serving.md#runtime-model-defaults)端点；监控面板的
  [请求历史馈送与 Chat 标签页](docs/server-endpoints.md#web-monitor)；
  [静帧图解码快速路径](docs/maintainer/volta-v042-porting.md)。
- **2026-12-21：** `/monitor` 上的 [Web 监控面板](docs/server-endpoints.md#web-monitor)；GitHub Container Registry 与发布资产中的 [`sm_70` 镜像](#docker)；[Linux 权重上传](docs/maintainer/artifact-container.md#device-uploads-from-the-file-cache)复用文件缓存中的块。
- **2026-12-20：** [NInfer-volta](https://github.com/mizuno1982/ninfer-volta)，Volta 专用分支：NInfer-all 的 `sm_70` 独占构建；[构建标识](#版本与构建标识) `Ninfer-volta v0.1.4 build <日期>-<次数>`；面向 [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) 技术的 [V100 集成研究](docs/maintainer/volta-integration-research.md)；[AnyJev 决策、选项标定与共享推理上限](docs/decisions.md#anyjev-compatibility)；更多分词器上[最多 255 个选项](docs/decisions.md#typed-decisions)；[AVX 专家计算](docs/flash-experts.md#the-cpu-share)；[PTQ1_0 矩阵乘积](docs/gguf.md#ptq1_0-matrix-products)；PLE 与 Engram 的 [RAM 读取更快](docs/flash-tables.md#reads-from-ram)。
- **2026-12-19：** 放不下的主机专家[留在 RAM 中](docs/flash-experts.md#host-experts-that-do-not-all-fit)；Qwen3.8-27B、Qwen3.6-35B-A3B 与 DeepSeek-V4.1 [默认起草](docs/options.md#--spec)；[Inkling 2](docs/inkling2.md#what-runs)与 [DeepSeek-V4.1](docs/deepseek-v41.md#images) 的图像编码更快；Flint 与 Inkling 2 [多出六种 KV 格式](docs/memory.md#sealed-kv)；Flint、Gemma 4、DeepSeek-V4.1-Flash 与 Inkling 2 的序列[共享注意力缓存](docs/memory.md#shared-growing-caches)；`/v1/completions` 配合 `echo` 可取[提示词 log 概率](docs/server-options.md#--prompt-logprobs)；[流水线阶段在有空闲请求槽时继续读取单一提示词](docs/maintainer/pipeline-stages.md#overlapped-prompt-chunks)；[Flash-Next 磁盘专家](docs/flash-experts.md#long-prompts-with-disk-experts)可共享提示词调用并重放解码图。
- **2026-12-18：** [Qwen4-35B-A3B Uncensored DealignAI Q4_K_M](docs/qwen4-validation.md#uncensored-dealignai-q4_k_m)。
- **2026-12-17：** [Version 4 工件](docs/weight-conversion.md#write-and-repack-v4)；[Swift Qwen4-35B-A3B](docs/recipes.md#swift-qwen4-35b-a3b) 提供 IQ3_XXS 与 IQ4_XS；[更小的 Qwen4 索引键](docs/flash-memory.md#pooled-index-keys)；[磁盘专家读取更快](docs/expert-disk-reads.md#how-the-experts-are-read)；[模型切换更快](docs/performance.md#weight-loading)；Gemma 4 与 Qwen 的[分词器加载与编码更快](docs/maintainer/qwen3_5-model.md#tokenization)。
- **2026-12-16：** [Qwen4-35B-A3B](docs/models.md#qwen4-35b-a3b) 提供 NVIDIA 的 NVFP4 与 ISTA-DASLab 的 GSQ-RCO Q3_K、Q4_K_S；[KV 缓存](docs/memory.md#sealed-kv)可每个值用 2 位。
- **2026-12-15：** [聊天设置](docs/maintainer/launcher-profiles.md)推荐适合你的 GPU 的模型。
- **2026-12-14：** [DeepSeek-V4.1-Flash-1214](docs/deepseek-v41.md#deepseek-v4.1-flash-1214) 已提供，并带自己的 Engram 表。
- [完整变更日志](./CHANGELOG)

基座引擎自身的历史（NInfer-all、NInfer-3090 系列及其分支，至 2026-12-21）原样继承；上表条目列出的是该分支新增的内容与随基座一同继承的内容，完整记录见 [CONTRIBUTORS.md](CONTRIBUTORS.md) 与上游仓库。

## 快速开始

最快的路径是已发布的 Docker 镜像（见[Docker](#docker)）：拉取 `sm_70` 独占镜像，下载一个工件（见[全部模型](#支持的-模型)）并运行服务；从源码构建引擎（见[构建](#构建)）再直接运行二进制的路径同样可行。服务器在 http://127.0.0.1:8080/v1 提供 OpenAI 与 Anthropic API，并在那里应答类型化决策（typed decisions）。

```bash
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

hf download WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3 \
  Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --local-dir models

# 单块 Tesla V100-SXM2-16GB（上游在该卡上实测上下文 241,664 tokens）：
docker run --rm --gpus all -p 8080:8080 -v "$PWD/models:/models:ro" \
  ghcr.io/mizuno1982/ninfer-volta:sm70 \
  serve /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --model-id qwen38-27b --max-context 131072

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b","messages":[{"role":"user","content":"Hello"}]}'

curl http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "payments and refunds", "shipping": "deliveries"}},
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"}}}'
```

第二个请求是[类型化决策](docs/serving.md#typed-decisions)：每个答案都附带每个选项的概率，读自模型首 token 对各标签的对数概率。

从源码构建时，同样的服务是构建（见[构建](#构建)：`scripts/fetch-media-sources.sh`、一次 `cmake` 配置与构建）之后的 `./build/apps/serve/ninfer-serve`。在双卡参考主机上，`--devices 0,1 --tensor-parallel` 把模型经 NVLink 分到两块 V100 上；本仓库的 [compose.yaml](compose.yaml) 用其标定的 `v100` profile 提供该切分（`docker compose up -d --wait`）。各模型与各显存容量的选项及启动配方见 [docs/recipes.md](docs/recipes.md)，每项也都有一份 `configs/` 里的[配置文件](docs/cli.md#launch-configuration-files)供 `--config` 读取。这些命令已在那台参考主机上运行；上文状态说明与[性能](#性能)界定了已验证的范围。

## 支持的 GPU

**仅 Tesla V100**（compute capability 7.0，`sm_70`）。本分支**专为 Volta 优化**：构建只编译单一 `sm_70` 目标，仓库中每一条内核路由、设备 profile 与集成都以该架构为目标。基座引擎的其他架构 —— Turing `sm_75`、Ampere `sm_80`/`sm_86`、Ada `sm_89`、Blackwell `120a` —— 在此**不被编译**，在这些卡上运行本分支**不受支持**。构建用 CUDA 12.8 或 12.9；上游 CUDA 13.x 发布线不含 `sm_70` 目标。

| GPU | 显存 | 说明 |
|---|---|---|
| Tesla V100-SXM2-16GB | 16 GB | 参考卡；一对 NVLink 可跑 `--devices 0,1 --tensor-parallel` |
| Tesla V100-SXM2-32GB | 32 GB | 内置设备 profile（Q8 MoE prefill 前沿） |
| Tesla V100-PCIe-16GB / 32GB | 16 / 32 GB | 首次启动时校准一次 |

*点击各节展开。*

<details>
<summary><b>16 GB 能装下什么</b> —— 在 Tesla V100-SXM2-16GB 上继承的实测</summary>

| 可运行 | 上下文 |
|---|---|
| Gemma 4 26B-A4B Q4_0 | 61,440 tokens |
| Qwen3.8-27B GSQ-RCO IQ3_S | 241,664 tokens |
| 官方 Qwen3.8-27B 加 `--embedding-q4 --lm-head-q4` | — |
| 专家置于主机内存的 Inkling 2 Mini | — |

这些是上游在同一卡、同一架构上的实测；本分支在其 `sm_70` 构建上重新验证。更大的 MoE 家族（Qwen3.8-Flash-Next、Edge0、DeepSeek-V4.1-Flash）从锁页主机内存或磁盘流式读取其专家。

</details>

<details>
<summary><b>Volta 路由与限制</b> —— `sm_70` 能跑什么、不能跑什么</summary>

- **Volta 内核路由。** `sm_70` 构建以其自己的 small-T、注意力与 prompt 路由运行，建立在仿真的 Ampere warp 原语之上（以 shuffle、共享内存、FP32 FMA 与 dp4a 取代 `cp.async`、`ldmatrix` 与 `m16n8`）。QPN 融合反量化 NVFP4 GEMM 家族是 Volta 独占的，是本分支主要的 dense 投影路径。
- **设备 profile。** V100 profile 已内置；`70` 构建运行自己的路由，因此 V100 profile 只保存 GDN prefill 开关、GGUF 加载调度，以及对 SXM2 32 GB 卡的 Q8 MoE prefill 前沿。其他 V100 变体在首次启动时校准一次（约 12 秒），`ninfer-calibrate` 可在驱动或时钟变更后重新测量（[设备 profile](docs/device-profiles.md)）。
- **Volta 上不可用。** NVFP4 专家权重（`120a` W4A4 路由）、FP8 A8 / NVFP4 W4A4 张量核心路由、NVFP4 KV-cache prompt 内核与 programmatic dependent launches 均**不被编译**。需要它们的工件 —— Qwen3.6-35B-A3B NVFP4、Edge0 NVFP4 潜在专家、Inkling 2 NVFP4 专家库 —— 在此**无法运行**；请使用其 Q4/Q8 或主机专家形式。
- **每卡速度。** [性能](docs/performance.md)列出实测速率；本分支的 V100 数字待完成（构建主机无 GPU）。

</details>

## 支持的模型

每个名称链接到其 Hugging Face 卡片。`hf download REPO FILE.ninfer --local-dir models` 获取一个文件，程序也可直接接受仓库本身代替路径（[来自 Hub 的工件](docs/cli.md#artifacts-from-the-hugging-face-hub)）。Bonsai、GSQ-RCO、looped、Flash-Next、Edge0、Qwen4-35B-A3B、Gemma 4、Flint、DeepSeek-V4.1-Flash 与 Inkling 2 工件使用仅本引擎能读取的格式。行按每权重位数从少到多排列。✓ 表示工件携带该组件，— 表示不携带。Drafting 列出工件携带的 drafter；带链接的是一个独立工件。Flash-Next、Edge0、Qwen4-35B-A3B 与 DeepSeek-V4.1-Flash 模型还需要一个 n-gram 表（独立工件）：其 Notes 链接了它，[N-gram 表](#n-gram-表)列出全部。

**Volta 兼容性。** 本目录列出的是上游工件；在这个 `sm_70` 专用分支上，工件只有当其权重格式为 Volta 编译时才能运行。需要 `120a`/NVFP4 专家或 FP8 张量核心路由的工件 —— Qwen3.6-35B-A3B NVFP4 行、Edge0 NVFP4 潜在专家、Inkling 2 NVFP4 库 —— 在此**无法运行**；请使用同一模型的其他权重变体（groupwise-int、Q3_K / IQ4_NL、MXFP8，或专家置于主机内存）。表中其余条目要么是 Volta 路由，要么是不需要非 Volta 张量核心的主机/磁盘放置。

### Ternary Bonsai 2 27B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-v3) | 8.87 | 三值，2.125 bits | ✓ | MTP<br>DFlash2<br>Proposal head | Bonsai 训练的 MTP 头与 DFlash2 adapter |

### Ternary Bonsai 2.5 27B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) | 6.17 | 三值 PTQ1_0，1.75 bits | ✓ | MTP<br>Proposal head | PrismML 的 MTP 头；最长窗口 |
| [PQ2_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3) | 7.37 | 三值，2.125 bits | ✓ | MTP<br>Proposal head | PrismML 的 MTP 头；更快的 prompt |

### Qwen3.8-27B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | 13.99 | GGUF blocks，3.5 bits | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | ISTA-DASLab 的 GGUF blocks 逐字节，配 Q6_K MTP 头 |
| [官方](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 官方工件，参考表所用 |
| [Abliterated](https://huggingface.co/WaveCut/Huihui-Qwen3.8-27B-abliterated-NInfer-v3) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 官方配方 |
| [无审查，HauhauCS Aggressive](https://huggingface.co/WaveCut/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-DFlash2-NInfer-v3) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 该调优的 MTP 头 |
| [MXFP8-CRACK](https://huggingface.co/WaveCut/Qwen3.8-27B-MXFP8-CRACK-NInfer-v3) | 16.96 | groupwise-int | ✓ | MTP<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 不含捆绑的 DFlash2 adapter |
| [DSpine Drafter（腾讯）](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 2.27 | Q8 层与 BF16 代码桥 | — | — | drafter 工件，用 `--spec dspine --draft-model` 与任一 Qwen3.8-27B 工件并列加载 |

### Looped Qwen3.8-27B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Loop adapter v3.1.2](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3) | 0.23 | FP32，如发布 | — | — | 一个 overlay：`--loop-adapter` 把它附加到上面的官方、GSQ-RCO IQ3_S、Ternary Bonsai 2 或 2.5 工件；与官方工件合用时，在发布协议与评分器下按四个种子在 AIME 2025 上平均 24.75/30，对比发布 vLLM 插件在 BF16 权重上的 23.75（基座模型 21.75） |

v3.1 loop adapter 对层 24-39 运行三遍，最后一遍带 LoopCD-Hidden；基座工件保留自己的 drafters，不加 `--loop-adapter` 时照常运行（[looped Qwen3.8-27B](docs/looped-qwen.md)）。

### Qwen3.6-35B-A3B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [NVFP4](https://huggingface.co/WaveCut/Qwen3.6-35B-A3B-NVFP4-NInfer-v3) | 21.04 | NVFP4 专家，Q8 投影 | ✓ | MTP<br>DFlash2<br>Proposal head | RedHatAI 的 NVFP4 专家逐代码、incoai 的 DFlash2 drafter；**仅 `sm_120a` GPU**（本分支不编译，无法运行） |

### Qwen3.8-Flash-Next

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Coder GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-v3) | 30.76 | GGUF blocks | ✓ | MTP<br>DFlash2 | 专家剪枝编码构建，每层 256 专家；共享 Q8_0 MTP、incoai 的 Q4_0 DFlash2 drafter；需要 n-gram 表（[IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) 或 [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)） |
| [GSQ-RCO Q2_0](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-NInfer-v3) | 38.23 | GGUF blocks：ISTA-DASLab 的 GSQ-RCO 2.4 bits | ✓ | MTP<br>DFlash2 | 共享 Q8_0 MTP、incoai 的 Q4_0 DFlash2 drafter；需要 n-gram 表（[IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) 或 [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)） |
| [UD-IQ2_XS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-v3) | 47.43 | GGUF blocks：Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | 共享 Q8_0 MTP、incoai 的 Q4_0 DFlash2 drafter；需要 n-gram 表（[IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) 或 [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)） |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-NInfer-v3) | 54.24 | GGUF blocks：ISTA-DASLab 的 GSQ-RCO 3.5 bits | ✓ | MTP<br>DFlash2 | 共享 Q8_0 MTP、incoai 的 Q4_0 DFlash2 drafter；需要 n-gram 表（[IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) 或 [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)） |
| [UD-IQ3_XXS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-v3) | 54.66 | GGUF blocks：Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | 共享 Q8_0 MTP、incoai 的 Q4_0 DFlash2 drafter；需要 n-gram 表（[IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) 或 [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)） |

### Looped Qwen3.8-Flash-Next

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Loop adapter](https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3) | 0.26 | FP32，如发布 | — | — | 一个 overlay：`--loop-adapter` 把它附加到上面的 Q2_0、IQ3_S、UD-IQ2_XS 或 UD-IQ3_XXS 工件；Coder IQ1_M 构建（每层 256 专家）拒绝它 |

合并的 loop adapter（`ckpt_final`）对层 16-31 运行两遍；基座工件保留其 drafters，不加 `--loop-adapter` 时照常运行（[Looped Qwen3.8-Flash-Next](docs/looped-qwen.md#looped-qwen38-flash-next)）。

### Qwen4-35B-A3B

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-v3) | 10.10 | GGUF blocks，IQ1_S 至 IQ2_XS 专家 | ✓ | MTP | Unsloth 的 UD-IQ1_S GGUF 逐字节，其 Q4_K hyper-connection 矩阵为 Q8_0；需要 n-gram 表（[IQ4_NL 或 Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)） |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3) | 20.15 | GGUF blocks，IQ4_XS 与 Q4_K 专家 | ✓ | MTP | Unsloth 的 UD-IQ4_XS GGUF 逐字节，其 Q6_K 与 Q5_K hyper-connection 矩阵为 Q8_0；需要 n-gram 表（[IQ4_NL 或 Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)） |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3) | 23.11 | GGUF blocks，IQ4_XS 至 Q6_K 专家 | ✓ | MTP | Unsloth 的 UD-Q4_K_M GGUF 逐字节，其 MTP 块的 Q5_K hyper-connection 矩阵为 Q8_0；需要 n-gram 表（[IQ4_NL 或 Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)） |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-v3) | 36.67 | GGUF Q8_0 blocks | ✓ | MTP | Unsloth 的 Q8_0 GGUF 逐字节；需要 n-gram 表（[Q8_0 或 IQ4_NL](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)） |

### Edge0

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Edge0-120B q3k](https://huggingface.co/WaveCut/Edge0-120B-q3k-NInfer-v3) | 34.60 | Q3_K/IQ4_NL 潜在专家，Q4_0 编解码器 | ✓ | MTP | Edge0 发布逐字节，基座模型视觉塔；全部专家在一块 48 GB 卡上；需要 n-gram 表（[FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) 或 [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)） |
| [Edge0-145B q3k](https://huggingface.co/WaveCut/Edge0-145B-q3k-NInfer-v3) | 47.43 | Q3_K/IQ4_NL 潜在专家，Q8_0 编解码器 | ✓ | MTP | Edge0 发布逐字节，基座模型视觉塔；专家在主机内存或磁盘上，一块 48 GB 卡；需要 n-gram 表（[FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) 或 [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)） |
| [Edge0-120B NVFP4](https://huggingface.co/WaveCut/Edge0-120B-NVFP4-NInfer-v3) | 39.58 | NVFP4 潜在专家，Q4_0 编解码器 | ✓ | MTP | Edge0 发布逐字节，基座模型视觉塔；全部专家在一块 48 GB 卡上；**NVFP4 路由本分支不编译，无法运行**；需要 n-gram 表（[FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) 或 [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)） |
| [Edge0-145B NVFP4](https://huggingface.co/WaveCut/Edge0-145B-NVFP4-NInfer-v3) | 54.41 | NVFP4 潜在专家，Q8_0 编解码器 | ✓ | MTP | Edge0 发布逐字节，基座模型视觉塔；专家在主机内存或磁盘上，一块 48 GB 卡；**NVFP4 路由本分支不编译，无法运行**；需要 n-gram 表（[FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) 或 [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)） |

### Gemma 4

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Gemma 4 31B it heretic i1-IQ4_XS](https://huggingface.co/WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-v3) | 18.89 | GGUF IQ4_XS blocks | — | DFlash<br>DSpark | coder3101 的 heretic（无审查）调优，mradermacher 的 imatrix GGUF 逐字节；manateelazycat 为该调优的 DFlash drafter、Hikari07jp 为原版 31B 的 DSpark drafter |
| [Gemma 4 26B-A4B it QAT](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3) | 14.75 | GGUF Q4_0 blocks | ✓ | MTP | Google 的 QAT GGUF 逐字节；MTP 是 Google 的 QAT assistant |
| [Gemma 4 31B it QAT](https://huggingface.co/WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3) | 17.77 | GGUF Q4_0 blocks | ✓ | MTP | Google 的 QAT GGUF 逐字节，dense 模型；MTP 是其 QAT assistant |

### Flint

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Flint UD-Q4_K_XL](https://huggingface.co/WaveCut/Flint-UD-Q4_K_XL-NInfer-v3) | 23.38 | GGUF blocks，Q8_0 至 IQ3_S | — | — | Unsloth 的 UD-Q4_K_XL GGUF 逐字节；按上下文查找起草 |

### DeepSeek-V4.1-Flash

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3) | 117.18 | GGUF blocks，IQ1_S 至 IQ2_S 专家 | ✓ | DSpark | ISTA-DASLab 的 GGUF 逐字节；专家在主机内存或磁盘上；视觉塔（图像）；DSpark drafter（`--spec dspark`）或上下文查找；需要 [Engram 表](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) |
| [GSQ-RCO Coder IQ2_XXS](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3) | 71.85 | GGUF blocks，IQ1_M 至 IQ2_XS 专家 | ✓ | DSpark | ISTA-DASLab 的专家剪枝编码构建逐字节，每块 384 专家中的 192；其余同 IQ1_M 工件；需要 [Engram 表](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) |

### Looped DeepSeek-V4.1-Flash

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Loop adapters](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3) | 各 0.13 | FP32，如发布 | — | — | 两个 overlay，检查点 `r5a-000300` 与 `r5a-000250`：`--loop-adapter` 把任一附加到上面的 IQ1_M 或 Coder IQ2_XXS 工件 |

任一检查点对块 24-35 运行两遍，`r5a-000250` 带 LoopCD 0.3；基座工件保留其 drafter 与视觉塔，不加 `--loop-adapter` 时照常运行（[Looped DeepSeek-V4.1](docs/looped-qwen.md#looped-deepseek-v41)）。

### Inkling 2 Mini

| 模型 | 大小 GiB | 权重 | 视觉 | Drafting | 备注 |
|---|---:|---|:-:|---|---|
| [Inkling 2 Mini UD-IQ1_M](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-v3) | 8.87 | GGUF blocks，IQ1_S 至 IQ2_S [gate; up]，Q2_0 down 库 | ✓ | DSpark<br>DFlash2 | Unsloth 的 UD-IQ1_M GGUF 逐字节；其余同 UD-IQ4_XS |
| [Inkling 2 Mini GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ2_S-NInfer-v3) | 9.75 | GGUF blocks，IQ1_S 至 IQ2_S [gate; up]，Q2_0 与 IQ4_NL down 库；BF16 token 表与相对投影 | ✓ | DSpark<br>DFlash2 | ISTA-DASLab 的 GSQ-RCO IQ2_S GGUF 逐字节；其余同 UD-IQ4_XS |
| [Inkling 2 Mini UD-Q2_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-v3) | 10.07 | GGUF blocks，IQ1_S 至 IQ2_S [gate; up]，Q2_0 与 NVFP4 down 库 | ✓ | DSpark<br>DFlash2 | Unsloth 的 UD-Q2_K_XL GGUF 逐字节，其一个 MXFP4 库以 Q8_0 同值存放；其余同 UD-IQ4_XS（**含 NVFP4 down 库，本分支不编译**） |
| [Inkling 2 Mini GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ3_S-NInfer-v3) | 12.03 | GGUF blocks，IQ1_S 至 IQ3_S [gate; up]，IQ4_NL 与 Q2_0 down 库；BF16 token 表与相对投影 | ✓ | DSpark<br>DFlash2 | ISTA-DASLab 的 GSQ-RCO IQ3_S GGUF 逐字节；其余同 UD-IQ4_XS |
| [Inkling 2 Mini APEX-I MiniPlus V2.1](https://huggingface.co/WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-v3) | 13.48 | GGUF blocks，IQ3_XXS 与 IQ3_S 专家 | ✓ | DSpark<br>DFlash2 | IsValorum 的 APEX-I MiniPlus GGUF 逐字节，配其 Q8_0 视觉塔；Unsloth 的 DSpark drafter；其余同 UD-IQ4_XS |
| [Inkling 2 Mini UD-Q3_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-v3) | 14.09 | GGUF blocks，NVFP4 与 IQ3 专家 | ✓ | DSpark<br>DFlash2 | Unsloth 的 UD-Q3_K_XL GGUF 逐字节；其余同 UD-IQ4_XS（**含 NVFP4 专家，本分支不编译**） |
| [Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3) | 16.05 | GGUF blocks，24 层中 20 层为 NVFP4 专家 | ✓ | DSpark<br>DFlash2 | Unsloth 的 UD-IQ4_XS GGUF 逐字节；Q8_0 视觉塔（图像）；DSpark drafter（默认单请求）、incoai 的 DFlash2 drafter（`--spec dflash2`）或上下文查找（**NVFP4 专家库本分支不编译**） |
| [Tess-4.5-26B-A3B NVFP4](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-NVFP4-NInfer-v3) | 17.69 | GGUF blocks，24 层中 20 层为 NVFP4 专家 | ✓ | DSpark<br>DFlash2 | Migel Tissera 的 [agentic-coding 微调](docs/inkling2.md#tess-45)（基于 Inkling 2 Mini），作者 NVFP4 GGUF 逐字节；Q8_0 视觉塔；IQ4_NL DSpark drafter（**NVFP4 专家本分支不编译**） |
| [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3) | 19.07 | BF16 注意力、头与 token 表；层 20-23 为 MXFP8 专家，其余 20 层为 NVFP4 | ✓ | DSpark<br>DFlash2 | Unsloth 的 UD-Q8_K_XL GGUF 逐字节，除层 20-23 的 BF16 专家以 MXFP8 同值存放；需 24 GB 卡或主机专家；其余同 UD-IQ4_XS（**NVFP4 专家本分支不编译**） |

腾讯为 Qwen3.8-27B 提供的 [DSpine drafter](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3)（2.27 GiB，Q8 层与 BF16 代码桥）是一个独立工件，用 `--spec dspine --draft-model` 与任一 Qwen3.8-27B 工件并列加载。

### N-gram 表

模型按其转换时所用的表以摘要（digest）命名；用 `--ngram-table` 传入该表。

每个 Qwen3.8-Flash-Next 与 Edge0 模型读取这两个表之一。引擎接受该模型形状的任何表、任何行格式（[同形状的另一表](docs/qwen3-8-flash-next.md#another-table-of-the-same-shape)）。Perplexity：WikiText 前 40 KB，INT8 KV，一块 A40。

| 表 | 大小 GiB | 行 | 热行 profile | 命名者 | Perplexity：Flash-Next Q2_0 · Edge0-120B-q3k |
|---|---:|---|:-:|---|---|
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) | 26.92 | IQ4_NL blocks，每行 90 字节：GSQ-RCO 与 Unsloth 发布的表逐字节 | ✓ | Flash-Next 构建、Coder | 2.542153 · 5.017691 |
| [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) | 48.38 | FP8 E4M3 代码与 FP16 缩放，每行 162 字节：Edge0 的 `ple-fp8.gguf` 代码逐字节，其单一缩放在每行 | ✓ | Edge0 构建 | 2.531971 · 4.964565 |

Qwen4-35B-A3B 模型读取它的两个表之一，每行 128 个值；Flash-Next 与 Edge0 的表不适配。Perplexity：WikiText 前 40 KB，BF16 KV，一块 RTX A6000。

| 表 | 大小 GiB | 行 | 热行 profile | 命名者 | Perplexity：UD-Q4_K_M · Q8_0 |
|---|---:|---|:-:|---|---|
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3) | 10.73 | IQ4_NL blocks，每行 72 字节：Unsloth UD-IQ1_S 至 UD-Q4_K_XL 的表分片逐字节 | — | UD-IQ1_S、UD-IQ4_XS、UD-Q4_K_M | 6.586407 · 6.560306 |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3) | 20.27 | Q8_0 blocks，每行 136 字节：Unsloth Q8_0 与 UD-Q6_K 至 UD-Q8_K_XL 的表分片逐字节 | — | Q8_0 | 6.582979 · 6.565311 |

DeepSeek-V4.1-Flash 模型读取 Engram 表，即发布的 IQ4_NL 行配热行 profile（`--ngram-residency ram-hot`）。

| 表 | 大小 GiB | 行 | 热行 profile | 命名者 |
|---|---:|---|:-:|---|
| [Engram](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) | 103.32 | IQ4_NL blocks：发布的行 | ✓ | GSQ-RCO IQ1_M、Coder IQ2_XXS |

官方 NInfer 工件（Qwen3.6-27B、Qwen3.6-35B-A3B 与 Qwen3.8-27B，`groupwise-int` 与 `nvfp4`）也可加载；[文档地图](docs/README.md#model-artifacts)链接了它们。权重转换展示了 [Bonsai](docs/weight-conversion.md#ternary-bonsai-2-and-25-27b) 与 [GSQ-RCO](docs/weight-conversion.md#a-mixed-precision-qwen38-27b-gguf) 工件如何构建。
## 性能

**本分支已在 V100 主机上实测**：两块 Tesla V100-SXM2-16GB，对照同一引擎的生产 `ninfer-all` 镜像，使用相同的工件、选项与负载，两臂各自进行设备 profile 标定，并都解析到同一路由目录。两臂运行相同的门禁，本分支与生产镜像的差异落在生产臂自身的重复散布之内——是持平，不是提速。继承自上游、在其他 GPU 上测得的数字列在后面，并已如此标注；按照基座引擎自己的教训（继承的路由表在重新实测的硬件上偏差 12–41%），本分支尚未在 `sm_70` 上重新实测的每一条路由都视为假设而非结果。

| 测量 | 生产 `ninfer-all` | 本分支 | 已发布镜像 |
|---|---|---|---|
| 解码，8 个并发请求（tok/s） | 270.7 / 283.9 / 283.7 | 269.2 / 285.3 / 284.1 | 270.3 / 286.2 / 285.9 |
| 解码，4 个并发请求（tok/s） | 242.4 / 244.1 | 239.3 / 242.1 | 244.1 / 238.3 |
| 解码，单请求（tok/s） | 117.5 / 121.2 | 119.3 / 116.4 | 120.8 / 120.3 |
| 冷 prefill，128K prompt（tok/s） | 4.01k / 4.04k | 4.01k / 4.04k | 4.03k / 4.06k |
| 首 token 时间，128K 冷 prefill（ms） | 31.8 / 31.5 | 31.8 / 31.5 | 31.6 / 31.3 |
| 服务器门禁（math、capital、follow） | 3 / 3 | 3 / 3 | 3 / 3 |
| 该轮内的重启次数 | 0 | 0 | 0 |

每个单元格列出一轮中的各次重复。负载是 `Qwen4-35B-A3B-UD-IQ4_XS` 在两块卡上以两个 pipeline 阶段运行，`int8` KV 缓存，MTP 草稿，127K-token prompt 且前缀缓存为空；条件与注意事项见[报告](reports/2026-12-21-v100-ab-vs-production.md)。

唯一适用于本分支架构的数字是上游在 Tesla V100-SXM2-16GB 上的实测，已在[支持的 GPU](#支持的-gpu)中重复：Gemma 4 26B-A4B Q4_0 上下文 61,440 tokens，以及 Qwen3.8-27B GSQ-RCO IQ3_S 241,664 tokens。本分支将在其 `sm_70` 构建上重新验证。

*点击各节展开。*

<details>
<summary><b>引擎能做什么（上游实测，RTX 卡而非 V100）</b></summary>

继承自 NInfer-all；各为单卡、greedy、单请求，除非某行另有说明。这些是在其他架构上的上游实测，不是本分支 `sm_70` 构建的结果。

- **Ternary Bonsai 2 27B** 在 RTX 5090 上配 DFlash2 解码最高 397 tok/s，并在 978,944-token 窗口中找全三个植入码（2026 年 9 月）。
- **Ternary Bonsai 2.5 27B** 解码最高 349 tok/s，并在 1,048,576 tokens 处找全所有码（2026 年 11 月）；两种三值形式在 RTX PRO 6000、5090 与 4090 上都比 PrismML 自己的 llama.cpp 分支解码更快。
- **Qwen3.8-27B** 在 RTX 5090 上持有 872,448 tokens 上下文，解码最高 237 tok/s。
- **Qwen3.8-Flash-Next** 全部专家在一块 RTX PRO 6000 上解码 138 tok/s；专家在主机内存的一块 RTX 5090 上 96 tok/s。
- **DeepSeek-V4.1-Flash** 在一块 RTX 5090 上、106.7 GiB 专家置于主机内存时解码 52 tok/s。
- **Inkling 2 Mini** 在 RTX 5090 上解码 182 tok/s，为 llama.cpp 速率的 1.4–2.8 倍（25 张卡上），专家置于主机内存时也能在 8 GB 卡上运行。

完整的逐卡表格（含条件与基线）见[性能页](docs/performance.md)。本分支的 V100 实测报告将存放于 [reports/](reports/) 目录。

</details>

## 功能特性

以下能力描述继承自 NInfer-all，且全部保留在本分支源码中。凡是引用测量的条目，都是上游在 RTX 或 TITAN 卡上测得，并标注了该卡；本分支的 `sm_70` 数字待完成。需要非 Volta 架构的路由已标注。

*点击各节展开。*

<details>
<summary><b>模型与权重格式</b> —— Qwen3.5 家族、GGUF block 格式、Ternary Bonsai 2 与 2.5、loop adapter、Flash-Next、Gemma 4、Flint、DeepSeek-V4.1-Flash、Inkling 2 Mini</summary>

- **Qwen3.5 家族。** dense 与 MoE（`Qwen3_5ForCausalLM`、`Qwen3_5MoeForCausalLM`），带 MTP、DFlash（35B-A3B）与 DFlash2（Qwen3.8-27B、35B-A3B）drafter、面向图像与视频的 Vision，以及 `groupwise-int`、FP8、NVFP4 与三值权重。原生 MoE 路由专家可驻留锁页主机内存或工件文件，以整层 GPU bank 载入并可选设备缓存（[专家驻留](docs/maintainer/qwen3_5-model.md#routed-expert-residency)）。NVFP4 专家库经 W4A4 prefill，需要 `120a` 构建——**本 Volta 分支不编译**，因此 NVFP4 专家工件（Qwen3.6-35B-A3B NVFP4、Edge0 NVFP4 潜在专家、Inkling 2 NVFP4 库）在此无法运行；同一模型的其他权重变体——`groupwise-int`、Q3_K / IQ4_NL、MXFP8 或主机内存专家——可以。
- **GGUF block 格式。** 逐张量选择 ggml 类型的发布（如 ISTA-DASLab 的 GSQ-RCO）无需重量化即可转换，并就地乘以其 block。3.5-bit Qwen3.8-27B IQ3_S 发布以 10.95 GiB 权重替代 15.9，WikiText-2 困惑度 7.071（官方工件 7.286），在 RTX 3090 上解码 59.9 tok/s，对比官方工件的 40.3（[GGUF block 格式](docs/gguf.md)）。
- **Ternary Bonsai 2 27B。** PrismML 的[三值 Qwen3.8-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)以 `t2_g128_fp16` 权重运行：每权重 2.125 bit，无舍入导入，Hadamard 旋转融合进 norm 与 gate，投影用整型激活。`bonsai2_27b_ternary` 配方加入 ProCreations 的 MTP 头与 DFlash2 adapter，以及一个精确 proposal 头。
- **Ternary Bonsai 2.5 27B。** PrismML 的[第二个三值发布](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)两种形式：PQ2_0 为 `t2_g128_fp16`，PTQ1_0（每权重 1.75 bit）为其自己的 28 字节 block，由专属内核就地乘。两个工件都带 PrismML MTP 头（Q4_0 block）、发布的 Vision 塔与精确 proposal 头（[测量](docs/performance/bonsai-2-5-2026-11.md)）。
- **Loop adapter。** Jason Titus 的 [Looped Qwen3.8-27B](docs/looped-qwen.md) adapter 对任意同几何的 Qwen3.8-27B 工件（官方、GSQ-RCO IQ3_S、Ternary Bonsai 2 与 2.5）让核心层 24-39 每 token 运行三遍，末遍带低秩更新与 LoopCD-Hidden。`--loop-adapter` 把发布的 adapter（独立 overlay 文件）附加到任一工件。每遍保留自己的 key、value 与状态；上下文缓存、CUDA Graph、每个 drafter、pipeline stage 与张量并行都按 visit 运行；`--loop-passes`、`--loop-cd-omega`、`--loop-cd-ref` 在启动时改变深度与 LoopCD。他的 [Looped Qwen3.8-Flash-Next](docs/looped-qwen.md#looped-qwen38-flash-next) adapter 以同样方式让 Flash-Next 的层 16-31 每 token 运行两遍（router 与共享专家也更新），专家可在 GPU、主机内存或磁盘上；他的 [Looped DeepSeek-V4.1-Flash](docs/looped-qwen.md#looped-deepseek-v41) adapter 让 DeepSeek-V4.1-Flash 的块 24-35 运行两遍，每遍重新进入其四条 hyper-connection 流。
- **Qwen3.8-Flash-Next。** 来自 GSQ-RCO GGUF 发布的 125B 参数 MoE（512 专家、约 6B 激活），专家可在 GPU 上、在带 GPU 缓存的锁页主机内存中（`--expert-residency host`）或在读入 GPU 缓存的工件文件中（`--expert-residency disk`，RAM 低于 1 GB）。最多八个请求，带前缀复用、结构化输出、图像与视频、MTP 起草。两块 RTX 5090 上 Q2_0 发布在 AIME 2025 得 93.3%、GPQA-Diamond 86.4%（[Qwen3.8-Flash-Next](docs/qwen3-8-flash-next.md)）。
- **Gemma 4 26B-A4B。** Google 的 QAT Q4_0 GGUF 发布，逐 block 导入（13.4 GiB），或其混合格式 GGUF：滑窗与全注意力 block（后者只缓存 value）、128 个路由专家旁的 dense MLP、每种 `--kv-dtype` 格式、最多八个并发请求（经主机内存的前缀复用与共享系统提示）、工具调用与结构化输出、经发布 Vision 塔的图像与视频（GPU 上、锁页内存流式或 CPU 线程）、Google 的多 token 预测 assistant 用于投机解码。RTX 3090 上 10,000-token prompt prefill 6,045 tok/s、解码 215 tok/s、10,000 tokens 后 190 tok/s，对比 llama.cpp 在同一 GGUF 上的 4,697、169、152；每轮两个 draft 时对话式回答解码 291 tok/s 而非 209（[Gemma 4](docs/gemma4.md)）。
- **Gemma 4 31B。** 来自 Google QAT Q4_0 GGUF 的 dense 模型（GPU 上 16.4 GiB），带其 QAT assistant 与 Vision 塔，一块 24 GB 卡：RTX 3090 上持有 101,376 tokens 的 F16 上下文，plain 解码 42 tok/s，每轮两个 draft 时 95–110 tok/s（[Gemma 4 31B](docs/gemma4.md#gemma-4-31b)）。
- **Flint。** Recursive 的 39.8B 编码 MoE（2.5B 激活），来自 llama.cpp GGUF（如 Unsloth 的 UD-Q4_K_XL），逐 block 导入（23.4 GiB）：带学习 sink 的滑窗与无位置全注意力 block、256 个路由专家旁共享专家、最多八个并发请求（经主机内存前缀复用）、模型自身的 reasoning、GLM-4.7 工具调用、结构化输出、类型化决策、上下文查找起草，专家可在 GPU、锁页主机内存或工件文件中。RTX 5090 上 10,000-token prompt prefill 14,656 tok/s、解码 348 tok/s、10,000 tokens 后 315，对比 llama.cpp 的 8,679、223、209；RTX 3090 上专家在主机内存时 5,755、161、140，对比 llama.cpp 四块专家在 CPU 上的 2,553、80、77（[Flint](docs/flint.md)）。
- **DeepSeek-V4.1-Flash。** 来自 ISTA-DASLab GSQ-RCO IQ1_M GGUF 的 DeepSeek 40 块 MoE（384 路由专家、每 token 6 个），逐 block 导入，带其 Engram 表：四流 hyper-connection、128 位置窗口上的潜注意力与索引器选择的压缩潜变量（发布的 FP8/FP4 舍入）、从表文件或 RAM 读取的 Engram 行、最多八个并发请求（经主机内存前缀复用）、reasoning、DSML 工具调用、结构化输出、类型化决策、经发布 Vision 塔的图像、发布的 DSpark drafter 与上下文查找起草。其 106.7 GiB 路由专家驻留锁页主机内存或工件文件，读入有界缓冲而非映射，CPU 线程计算每次解码调用缺失的主机专家份额。Prompt 按最长 16,384 tokens 的 span 逐块运行，每块的专家每个 span 只过一次总线。一块 RTX 4090、专家在主机内存时解码 31.4–38.9 tok/s、8,086 tokens prefill 938 tok/s；同一主机上 Strata 0.2.6 解码 34–40 tok/s、prefill 635–690（[DeepSeek-V4.1-Flash](docs/deepseek-v41.md)）。
- **Inkling 2 Mini。** Thinking Machines 的 looped 26.4B MoE（每 token 3.4B 激活），引擎的第一个 looped transformer，来自 Unsloth 的 UD-IQ4_XS GGUF（15.4 GiB）、其 UD-IQ1_M 至 UD-Q3_K_XL（8.2–13.4 GiB）、其 UD-Q8_K_XL（18.5 GiB）、IsValorum 的 APEX-I MiniPlus（12.8 GiB）或 ISTA-DASLab 的 GSQ-RCO IQ2_S 与 IQ3_S（8.4 与 10.6 GiB），逐 block 导入：24 个存储层作为 48 个 visit 运行，12 个核心层带遍间消息运行三遍，带学习距离表与 sink 的滑窗与全注意力、对更早层状态的深度注意力、128 个路由专家、最多八个并发请求（经主机内存前缀复用）、模型自身的 reasoning 与工具调用块、结构化输出、类型化决策、经发布 Vision 塔的图像、发布的 DSpark drafter、incoai 的 DFlash2 drafter（`--spec dflash2`）与上下文查找起草，专家可在 GPU、锁页主机内存或工件文件中。RTX 3090 上 10,000-token prompt prefill 2,031 tok/s、解码 111.4 tok/s、10,000 tokens 后 95.9，对比 llama.cpp 的 1,228、58.6、55.9；DSpark 贪心答案解码快 1.14–1.41 倍（[Inkling 2 Mini](docs/inkling2.md)）。
- **主机与磁盘专家的 CPU 份额。** 当 Flash-Next、Gemma 4、Flint、Inkling 2 或原生 Qwen3.5/3.6 MoE 专家不在 GPU 上，或 DeepSeek-V4.1-Flash 专家在主机内存时，CPU 线程在 GPU 拷贝其余部分的同时从主机内存计算每次解码调用缓存缺失的一个份额，与 GPU 乘积逐位相等（`--expert-dma-share auto`）。线程池默认取 `min(物理核, 可用 CPU / 2)`，可用 CPU 是受容器 CPU 配额限制的亲和掩码（30-CPU 配额上 15 线程）；`--expert-cpu-threads N` 设置其他数量（[常用选项](docs/cli.md#common-options)）。

</details>

<details>
<summary><b>投机解码</b> —— MTP、DFlash、DFlash2、DSpark、DSpine、n-gram 复制与上下文查找</summary>

- MTP、DFlash 与 DFlash2，1 至 15 个 draft；工件存有一个 proposal 头时默认由其起草。MTP 与 DFlash 下，采样请求只在 draft 等于模型自身的带键抽取时保留 draft，因此每个发出的 token 都是模型的样本；DFlash2 用拒绝采样验证其提议分布。
- Gemma 4 用 Google 的多 token 预测 assistant 起草（`--spec mtp`，1 至 7 个 draft），四个读取模型自身 KV 缓存的块；其验证行与 plain 解码行逐位相等，因此输出就是 plain 解码的输出。
- DeepSeek-V4.1-Flash 用发布的 DSpark drafter 起草（`--spec dspark`，1 至 5 个 draft，置信度保持时保留）：三个读取骨干最后三块流的块。其验证行与 plain 解码行逐位相等。在发布工件所载的 beamster STQ 编码中（卡上 3.58 GiB），RTX PRO 6000 上解码快 1.28–2.07 倍；RTX 4090 上（它缩小其专家缓存）代码与 reasoning 解码快 1.19 与 1.21 倍，其他请求 0.85–1.02 倍。
- Inkling 2 Mini 用发布的 DSpark drafter 起草（`--spec dspark`，1 至 7 个 draft）：目标抽取状态上的三个非因果块与修正目标头 logits 的循环头；不带 `--spec` 时，Engine 每次服务一个请求期间起草，每轮 3 个 draft 按其存活自适应，输出是 plain 解码的。RTX 3090 上贪心答案解码快 1.14–1.41 倍、采样答案 0.99–1.24 倍；两块 RTX 3090 加 `--tensor-parallel`（此时也默认起草）1.33–1.70 与 1.18 倍。
- DSpine drafter 是独立工件（`--spec dspine --draft-model PATH`）：Qwen3.5 核心模型与 Qwen3.8-Flash-Next 上 1 至 15 个 draft，Gemma 4、Flint、DeepSeek-V4.1 与 Inkling 2 上 1 至 7 个。腾讯为 Qwen3.8-27B 转换的 drafter 在 RTX 5090 上代码答案解码快 3.08 倍、散文答案 1.86 倍（DFlash2 达 3.29 与 2.05；[测量](docs/performance.md#dspine-on-qwen38-27b)）。
- 无 drafter 的 Flint、不带 `--spec` 的 DeepSeek-V4.1-Flash 与 Inkling 2 按上下文查找起草（`--lookup-ngram N`，1 至 7 个 draft）：接在最后 N 个 token 之前出现处的内容（序列已在复制时的那个，否则最新的），一遍解码行验证。
- `--adaptive-mtp` 按实测 draft 存活与轮开销选择每轮宽度：MTP 轮，以及 Qwen3.5 核心模型上的 DFlash、DFlash2 或 DSpine 轮（`--draft-tokens` 或其一半）。
- 神经 drafter 旁的 n-gram 复制起草（`--spec` 时开启）验证从更早 prompt、工具结果或输出文本复制的最多 15 个 token（[ngram 复制提议](docs/ngram.md)）。

</details>

<details>
<summary><b>上下文与内存</b> —— 十种 KV 格式、最高 1,048,576 tokens、带磁盘层的上下文缓存</summary>

- 十种 KV 格式，从 `bf16` 到每 token 与 KV 头 216 字节的 `rk2v4-e8`；`rk8v4` 是全能选择，`rk4v4` 在 24 GB 卡上容纳 Qwen3.8-27B 原生的 262,144-token 窗口，`bf16p` 以 784 字节而非 1,024 保留 BF16 的位（[上下文与内存](docs/cli.md#context-and-memory)）。
- 最高 1,048,576 tokens 上下文，原生窗口的四倍，plain RoPE 或 YaRN（`--rope-yarn`，用于 Qwen3.5、Qwen3.8-Flash-Next 与 Gemma 4；Flint 的全注意力块与 Inkling 2 的注意力无旋转，DeepSeek-V4.1 的压缩块带发布自身的 YaRN，因此它们都不接受缩放）。
- 默认混合前缀缓存，在设备与锁页主机内存中跨请求共享内容寻址 KV 块与稀疏状态快照；或检查点目录（`--use-original-prefix-caching`），带可选的跨重启磁盘层（`--disk-kv-path`、`--disk-kv-restore`）与端点、分支锚点，让被编辑或重新生成的轮次从对话中断处继续。Gemma 4、Flint、DeepSeek-V4.1、Inkling 2 与 Flash-Next 把状态镜像保存在锁页主机内存，带自己的磁盘层、前缀缓存文件与会话槽（[服务](docs/serving.md#context-cache-of-the-other-families)）。
- 换取上下文的精度权衡：`--embedding-q4`、`--lm-head-q6`、`--gdn-state-fp16`（[质量权衡](docs/maintainer/quality-trade-experiments.md)）。
- 保留在映射主机内存中的 token embedding，把其 VRAM 释放给上下文而不改变输出：对 Linux 上 KV 池取空闲内存且无起草或超过八个请求运行的 Qwen3.5 家族模型是服务器默认（`--embedding-residency auto`），或显式 `host`，也适用于 Qwen3.8-Flash-Next 家族。

</details>

<details>
<summary><b>服务</b> —— OpenAI、Anthropic 与 llama.cpp API、类型化决策、模型挂起、一个服务器后多个模型</summary>

- OpenAI Responses 与 Chat Completions、Anthropic Messages、llama.cpp 的 `/completion`、`/tokenize`、`/detokenize`、`/apply-template`、`/v1/rerank`、`/metrics`、`/slots` 与 `/props`、流式、工具调用、经 xgrammar 的结构化输出（`--structured-output`）、token 对数概率与 prompt graft（[HTTP 服务](docs/serving.md)）。
- **类型化决策。** `/v1/systemone`（TypeSafe 的 System One API，llama.cpp、vLLM 与 Ollama 如彼提供）与 `/v1/decisions`（OpenAI 的 Decisions API）用服务的 chat 模型回答关于一个状态的选项、是/否与评分问题：每问一个 prompt，答案读自首 token 对各标签的精确对数概率，状态预填一次、每个问题作为一次读取的分支在其后运行；最多 200 问、255 个选项、Runoff 的与顺序无关的选择、对话作为状态、数据 URL 的图像与视频（`--vision` 时），以及客户端升级近平局的边界（[类型化决策](docs/serving.md#typed-decisions)）。
- **模型挂起。** `--model-suspend` 让空闲服务器在不退出的情况下交还设备内存并在下一请求（含保留的对话）时重新取回。RTX 3090 上的 Ternary Bonsai 2 27B：7.9 GiB 在 0.33 s 内降至 0.3 GiB，1.1 s 内取回（[模型挂起](docs/serving.md#model-suspend)）。
- **一个服务器后多个模型。** 用 `--models-dir` 或 llama.cpp 风格的 `--models-preset`，`ninfer-serve` 是一个带 llama.cpp 模型 API 的路由器；`--model-suspend` 时模型休眠而非卸载：一块 24 GB RTX 3090 上两个 27B 模型以 1.8 s 换入，而非 11.6 s 冷加载（[多模型](docs/serving.md#several-models-router)）。
- **控制向量与方向 LoRA adapter。** Qwen3.5 核心模型加载 llama.cpp 控制向量与消融工具写出的秩一 LoRA adapter（如 AtomicChat 为 Ternary Bonsai 2 27B 的）；请求经 llama.cpp 的 `lora` 字段设置 adapter 缩放（[LoRA adapter 与控制向量](docs/serving.md#lora-adapters-and-control-vectors)）。
- `GET /stats` 与[监控面板](tools/monitor/README.md)、带轮转的请求日志、llama.cpp 的 WebUI，内置于 Linux 包与 Docker 镜像。
- **内置 Web 监控面板。** `GET /monitor` 提供一个静态页面——实时吞吐、KV 占用、每卡 GPU 状态、请求计数——没有 sidecar；其 Recent requests 与 Model log 卡片来自引擎的请求历史，经两条受 key 保护的路由（[Web 监控面板](docs/server-endpoints.md#web-monitor)）。

</details>

<details>
<summary><b>内核与设备</b> —— 每卡路由 profile、pipeline stage、FP8 与 NVFP4 张量核心路由</summary>

- **设备路由 profile。** 每张卡的实测 profile 为每个操作与宽度选择内核路由：[支持的 GPU](#支持的-gpu)中的卡内置，其他卡在首次启动时实测一次（[设备 profile](docs/device-profiles.md)）。
- **Pipeline stage。** `--devices 0,1,...` 在 Linux 上把层分到最多八块 GPU，每 stage 拥有自己的权重、KV 与状态；只要构建在其上运行各卡，卡可以不同（如 `86` 构建上 RTX 30 与 40 卡；[pipeline stage](docs/maintainer/pipeline-stages.md)）。`--tensor-parallel` 则把每层分到设备上：各持有 GDN 头、带缓存的注意力 KV 头、dense FFN 行或任意权重格式的 MoE 专家的份额（按卡定尺寸），每 token 只读这些（[张量并行](docs/maintainer/pipeline-stages.md#tensor-parallelism)）；Qwen3.8-Flash-Next 分其 GDN key 头、注意力 KV 头与路由专家。Gemma 4、Flint、DeepSeek-V4.1-Flash 与 Inkling 2 只按此分其路由专家。
- 每种 `120a` 构建上的 FP8 A8 与 NVFP4 W4A4 张量核心路由、NVFP4 KV 缓存的 FP4 张量核心 prompt 内核、Blackwell 上的 programmatic dependent launches——**这些都不在本 Volta 分支编译**；Volta 运行自己的 QPN NVFP4 A16 GEMM 家族与仿真 warp 原语。

</details>

## V100 开源项目集成

ninfer-volta 是 ninfer-all 的 Volta 专用分支，其标志性工作是集成 GitHub 上发布的 V100 优化。本节逐一列出本分支集成或采纳其代码或技术的每个 GitHub 项目、它贡献了什么，以及其集成状态。移植的代码保留其源项目的许可与声明。本分支自己的研究记录——每个候选技术的来源、其 TP2 判定、冲突解决策略与诚实的未决问题——见 [`docs/maintainer/volta-integration-research.md`](docs/maintainer/volta-integration-research.md)；对 V100 项目池（47 个项目，带验证等级）的更广泛调查见 [tuxKOH/ninfer-v100xN 的 `docs/v100-decode-survey.md`](https://github.com/tuxKOH/ninfer-v100xN/blob/master/docs/v100-decode-survey.md)。

**集成状态。** 架构裁剪（sm_70 专用构建）已就位；下列内核与引擎集成按本表顺序进行中。本节随每项落地而更新。改变输出的技术（快速解码、长注意力、W16 舍入链）按仓库的无损默认规则，作为默认关闭的可选路由集成，每条路由边界带独立 oracle。

| 项目 | ninfer-volta 从中集成的内容 | 状态 |
|---|---|---|
| [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN)（2×/4×V100 引擎，giocom/ninfer-3060X2 的分支） | 主要来源。门控残差 W16 内核及其 TP2 兄弟（`gated_residual_w16{,_tp2}`）、Qwen4 DFlash2 drafter（companion、状态/卷积/选择器 op、运行时 draft 选择）、NVLink P2P 上的融合 allreduce/RMSNorm/argmax 包尾声，以及 `volta_fast_decode`、长注意力、行 prefill 与短 dense 注意力 profile | 转换工具链已移植（[`tools/convert/qwen4_35b_a3b/`](tools/convert/qwen4_35b_a3b/README.md)，v2 生产器）；W16 TP2 内核 + 头文件已移植并编译验证，附 eager FP64 oracle 算子测试（[报告](reports/2026-12-20-w16-tp2-port.md)），W16 模型本身尚未测试，运行待 V100 主机；DF2、融合集合通信、引擎接线与可选标志随后 |
| [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) | v100xN 已吸收、ninfer-volta 经其移植的 SM70 机制：一次性 push allreduce 集合通信（`custom_all_reduce.cuh`）、NVFP4 QPN2/QPN4 批量激活供给、GDN 验证 tile 与分组长注意力 | 进行中，随上述 v100xN 内核 |
| [haohervchb/sglang-V100](https://github.com/haohervchb/sglang-V100) | 1Cat 所适配的 push 集合通信的上游；其带 split-KV FP8 路由的 QPN8 gate/up 是通信移植的对比基线 | 集合通信移植的参考 |
| [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) · [plus1998/Ninfer-V100-Duo](https://github.com/plus1998/Ninfer-V100-Duo) | ninfer V100 分支谱系：v100xN 把该 Volta 实现与 RTX 3060 TP2 路径结合，ninfer-all 共享同一引擎根 | 谱系；路由表与 QPN/MTP 对比参考 |
| [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) | 原始 QPN2/QPN8 设计（quadpair split-N、按形状 split-K、独立累加链），ninfer-volta 保留的 QPN 家族已体现 | 设计来源；QPN 路由保留自 ninfer-all，逐形状对比继续 |
| [xormal/V100-SM_70-Flash-Attn-2-v1](https://github.com/xormal/V100-SM_70-Flash-Attn-2-v1)（HOOLIGAN） | SM70 FlashAttention 风格解码：K/V 同时加载发射、GQA KV 头复用、split-KV 数与 CTA 调度、反量化依赖链 | 设计参考；注意力路由的候选可选方向，尚未移植代码 |
| [kamilch1k/voltattn](https://github.com/kamilch1k/voltattn) | Volta 上量化 KV 解码的 sub-warp 组织（每位置 8 lane、每 warp 4 位置） | 设计参考 |
| [squibloads/vllm-pcie-allreduce](https://github.com/squibloads/vllm-pcie-allreduce) · [123123213weqw/dual-v100-llama.cpp](https://github.com/123123213weqw/dual-v100-llama.cpp) | PCIe P2P 小消息路由、UVA staging fence 与匹配精度的双 V100 轮次测量 | 无 NVLink 的 v100x2 主机参考；引擎侧由 ninfer-all 的张量并行传输覆盖 |

范围说明：

- 本分支的基础是 ninfer-all（[Neroued/ninfer](https://github.com/Neroued/ninfer) 线）：其 QPN 家族、张量并行传输、引擎核心与模型家族保留；本分支移除所有其他架构并加入上述集成。
- 集成目标首先是**双卡（v100x2）NVLink 主机**。只在四卡上合格的技术（TP4 argmax 包、rank-0 等列收集、W16 TP4 包路径、DF2 行分片 draft MLP）在其双卡兄弟或适配形式存在时移植；TP2 变体（640 KiB 直接 P2P 包通道、`gated_residual_w16_tp2`、`allreduce_argmax_tp2`）优先。
- v100xN 中的 Qwen4-35B-A3B DFlash2 companion 在 TP4 上合格；其 v100x2 形式是适配任务，随上述 DF2 移植跟踪。
- 源项目引用的测量在其自己的主机与工件上取得；本分支在把任何一项采纳为默认之前，在其声称的范围内重新实测。

## Docker

**本分支发布 `sm_70` 独占的 Docker 镜像**，分两处：GitHub Container Registry（`ghcr.io/mizuno1982/ninfer-volta:sm70`，最新 `sm_70` 构建的滚动 tag）与发布资产（`v0.1.4` 资产对应 2026-12-23-19 构建）。镜像由本仓库的 `Dockerfile` 以 CUDA 12.8.1、仅 `sm_70` 构建。上游 `ghcr.io/iamwavecut/ninfer-all` 的镜像是 NInfer-all 的多架构发布，不是本分支的。拉取 registry 镜像、载入发布资产，或从本树本地构建：

```bash
# registry 镜像
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

# 发布资产
curl -L -O https://github.com/mizuno1982/ninfer-volta/releases/download/v0.1.4/ninfer-volta-sm70-v0.1.4.tar.gz
gunzip -c ninfer-volta-sm70-v0.1.4.tar.gz | docker load
docker images ninfer-volta:sm70

# 或本地构建
docker build -t ninfer-volta . --build-arg ARCHS=70
```

发布同时携带该版本的源码：`ninfer-volta-source-v0.1.4.tar.gz` 是 `v0.1.4` tag 的源码树。registry 镜像由 [`.github/workflows/publish-volta-image.yml`](.github/workflows/publish-volta-image.yml) 发布，它载入该发布资产再推送，因此 registry 中的字节始终是已发布的字节。

**镜像不含任何 CUDA 库。** `sm_70` 的 GEMM 路径调用 cuBLAS（`src/ops/linear/sm70/sm70_gemm.cu`），因此提供模型的镜像必须带 cuBLAS——而共享库含有 CUDA 12 支持的每一张卡的设备代码，仅 `libcublasLt` 一家就有 752 MB。构建因此把 CUDA 运行时与 cuBLAS 链进二进制（`NINFER_STATIC_CUDA_LIBS`，见[构建选项](docs/build-linux.md#build-options)），只保留 `sm_70` 的设备代码，于是镜像里没有任何 CUDA 库，也不必拷入 5.58 GB 的 CUDA runtime 镜像。驱动侧的 `libcuda.so.1` 来自宿主机，与所有 CUDA 镜像相同。

| | 体积 |
|---|---|
| 下载（`docker save`，即发布资产） | 331 MB |
| 镜像内文件 | 594 MB |
| 引擎二进制 | 436 MB，其中 271 MB 是 `sm_70` 的 cuBLAS 设备代码 |

`docker images` 对它报 931 MB：它把压缩层与展开后的快照分别计入，那个数字不是宿主机实际传输的体积。同一个镜像改为带共享 cuBLAS（拷入 `libcublas` 与 `libcublasLt`，868 MB）时是 1.17 GB 展开、767 MB 下载，在同一负载上测得的速度相同。

**构建**只需一条 `docker build`；引擎的编译与链接是耗时最长的一步。

| | 时间 |
|---|---|
| 冷构建（无 ccache） | 约 42 min |
| 热构建（ccache 已填充） | 约 7 min |

构建把目标文件放在 BuildKit 缓存挂载里，并删除更早配置留下的构建树，因此重建不会堆积它们。

镜像在 `/monitor` 提供 [Web 监控面板](docs/server-endpoints.md#web-monitor)：一个静态页面，其仪表盘卡片在浏览器端由引擎自身的 `/metrics` 解析，Recent requests 与 Model log 卡片由引擎从请求历史服务。它在首屏询问 API key，因为 `/metrics` 与历史路由一样受同一 bearer key 保护。

主机需要兼容的 NVIDIA 驱动与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。容器的 `serve`、`run`、`perplexity` 与 `calibrate` 命令、其 `/models`、`/cache` 与 `/grafts` 卷及其 `/opt/ninfer/configs` 文件与上游镜像指南相同；只有嵌入的架构集不同（仅 `sm_70`）。本仓库的 `compose.yaml` 默认启动注册表的 `sm_70` 镜像（`NINFER_IMAGE` 可覆盖其名称），其 `w16` profile 服务 W16 工件（[指南](docs/qwen4-35b-a3b.md#serving-the-w16-artifact)）。

## 构建

本分支构建**单一架构 `sm_70`**（Tesla V100），仅用 CUDA 12.8 或 12.9 —— CUDA 13.x 工具链不携带 `sm_70` 目标。

```bash
scripts/fetch-media-sources.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate
```

第一条命令下载 Linux 构建要编译进去的 FFmpeg 与 dav1d 发布。传任何其他 `-DCMAKE_CUDA_ARCHITECTURES` 值或其列表在此不受支持：其他架构的内核不属于本分支源码。编译不需要 GPU；运行二进制需要一块 Tesla V100。

### 版本与构建标识

版本位于 [`VERSION`](VERSION)（`version`、`changes`、`last_change`），并在配置时烘入二进制：`ninfer-serve --version` 与启动日志打印 `Ninfer-volta v0.1.4 build <日期>-<N>`，其中 `<日期>-<N>` 是由 `last_change` 与 `changes` 导出的构建戳。**每批**变更之后运行：

```bash
./scripts/volta-bump-version.sh
```

它递增 `changes` 并刷新 `last_change`；重新配置以取得新戳。除非发布决定提升版本，版本保持 `v0.1.4`。这取代上游基于 `git describe` 的戳——本长期工作树不携带它。

<details>
<summary><b>工具链与指南</b> —— CUDA 版本、构建选项、测试</summary>

`70` 需要 CUDA 12.8 或 12.9；上游 `120a`/`mma.sync` 三值路径与 FP8/NVFP4 张量核心路由在此不编译。[Linux](docs/build-linux.md) 与 [Windows](docs/build-windows.md) 指南涵盖依赖、可选构建选项与 launcher 脚本；[测试](tests/README.md)与[基准](bench/README.md)有各自的指南。

</details>

## 许可证

Apache-2.0，与上游一致。Bonsai 工件的权重来自 PrismML、ProCreations 与 Qwen，均为 Apache-2.0；其卡片列出声明。Qwen3.8-Flash-Next 工件携带其模型的 Qwen Community License 1.0。

从 [V100 开源项目集成](#v100-开源项目集成)所列 V100 项目移植的代码保留其源项目的许可与声明——例如 `dnv2003/v100-skinny`（MIT），QPN quadpair-split-N 设计即源于此。每个移植文件携带其上游署名；本分支自己的新增为 Apache-2.0。
