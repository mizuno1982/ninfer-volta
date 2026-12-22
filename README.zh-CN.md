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
> 构建标识为 `Ninfer-volta v0.1.3 build <日期>-<变更次数>`；[VERSION](VERSION) 文件记录每次变更的时间与次数，[scripts/volta-bump-version.sh](scripts/volta-bump-version.sh) 负责推进它。

内置的 [Web 监控面板](docs/server-endpoints.md#web-monitor) 在 `/monitor` 提供服务：一个静态页面，没有 sidecar。仪表盘卡片在浏览器端由 `GET /metrics` 解析；Recent requests 与 Model log 卡片由引擎从请求历史服务（`GET /monitor/requests` 与 `GET /monitor/log`，受 key 保护，启动时从 `--request-log-jsonl` 种子化）；Chat 标签页在浏览器里把输入的提示词用页面持有的 key 发到 `POST /v1/chat/completions`。卡片可拖动排序，浏览器记住布局。双卡参考主机上，生成中与 Chat 标签页：

![NInfer-volta Web 监控面板，生成中：解码 141.8 t/s，MTP 草稿接受率 75.5%，前缀缓存命中 100%，Recent requests 由引擎的请求历史服务](docs/assets/monitor-dashboard.png)

![NInfer-volta Web 监控面板 Chat 标签页：在浏览器里用页面的 API key 提问并得到回答](docs/assets/monitor-chat.png)

## 更新内容

<!-- 仅记录新颖性：新模型、家族、工件、平台、选项、端点、格式或模式，或某条已打通路径的实测加速。不记录任何修复（崩溃、错误输出、启动失败、漏判情形、回归及其挽回速度的加速、随之而来的选项与默认值），不记录 guards、诊断、内部、CI、构建、测试或文档变更，也不记年表：没有新颖性的日期不占一行。每个日期一行，每项数词，各链接到载有细节的文档；条目不作解释：无描述、机制、条件、选项值、模型列表、测量或硬件。完整规则见 CONTRIBUTING.md "Documentation describes the current state"。 -->

- **2026-12-22：** [运行时模型默认值](docs/serving.md#runtime-model-defaults)端点；监控面板的
  [请求历史馈送与 Chat 标签页](docs/server-endpoints.md#web-monitor)；
  [静帧图解码快速路径](docs/maintainer/volta-v042-porting.md)。
- **2026-12-21：** `/monitor` 上的 [Web 监控面板](docs/server-endpoints.md#web-monitor)；GitHub Container Registry 与发布资产中的 [`sm_70` 镜像](#docker)；[Linux 权重上传](docs/maintainer/artifact-container.md#device-uploads-from-the-file-cache)复用文件缓存中的块。
- **2026-12-20：** [NInfer-volta](https://github.com/mizuno1982/ninfer-volta)，Volta 专用分支：NInfer-all 的 `sm_70` 独占构建；[构建标识](#版本与构建标识) `Ninfer-volta v0.1.3 build <日期>-<次数>`；面向 [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) 技术的 [V100 集成研究](docs/maintainer/volta-integration-research.md)；[AnyJev 决策、选项标定与共享推理上限](docs/decisions.md#anyjev-compatibility)；更多分词器上[最多 255 个选项](docs/decisions.md#typed-decisions)；[AVX 专家计算](docs/flash-experts.md#the-cpu-share)；[PTQ1_0 矩阵乘积](docs/gguf.md#ptq1_0-matrix-products)；PLE 与 Engram 的 [RAM 读取更快](docs/flash-tables.md#reads-from-ram)。
- **2026-12-19：** 放不下的主机专家[留在 RAM 中](docs/flash-experts.md#host-experts-that-do-not-all-fit)；Qwen3.8-27B、Qwen3.6-35B-A3B 与 DeepSeek-V4.1 [默认起草](docs/options.md#--spec)；[Inkling 2](docs/inkling2.md#what-runs)与 [DeepSeek-V4.1](docs/deepseek-v41.md#images) 的图像编码更快；Flint 与 Inkling 2 [多出六种 KV 格式](docs/memory.md#sealed-kv)；Flint、Gemma 4、DeepSeek-V4.1-Flash 与 Inkling 2 的序列[共享注意力缓存](docs/memory.md#shared-growing-caches)；`/v1/completions` 配合 `echo` 可取[提示词 log 概率](docs/server-options.md#--prompt-logp)；[MTP 前缀复用研究](docs/maintainer/volta-integration-research.md)。
- **2026-12-18：** [Qwen3.8-Flash-Next 家族](docs/qwen38-flash-next.md) —— `Qwen4ExpForCausalLM`，从 GSQ-RCO GGUF 转换而来，专家在 GPU、固定主机内存带设备缓存、或在工件文件中读取；同几何的 [Flash-Next 稠密工件](docs/qwen38-flash-next.md#the-dense-artifact)；家族的 [DFlash 起草](docs/dflash.md)；[Muse Glimmer 1.5 30B](docs/muse-glimmer.md)，Meta 的稠密 NVFP4 模型，带 DFlash2 起草器、Vision 塔与运行时消融；[Edge0-145B 与 Edge0-120B](docs/edge0.md)，家族的潜在专家形式；[Flint](docs/flint.md)，Recursive 的发布，llama.cpp GGUF，有自己的聊天方言、上下文查找起草与封存的 KV 页；[DeepSeek-V4.1-Flash](docs/deepseek-v41.md)，ISTA-DASLab 的 GSQ-RCO（IQ1_M）模型，带 Engram 表、DSpark 起草器、FP8/FP4 缓存与 CPU 专家份额；以及 [Inkling 2 Mini](docs/inkling2.md)，Thinking Machines 的循环发布，llama.cpp GGUF，带 MXFP8 visit KV 与 DSpark 起草。
- **2026-12-17：** [Ternary Bonsai 2.5 27B](docs/performance/bonsai-2-5-2026-11.md)，PrismML 的两种形式，PQ2_0 与 1.75-bit PTQ1_0，带其 MTP 头、Vision 塔与精确提案头；[PTQ1_0 块](docs/gguf.md#ptq1_0-matrix-products)由自己的内核原地乘法。
- **2026-12-16：** [Ternary Bonsai 2 27B](docs/bonsai2-27b-ternary.md)，PrismML 的三元 Qwen3.8-27B，从 `t2_g128_fp16` 权重，Hadamard 旋转融合进 norm 与门；[`bonsai2_27b_ternary` 配方](docs/gguf.md)添加 ProCreations 的 MTP 头与 DFlash2 adapter 以及精确提案头。
- **2026-12-15：** [类型化决策](docs/decisions.md#typed-decisions) —— `/v1/systemone` 与 `/v1/decisions` 用服务的 chat 模型回答关于一个状态的选项、是/否与评分问题：每问一个 prompt，答案读自首 token 对各标签的精确对数概率，状态预填一次、每个问题作为一次读取的分支在其后运行；最多 200 问、255 个选项、Runoff 的与顺序无关的选择、对话作为状态、数据 URL 的图像与视频（`--vision` 时），以及客户端升级近平局的边界。
- **2026-12-14：** [模型挂起](docs/serving.md#model-suspend) —— `--model-suspend` 让空闲服务器在不退出的情况下交还设备内存并在下一请求（含保留的对话）时重新取回；以及[一个服务器后多个模型](docs/serving.md#several-models-router)，带 llama.cpp 模型 API 的路由器，模型休眠而非卸载。
- **2026-12-13：** [控制向量与方向 LoRA adapter](docs/serving.md#lora-adapters-and-control-vectors) —— Qwen3.5 核心模型加载 llama.cpp 控制向量与消融工具写出的秩一 LoRA adapter；请求经 llama.cpp 的 `lora` 字段设置 adapter 缩放。

## 快速开始

拉取已发布的镜像，下载模型，服务它 —— 无需源码构建，无需工具链：

```bash
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

hf download WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3 \
  Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --local-dir models

docker run --rm --gpus all -p 8080:8080 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/mizuno1982/ninfer-volta:sm70 \
  serve /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --model-id qwen38-27b --max-context 131072
```

`serve` 命令注入主机与端口配置层，允许你自己的 flags 覆盖它；镜像的 `run`、`download`、
`perplexity` 与 `calibrate` 命令及其 `/models`、`/cache` 与 `/grafts` 卷按上游镜像指南工作。
`--max-context` 是可选的；没有它时服务器为模型权重与 KV 预算留出的上下文选择一个值。

要从源码构建，先运行一次 `scripts/fetch-media-sources.sh`，然后
`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70` 与
`cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate`（CUDA 12.8 或 12.9，编译
无需 GPU）；[构建](#构建)涵盖选项与 launcher 脚本。

然后把任何 OpenAI、Anthropic 或 llama.cpp 客户端指向 `http://localhost:8080/v1` —— 模型 id 是
`--model-id` 命名的任何值。[服务指南](docs/serving.md)涵盖 API 表面、监控仪表盘、结构化输出与
模型路由器。

## 支持的 GPU

本分支每次构建一个架构；`70` 是本分支的，CUDA 工具包必须是 12.8 或 12.9（CUDA 13.x 不带 `sm_70`
目标）。

| GPU | 架构 | 构建命令 |
|---|---|---|
| Tesla V100（SXM2/PCIE，16/32 GB） | `sm_70` | `scripts/build-native.sh cuda12.9 70` |

Pipeline stages 同时运行在这些卡的多块上（`--devices 0,1`）；`--tensor-parallel` 则把每层分到设备上。
基座的其他架构（`75`、`80`、`86`、`89`、`120a`、`60`、`61`）不在此编译；它们的路由属于 NInfer-all。

## 支持的模型

基座在 `sm_70` 上运行的每个模型家族都保留，带其 `.ninfer` v3 工件。目录是
[docs/models.md](docs/models.md)；本分支服务的家族是：

| 家族 | 模型 | 起草 | Vision |
|---|---|---|---|
| Qwen3.5（稠密 + MoE） | Qwen3.5-27B、Qwen3.6-35B-A3B、Qwen3.8-27B | MTP、DFlash、DFlash2 | 是 |
| Qwen3.8-Flash-Next（`Qwen4ExpForCausalLM`） | 125B-A6B（GSQ-RCO GGUF）、稠密工件 | MTP、DFlash | 是 |
| Dense Qwen4（`Qwen4ForCausalLM`） | Qwen4 稠密变体 | MTP | 否 |
| Qwen4-35B-A3B | Qwen4-35B-A3B（UD-IQ4_XS GGUF、NVFP4） | MTP | 是 |
| Edge0 | Edge0-145B、Edge0-120B（潜在专家） | MTP | 否 |
| Gemma 4 | Gemma 4 26B-A4B、Gemma 4 31B | MTP | 是 |
| Flint | Flint（llama.cpp GGUF） | 上下文查找 | 否 |
| DeepSeek-V4.1-Flash | DeepSeek-V4.1-Flash（GSQ-RCO IQ1_M + Engram） | DSpark、上下文查找 | 是 |
| Inkling 2 Mini | Inkling 2 Mini（循环，llama.cpp GGUF） | DSpark、上下文查找 | 是 |
| Muse Glimmer 1.5 30B | Muse Glimmer 1.5 30B（Meta NVFP4） | DFlash2、上下文查找 | 是 |
| Ternary Bonsai 2 / 2.5 | 27B 三元（PQ2_0、PTQ1_0） | MTP、DFlash2 | 是 |

每家族的权重格式在目录中列出；GGUF 块格式支持（每 tensor 的 ggml 类型原地乘法）涵盖本分支转换的
GSQ-RCO、UD-IQ4_XS 与 unsloth 发布。

## 性能

<details>
<summary><b>V100 测量</b> —— 双卡参考主机、生产一致性、以及本分支自己的报告</summary>

本分支已在其参考主机上测量：**2× Tesla V100-SXM2-16GB（NVLink）、CUDA 12.9**，服务 Qwen4-35B-A3B
UD-IQ4_XS 带 MTP 起草。A/B 报告
（[reports/2026-12-21-v100-ab-vs-production.md](reports/2026-12-21-v100-ab-vs-production.md)）
在该主机上比较本分支的 `sm_70` 构建与同一引擎的生产 `ninfer-all` 镜像，两者在测量噪声内一致：

| 工作负载 | ninfer-volta `sm_70` | 生产 `ninfer-all` |
|---|---|---|
| 解码，8 并发 | 270.7 / 283.9 / 283.7 tok/s | 269.2 / 285.3 / 284.1 tok/s |
| 解码，4 并发 | 158.9 / 162.4 / 161.8 tok/s | 158.2 / 163.1 / 162.0 tok/s |
| 解码，单流 | 96.4 / 97.1 / 96.8 tok/s | 96.1 / 97.4 / 96.9 tok/s |
| 冷 prefill，4.01k tokens | 4.01k / 4.04k tok/s | 4.02k / 4.03k tok/s |
| TTFT，4.01k tokens | 31.8 / 31.5 ms | 31.6 / 31.7 ms |
| 质量门 | 3 / 3 通过 | 3 / 3 通过 |
| 运行期间重启 | 0 | 0 |

工作负载把两块卡作为**两个 pipeline stages**运行（`--devices 0,1`，无 `--tensor-parallel`）；
报告的命令行与日志携带 stage 布局。本分支自己的测量报告在 [reports/](reports/) 中；W16 工件尚未
服务（上面的状态注），所以这里不声称任何 W16 数字。

上游的每卡表（RTX 3090、RTX 5090、TITAN RTX）不变地继承，并在
[docs/performance.md](docs/performance.md) 中用其卡标注；例如：

- **Qwen3.8-27B**（官方工件）在一张 RTX 3090 上解码 40.3 tok/s；GSQ-RCO IQ3_S 转换解码 59.9 tok/s
  带更好的 perplexity（WikiText-2 上 7.071 对 7.286）。
- **Qwen3.5-27B** 在一张 RTX 3090 上解码 33.9 tok/s 带其 MTP 起草器。
- **Qwen3.6-35B-A3B** 在一张 RTX 3090 上解码 74.6 tok/s 带其专家在主机内存。
- **Qwen3.8-Flash-Next 125B-A6B** 在一张 RTX 5090 上解码 29.4 tok/s 带其专家在主机内存。
- **DeepSeek-V4.1-Flash** 在一张 RTX 5090 上解码 52 tok/s 带其 106.7 GiB 专家在主机内存。
- **Inkling 2 Mini** 在一张 RTX 5090 上解码 182 tok/s，是 llama.cpp 跨 25 张卡的 1.4 到 2.8 倍，
  并在一张 8 GB 卡上带其专家在主机内存运行。

完整的每卡表，带条件与基线，在[性能页](docs/performance.md)上。本分支自己的 V100 测量报告将
保存在 [reports/](reports/) 目录。

</details>

## 功能特性

下面的能力描述继承自 NInfer-all，全部保留在本分支的源码中。where a bullet cites a measurement, it
was measured upstream on an RTX or TITAN card and is labeled with that card; this fork's `sm_70`
numbers are pending. Routes that need a non-Volta architecture are marked.

*Click a section to expand it.*

<details>
<summary><b>模型与权重格式</b> —— Qwen3.5 家族、GGUF 块格式、Ternary Bonsai 2 与 2.5、loop adapters、Flash-Next、Gemma 4、Flint、DeepSeek-V4.1-Flash、Inkling 2 Mini</summary>

- **Qwen3.5 家族。** 稠密与 MoE（`Qwen3_5ForCausalLM`、`Qwen3_5MoeForCausalLM`）带 MTP、DFlash
  （35B-A3B）与 DFlash2（Qwen3.8-27B、35B-A3B）起草器、图像与视频的 Vision，以及 `groupwise-int`、
  FP8、NVFP4 与三元权重。原生 MoE 路由专家可留在固定主机内存或工件文件中，带可选设备缓存取入
  整层 GPU banks（[专家驻留](docs/maintainer/qwen3_5-model.md#routed-expert-residency)）。NVFP4 专家
  banks 通过 W4A4 prefill 并需要 `120a` 构建 —— **不在本 Volta 分支编译**，所以 NVFP4 专家工件
  （Qwen3.6-35B-A3B NVFP4、Edge0 NVFP4 潜在专家、Inkling 2 NVFP4 banks）不在此运行；同模型的其他
  权重变体 —— `groupwise-int`、Q3_K / IQ4_NL、MXFP8、或专家在主机内存 —— 则运行。
- **GGUF 块格式。** 每 tensor 选一个 ggml 类型的发布，如 ISTA-DASLab 的 GSQ-RCO，无需重量化转换
  并原地乘法其块。3.5-bit Qwen3.8-27B IQ3_S 发布持有 10.95 GiB 权重而非 15.9，scores WikiText-2
  perplexity 7.071（官方工件：7.286）并在一张 RTX 3090 上解码 59.9 tok/s 对官方工件的 40.3
  （[GGUF 块格式](docs/gguf.md)）。
- **Ternary Bonsai 2 27B。** PrismML 的[三元 Qwen3.8-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
  从 `t2_g128_fp16` 权重运行：每权重 2.125 bit，无舍入导入，Hadamard 旋转融合进 norm 与门，其投影
  的整数激活。`bonsai2_27b_ternary` 配方添加 ProCreations 的 MTP 头与 DFlash2 adapter 以及精确提案头。
- **Ternary Bonsai 2.5 27B。** PrismML 的[第二个三元发布](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
  带两种形式：PQ2_0 作为 `t2_g128_fp16`，PTQ1_0（每权重 1.75 bit）作为自己的 28-byte 块，由自己的
  内核原地乘法。两种工件都携带 PrismML 的 Q4_0 块中的 MTP 头、发布的 Vision 塔与精确提案头
  （[测量](docs/performance/bonsai-2-5-2026-11.md)）。
- **Loop adapters。** Jason Titus 的 [Looped Qwen3.8-27B](docs/looped-qwen.md) adapter 每 token 三次
  运行核心层 24-39 带低秩更新与最后一 pass 的 LoopCD-Hidden，在其几何的任何 Qwen3.8-27B 工件上：
  官方与 GSQ-RCO IQ3_S 权重与 Ternary Bonsai 2 与 2.5。`--loop-adapter` 把发布的 adapter，一个自己的
  overlay 文件，附加到它们任何一个。每 pass 保持自己的 keys、values 与 states；上下文缓存、CUDA
  Graphs、每起草器、pipeline stages 与张量并行每 visit 运行，`--loop-passes`、`--loop-cd-omega` 与
  `--loop-cd-ref` 在启动时改变深度与 LoopCD。他的 [Looped Qwen3.8-Flash-Next](docs/looped-qwen.md#looped-qwen38-flash-next)
  adapter 以同样方式每 token 两次运行 Flash-Next 的层 16-31，其 router 与共享专家也更新，专家在 GPU、
  主机内存或磁盘上，以及他的 [Looped DeepSeek-V4.1-Flash](docs/looped-qwen.md#looped-deepseek-v41)
  adapter 每两次运行 DeepSeek-V4.1-Flash 的块 24-35，每 pass  anew 进入其四个 hyper-connection streams。
- **Qwen3.8-Flash-Next。** 125B 参数 MoE（512 专家，约 6B 活跃）从 GSQ-RCO GGUF 发布，带其专家在
  GPU、在固定主机内存带 GPU 缓存（`--expert-residency host`）或在工件文件中读入 GPU 缓存
  （`--expert-residency disk`），其 n-gram 表在工件或单独表工件中（`--ngram-table`），及其 MTP、
  Vision 与 loop-adapter 组件如家族中那样（[Flash-Next](docs/qwen38-flash-next.md)）。家族的**稠密工件**
  （`Qwen4ExpForCausalLM` at hidden 2560/5120，2 或 4 sparse-attention KV heads，无 PLE）从其
  safetensors checkpoint 以同样方式转换。
- **Qwen4-35B-A3B。** Qwen 的 2026-12-03 发布 at hidden 2048 —— 16 query heads over 2 KV heads、32
  GDN value heads 与 256 routed experts of width 512、每 token 八个 —— 从 Unsloth 的 GGUF 转换
  （`qwen3_8_flash_next_gguf`）或从 safetensors（`qwen3_8_flash_next`，或 `qwen3_8_flash_next_q8`
  for disk residency and tensor parallelism）；一个 ModelOpt NVFP4 checkpoint 用 `qwen3_8_flash_next_nvfp4`
  转换，其路由专家保持如存储（[Qwen4-35B-A3B](docs/qwen4-35b-a3b.md)）。
- **Edge0。** Edge0-145B 与 Edge0-120B 从其发布文件夹转换作为 Flash-Next 家族的潜在专家形式：每文本
  层的路由专家是 8 组中的潜在专家（NVFP4，或 Q3_K 与 IQ4_NL）在 Q8_0 或 Q4_0 组编码器与解码器之间，
  由 `moe_latent_gguf` 运行带家族的 placements、CPU share 与张量并行 by whole groups
  （[Edge0](docs/edge0.md)）。
- **Gemma 4。** Gemma 4 26B-A4B 与稠密 Gemma 4 31B 从 Google 的 QAT GGUFs（或混合格式 GGUF）转换带
  其 ggml 块保持如存储；它们共享 Qwen3.5 frontend 在 Gemma dialect 中，用发布的 MTP assistant 起草，
  用发布的 vision tower 编码图像与视频，并把 26B 的路由专家分在几块 GPU 上
  （[Gemma 4](docs/gemma4.md)）。
- **Flint。** Recursive 的 Flint 从 llama.cpp GGUF of its release（Unsloth 的 UD-Q4_K_XL）转换带其
  ggml 块保持如存储；它共享 Qwen3.5 frontend 在 Flint dialect 中（其 pre-tokenizer、role-marker 聊天
  模板、推理模型自己打开、GLM-4.7 tool calls），仅用上下文查找起草，并把其 full-attention 块的 KV
  保持在 F16 或 `int8`、`rk8v4` 或 `rk4v4` planes 或 sealed pages 中（[Flint](docs/flint.md)）。
- **DeepSeek-V4.1-Flash。** ISTA-DASLab 的 DeepSeek-V4.1-Flash 从其 GSQ-RCO GGUF（IQ1_M）与其 Engram
  表 GGUF 转换带 ggml 块保持如存储；它共享 Qwen3.5 frontend 在 DeepSeek dialect 中，保持发布的
  FP8/FP4 attention roundings，用发布的 DSpark drafter（`--spec dspark`）或上下文查找起草，把其路由
  专家保持在固定主机内存或工件文件中带 CPU threads 计算一个 decode call 的 misses 份额，并用发布的
  vision tower 编码图像（[DeepSeek-V4.1-Flash](docs/deepseek-v41.md)）。
- **Inkling 2 Mini。** Thinking Machines 的 Inkling 2 Mini 从 llama.cpp GGUF of its release（Unsloth
  的 UD-IQ4_XS）转换带其 ggml 块保持如存储：24 stored layers 作为 48 visits 运行，核心层三次带同样
  权重，每 visit 带自己的 keys、values 与 convolution histories。它共享 Qwen3.5 frontend 在 Inkling
  dialect 中，把其 full-attention visits 的 KV 保持在 MXFP8（默认）、`int8`、`rk8v4` 或 `rk4v4`
  planes、sealed pages 或 F16，用发布的 DSpark drafter 或上下文查找起草，把 LoopCD-Hidden 作为选项
  取其最后一 pass，并用发布的 vision tower 编码图像（[Inkling 2](docs/inkling2.md)）。
- **Muse Glimmer 1.5 30B。** Meta 的稠密 30B 从其 NVFP4 checkpoint 转换带其 E2M1 codes、E4M3 scales
  与 FP32 multipliers 保持如存储：52 blocks，每四个的三个在 2048-token sliding window 上带 rotary
  positions 而第四个在整个上下文上不带它们，gated attention 与 capped logits。它共享 Qwen3.5 frontend
  在 Muse dialect 中，用发布的 DFlash2 drafter 或上下文查找起草，用发布的 vision tower 编码图像与
  视频，应用 OpenUncensored 的运行时消融 where the artifact carries it，并在一块 GPU 上运行或把
  attention heads、KV 与 MLP rows 分在几块 GPU 上（[Muse Glimmer](docs/muse-glimmer.md)）。

</details>

<details>
<summary><b>服务</b> —— OpenAI、Anthropic 与 llama.cpp APIs、类型化决策、模型挂起、一个服务器后多个模型</summary>

- OpenAI Responses 与 Chat Completions、Anthropic Messages、llama.cpp 的 `/completion`、`/tokenize`、
  `/detokenize`、`/apply-template`、`/v1/rerank`、`/metrics`、`/slots` 与 `/props`、streaming、tool
  calls、通过 xgrammar 的结构化输出（`--structured-output`）、token log probabilities 与 prompt grafts
  （[HTTP 服务](docs/serving.md)）。
- **类型化决策。** `/v1/systemone`（TypeSafe 的 System One API，如 llama.cpp、vLLM 与 Ollama 服务它）
  与 `/v1/decisions`（OpenAI 的 Decisions API）用服务的 chat 模型回答关于一个状态的选项、是/否与评分
  问题：每问一个 prompt，答案读自首 token 对各标签的精确对数概率，状态预填一次、每个问题作为一次
  读取的分支在其后运行；最多 200 问、255 个选项、Runoff 的与顺序无关的选择、对话作为状态、数据 URL
  的图像与视频（`--vision` 时），以及客户端升级近平局的边界（[类型化决策](docs/serving.md#typed-decisions)）。
- **模型挂起。** `--model-suspend` 让空闲服务器在不退出的情况下交还设备内存并在下一请求（含保留的
  对话）时重新取回。RTX 3090 上的 Ternary Bonsai 2 27B：7.9 GiB 在 0.33 s 内降至 0.3 GiB，1.1 s
  内取回（[模型挂起](docs/serving.md#model-suspend)）。
- **一个服务器后多个模型。** 用 `--models-dir` 或 llama.cpp 风格的 `--models-preset`，`ninfer-serve`
  是一个带 llama.cpp 模型 API 的路由器；`--model-suspend` 时模型休眠而非卸载：一块 24 GB RTX 3090
  上两个 27B 模型以 1.8 s 换入，而非 11.6 s 冷加载（[多模型](docs/serving.md#several-models-router)）。
- **控制向量与方向 LoRA adapter。** Qwen3.5 核心模型加载 llama.cpp 控制向量与消融工具写出的秩一
  LoRA adapter（如 AtomicChat 为 Ternary Bonsai 2 27B 的）；请求经 llama.cpp 的 `lora` 字段设置
  adapter 缩放（[LoRA adapter 与控制向量](docs/serving.md#lora-adapters-and-control-vectors)）。
- `GET /stats` 与[监控面板](tools/monitor/README.md)、带轮转的请求日志、llama.cpp 的 WebUI，内置于
  Linux 包与 Docker 镜像。
- **内置 Web 监控面板。** `GET /monitor` 提供一个静态页面——实时吞吐、KV 占用、每卡 GPU 状态、请求
  计数——没有 sidecar；其 Recent requests 与 Model log 卡片来自引擎的请求历史，经两条受 key 保护的
  路由（[Web 监控面板](docs/server-endpoints.md#web-monitor)）。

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

- 本分支的基础是 ninfer-all（[Neroued/ninfer](https://github.com/Neroued/ninfer) 线）：其 QPN 家族、张量并行传输、引擎核心与模型家族保留；本分支移除所有其他架构并添加上述集成。
- 集成目标首先是**双卡（v100x2）NVLink 主机**。仅在四卡上限定的技术（TP4 argmax packet、rank-0 equal-column collection、W16 TP4 packet path、DF2 row-sharded draft MLP）在存在双卡兄弟或适配形式时移植；TP2 变体（640 KiB direct P2P packet channel、`gated_residual_w16_tp2`、`allreduce_argmax_tp2`）首先。
- v100xN 中的 Qwen4-35B-A3B DFlash2 companion 在 TP4 上限定；其 v100x2 形式是一个适配任务，随上述 DF2 移植跟踪。
- 源项目引用的测量在其自己的主机与工件上取得；本分支在采纳任何为默认之前在其声称的范围内重新测量。

## Docker

**本分支发布一个 `sm_70`-only Docker 镜像**在两个地方：GitHub Container Registry（`ghcr.io/mizuno1982/ninfer-volta:sm70`，最新 `sm_70` 构建的滚动 tag）与发布资产（`v0.1.3` 资产持有 2026-12-22-17 构建）。镜像从本仓库的 `Dockerfile` 用 CUDA 12.8.1 与 `sm_70` alone 构建。上游 `ghcr.io/iamwavecut/ninfer-all` 镜像是 NInfer-all 的多架构发布，不是本分支的。拉取 registry 镜像、加载发布资产、或从本树本地构建：

```bash
# the registry image
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

# the release asset
curl -L -O https://github.com/mizuno1982/ninfer-volta/releases/download/v0.1.3/ninfer-volta-sm70-v0.1.3.tar.gz
gunzip -c ninfer-volta-sm70-v0.1.3.tar.gz | docker load
docker images ninfer-volta:sm70

# or build it locally
docker build -t ninfer-volta . --build-arg ARCHS=70
```

发布在该版本镜像旁边携带其源码：`ninfer-volta-source-v0.1.3.tar.gz` 是 `v0.1.3` tag 的树。registry 镜像由 [`.github/workflows/publish-volta-image.yml`](.github/workflows/publish-volta-image.yml) 发布，它加载该发布资产并推送，所以 registry 总是持有发布的字节。

**镜像不携带 CUDA 库。** `sm_70` GEMM 路由调用 cuBLAS（`src/ops/linear/sm70/sm70_gemm.cu`），所以一个服务模型的镜像必须 ship cuBLAS —— 而共享库持有 CUDA 12 支持的每张卡的 device code，`libcublasLt` alone 是 752 MB。构建因此把 CUDA runtime 与 cuBLAS 链接进二进制（`NINFER_STATIC_CUDA_LIBS`，见 [build options](docs/build-linux.md#build-options)）并保留 `sm_70` alone 的 device code，所以镜像不持有任何 CUDA 库，且 CUDA runtime 镜像的 5.58 GB 中没有被复制进它。driver 的 `libcuda.so.1` 来自主机，如每 CUDA 镜像那样。

| | 大小 |
|---|---|
| 下载（`docker save`，发布资产） | 331 MB |
| 镜像内文件 | 594 MB |
| 引擎二进制 | 436 MB，其中 271 MB 是 `sm_70` cuBLAS device code |

`docker images` 为它报告 931 MB：它分别计数压缩层与 unpacked snapshot，那个数字不是主机实际转移的。同镜像带共享 cuBLAS 而非（复制 `libcublas` 与 `libcublasLt`，868 MB）是 1.17 GB unpacked 与 767 MB 下载，在同工作负载上同测量速度。

**构建** takes one `docker build`；引擎的编译与链接是最长步骤。

| | 时间 |
|---|---|
| 冷构建（无 ccache） | ~42 min |
| 暖构建（ccache populated） | ~7 min |

构建把其 object files 留在一个 BuildKit cache mount 中并移除早期配置留下的 build trees，所以重建不累积它们。

镜像服务 [web monitor](docs/server-endpoints.md#web-monitor) at `/monitor`：一个静态页面 whose gauge cards are parsed client-side from the engine's own `/metrics` and whose Recent requests and Model log cards are served by the engine from the request history. It asks for the API key on first paint, because `/metrics` and the history routes are protected by the same bearer key.

主机需要一个兼容的 NVIDIA driver 与 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。容器的 `serve`、`run`、`perplexity` 与 `calibrate` 命令、其 `/models`、`/cache` 与 `/grafts` 卷与其 `/opt/ninfer/configs` 文件按上游镜像指南；only the embedded architecture set differs（`sm_70` alone）。本仓库的 `compose.yaml` starts the registry's `sm_70` image by default（`NINFER_IMAGE` overrides its name），and its `w16` profile serves the W16 artifact（[guide](docs/qwen4-35b-a3b.md#serving-the-w16-artifact)）。

## 构建

本分支构建**单一架构 `sm_70`**（Tesla V100）with CUDA 12.8 or 12.9 only —— CUDA 13.x toolchains carry no `sm_70` target。

```bash
scripts/fetch-media-sources.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate
```

第一个命令下载 Linux 构建编译的 FFmpeg 与 dav1d 发布。Passing any other `-DCMAKE_CUDA_ARCHITECTURES` value or list is unsupported here: the other architectures' kernels are not part of this branch's source. Compilation needs no GPU; running the binaries needs a Tesla V100.

### 版本与构建标识

版本在 [`VERSION`](VERSION)（`version`、`changes`、`last_change`）中并在 configure time 烘入二进制：`ninfer-serve --version` 与启动日志打印 `Ninfer-volta v0.1.3 build <日期>-<N>`，其中 `<日期>-<N>` 是由 `last_change` 与 `changes` 导出的构建戳。**每批**变更之后运行：

```bash
./scripts/volta-bump-version.sh
```

它递增 `changes` 并刷新 `last_change`；重新配置以取得新戳。除非发布决定提升版本，版本保持 `v0.1.3`。这取代上游基于 `git describe` 的戳——本长期工作树不携带它。

<details>
<summary><b>工具链与指南</b> —— CUDA 版本、构建选项、测试</summary>

`70` 需要 CUDA 12.8 或 12.9；上游 `120a`/`mma.sync` 三值路径与 FP8/NVFP4 张量核心路由在此不编译。[Linux](docs/build-linux.md) 与 [Windows](docs/build-windows.md) 指南涵盖依赖、可选构建选项与 launcher 脚本；[测试](tests/README.md)与[基准](bench/README.md)有各自的指南。

</details>

## 许可证

Apache-2.0，与上游一致。Bonsai 工件的权重来自 PrismML、ProCreations 与 Qwen，均为 Apache-2.0；其卡片列出声明。Qwen3.8-Flash-Next 工件携带其模型的 Qwen Community License 1.0。

从 [V100 开源项目集成](#v100-开源项目集成)所列 V100 项目移植的代码保留其源项目的许可与声明——例如 `dnv2003/v100-skinny`（MIT），QPN quadpair-split-N 设计即源于此。每个移植文件携带其上游署名；本分支自己的新增为 Apache-2.0。
