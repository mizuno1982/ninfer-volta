# ninfer-volta 整合调研：底层技术、移植候选与冲突消解

状态：调研完成，整合未开始。本文是整合前的完整研究记录：ninfer-all 底层技术清单（含出处分级）、
v100xN（tuxKOH/ninfer-v100xN，HEAD `6d0a2539`）移植候选逐项分析、TP2 适用性判定、冲突消解策略
与未决问题。出处分级：① 具名外部 GitHub 项目（有文件/commit 证据）；② ninfer 上游谱系继承；
③ 本线原创；④ 不明（如实标注，不臆造）。

源码依据：ninfer-all HEAD `89f23ed87`（`/data/dsh/home/build/ninfer/all/`）与 v100xN HEAD
`6d0a2539`（`/data/dsh/home/build/ninfer/v041-src/`）。目标硬件：2× V100-SXM2-16GB（sm_70，
NVLink 桥接），TP2。

---

## 一、ninfer-all 底层技术（fork 保留的地基）

fork 以 ninfer-all 为基底，仅做架构裁剪（sm_70 唯一）。以下为基底中全部关键技术及其处置：

### 1.1 QPN 家族（Volta 专属，fork 核心资产）

| 路线 | 文件 | 机制 | 出处 |
|---|---|---|---|
| NVFP4 QPN A16（sm_70） | `src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh`、`nvfp4_volta_batch.cuh`、`nvfp4_prepack_sm70.h` | NVFP4（E2M1 + K16 E4M3 块缩放）×BF16 激活，mma.sync.m8n8k4 融合反量化 GEMM；TurboMind 式 shift+rebias 解码 | ① dnv2003/v100-skinny（MIT，kernel 头注释点名 `skinny_nvfp4_qpn2`）+ ① TurboMind shift+rebias（Apache-2.0，经 1Cat-vLLM）；打包框架 ③ |
| sm70 cuBLAS FP16 宽投影 | `src/ops/linear/sm70/sm70_gemm.cu` 等 | ≥65 列：BF16→FP16、按行 slab 解权重、cuBLAS FP16（FP32 累加，SXM2 125 TFLOP/s），饱和列 FP32 补差 | ③ 路线；思想 ② llama.cpp（Volta >64 列用 cuBLAS，sm70_gemm.h:9-10 自述） |
| sm70 SIMT/小 T 投影 | `sm70_small.cu`、`sm70_integer.cu`、`sm70_project.cu` | ≤64 列稠密投影在 m8n8k4 上直接解 FP16 fragment；T2 走 dp4a int8 | ③（提交 `0a88d2342`，Valeriy Selitskiy） |
| 跨代 warp 仿真层 | `src/ops/common/{sm70_emulation,pre_sm80,sm75_mma,volta_mma}.cuh` | sm_70 无 cp.async/ldmatrix/m16n8：用 shuffle/smem/FP32 FMA/dp4a 复刻 PTX fragment 布局；volta_mma.cuh 逐字转录 llama.cpp mma.cuh（MIT） | volta_mma.cuh=② llama.cpp（MIT，文件头自述 "transcribed faithfully"）；其余 ③ |
| sm_70 attention 专属路线 | `softmax_attention/dense/causal_cache/{bf16,int8}/small_t_sm70*.cuh`、`sm70/prompt.cu` | m8n8k4 FP16 操作数 + FP32 累加；BF16→FP16 饱和载入 K/V；INT8 族解码到 FP16 带组缩放 | ③（`0a88d2342`；Turing 形态由 quardex/ninfer-all fork 贡献） |

**fork 处置**：全部保留。QPN 源仅在 `NINFER_ARCH_VOLTA` 编译（src/ops/CMakeLists.txt L105-109），
Volta-only 构建下成为唯一 GEMM 路线族。注意：QPN 三姊妹（q4/w8/fp8 的 volta_qpn 与
gqa_attention_qpn_volta/linear_swiglu_qpn）只存在于 v100xN，ninfer-all 未移植（见未决 #3）。

### 1.2 张量并行（TP2 移植的传输/同步底座）

- **all-reduce 契约**（`src/core/tensor_parallel.h` L19-60）：publish/reduce/complete 三段；
  双缓冲槽位 + epoch 奇偶寻址；按 rank 序 FP32 求和后单次 BF16 舍入；8 字节 word=FP32+32bit epoch。
  出处 ③（首提交 `230ef8951`）。kMaxRanks=8（device.h:24）。
- **三传输四形态**（tensor_parallel.cu + tools/tp_exchange_bench.cu）：host（mapped pinned）/
  peer-read/peer-write；words(≤32KiB)/whole/reduce-scatter/scatter-flags；启动时逐路实测选最快；
  peer_preflight 拒 IOMMU DMA 与无 resizable BAR 的 GeForce P2P（`f9006a4d4`）。出处 ③。
- **TP 词表头分片**（`a9587f26d`）：每 rank 持有输出头+proposal 头行区间，decode/verify/MTP draft
  并行投影。出处 ③。

**fork 处置**：全部保留。这是 v100xN 融合 allreduce 包移植的对接面（见二.E）。

### 1.3 其余基底技术（摘要）

| 技术 | 出处分级 | fork 处置 |
|---|---|---|
| 多卡流水 stages（`--devices`，StageRuntime/StageLink） | ①/② 血缘（NInfer-3090 v0.12.0，Warlax） | 保留 |
| softmax attention 家族（D256 因果，bf16/int8/fp8/k8v4/nvfp4） | ① 基础 + ② Wallawalla47（INT8/NVFP4 fast prompt） | 保留 |
| QSA indexer / 稀疏注意力（qwen4_exp MixerKind） | ③（数学权威=transformers PR #48337） | 保留 |
| 分页 KV cache / EvictableKVPool | ①/③ | 保留 |
| GDN（gated delta net，recurrent/two-stage/ReplaySSM） | ① 上游（`8aa49883d`/`bdb0b27d6`）+ ② fla-org/flash-linear-attention 数学参考 | 保留 |
| MTP/DFlash1/EAGLE3/ReplaySSM 投机解码 | ①/③ | 保留 |
| CUDA Graph（decode_graph/graph_branch；TP 交换捕获合法化） | ① 骨架 + ② Wallawalla47（PDL）+ ③ | Graph 保留；PDL 不编译（sm_90+ 语义，Volta 构建天然排除） |
| 采样器/分片 top-k/linear_topk | ①（`1cf40f9ea`）+ ③ | 保留 |
| MoE：expert_tier/CPU 共享/专家并行 | ② Strata（Niko1221/Strata，MIT，`86dd954be` 移植）+ ③ | 保留（V100 16GB 正是 host/disk 专家目标场景） |
| 量化格式注册表/.ninfer v3 容器 | ①/③ + ② GGUF 块=ggml（MIT）字节兼容 | 格式层保留；NVFP4 A4/FP8 A8（Blackwell-only）路线不编译 |
| 构建系统架构门控与 stubs | ③ | 简化为 70 唯一；stubs 对 Volta fork 无意义 |
| 服务栈/结构化输出/tokenizer | ①/③ + ② 具名贡献 | 保留 |
| Arena/工作区（L0 基础设施） | ① Neroued | 保留 |
| 模型执行器结构（qwen4_exp 等 9284 行 executor） | ①/③ + ② 数学权威序（transformers>vLLM>llama.cpp>Strata） | 保留 |
| RoPE/hyper_connection/PLE/dynamic_grouped_conv/candidate_selector/不变注意力/PackGQA/LoopCD | ①/②/③ 混合（逐项见 base-techniques.md） | 保留 |

完整 26 项清单与 18 节机制细节：`research/base-techniques.md`（本调研工作区，含 13 条未决）。

---

## 二、v100xN 移植候选（逐项，含 TP2 判定）

谱系（NOTICE）：Neroued/ninfer @`feaf4dd` → wamansou/ninfer-tp2-1m（TP2+YaRN 1M）→
giocom/ninfer-3060X2 → geoffwatts/ninfer-v100（Volta kernel）→ tuxKOH/ninfer-V100X2 →
tuxKOH/ninfer-v100xN。

### A. gated_residual_w16（W16 hyper-connections）— **首批移植**

- **出处**：③ v100xN 原创为主；两 kernel 文件带 SPDX "Copyright contributors to the vLLM project"
  头，但仓库内无任何文档定位到具体 vLLM 源文件（可能是样板版权头）→ 归因存疑，Apache-2.0 兼容，
  移植时原样保留 SPDX 头。引入：`fa7dcf87`（2026-12-17 squash 发布）。
- **机制**：TP2 版（`gated_residual_w16_tp2.cu`，660 行）：hidden=2048、streams=4、latent_width=256；
  每 CTA 完成两个 8 坐标 latent 包；保留 Stage-4 原结合序（64 partials × 4 streams）控制漂移；
  NaN payload（0x7f7f）发布前规范化；先发布完整 residual tile 再做全流 RMS。rank 间经 peer buffer
  包级 push-poll + acquire/release。TP4 版（1921 行）64 CTA 六段流水线，暂不移植。
- **数值影响**：非无损（cli.md:274 "can change output and draft acceptance"）。
- **TP2 适用性**：**直接适用**（TP2 变体是一等公民）。门控：`--qwen4-hcx-w16` 要求
  `--volta-fast-decode` + 原生 MTP4（非 DFlash）+ 纯文本（vision 排除）+ prompt ≤2051 +
  `direct_peer_access()`（text_decoder.cpp:505-506，要求 SM70 direct NVLink——2×V100-SXM2 满足）。
- **集成落点**：移植 `gated_residual_w16_tp2.cu` + `gated_residual_w16.h` + `hcx_w16.py` 转换器；
  依赖 qwen4 专属权重格式链（w8g128→hcx_w16）与 HC 张量命名；peer buffer 布局需适配 ninfer-all
  的 tensor_parallel 抽象（0x7f7f sentinel、two-epoch 回收 vs ninfer-all mailbox 生命周期）。

### B. DFlash2 投机解码栈 — **走 qwen3_6 Megatron TP2 路线**

- **出处**：① 机制=1Cat compact communication（performance.md:93-98 明引 1Cat
  `sm70_dflash2_tp2_verifier.md`）+ inco.ai/HF drafter 概念（Qwen3.8-27B-DFlash2）；
  Megatron TP 划分为标准技术。时间线：qwen3_6 首版 `75b46835`→v3 `d08bf0cd`→TP2 化 `cee4328c`
  （neverclover，PR#24 `6e454d33`）→qwen4 TP4 版 `fa7dcf87`。
- **机制**：qwen3_6 TP2 路线（`dflash_impl.h` dflash_mlp_tp2）：gate_up 成对中间维切分
  （[17408,5120]/GPU）、silu_mul 本地、down 列切分、单次 128-bit packet allreduce_sum_to。
  qwen4 版为 TP4 四秩 companion（draft+selector 在 rank0，top-16 候选，verify logits 一次性
  gather 到 rank0）。
- **数值影响**：TP2 移植保留全部 256 IDs（固定 TP2 变化 <0.1%）；跨几何（TP2 vs TP4）非位一致。
- **TP2 适用性**：qwen4 资源路线 **TP4-only**（package.cpp:90 要求 device_count==4；
  text_decoder.cpp:390-391 throw "require TP4, chunk at least 8 and complete GPU KV"）。
  **TP2 改走 qwen3_6 Megatron TP2 DFlash2 路线**（已验证）。
- **集成落点**：以 qwen3_6 TP2 DFlash2 为模板重写秩拓扑，复用 `dflash2_qkv`/
  `dflash2_select_candidates` ops 与 E 的 rank0 gather 包。风险：qwen4 target_layers={20,24,28,32,36}
  特征抽取依赖 TP4 分层布局；mask_token/vocab 常量与 drafter 检查点绑定。

### C. volta_fast_decode — **TP2 主力加速档，首批移植**

- **出处**：① QPN=dnv2003/v100-skinny 改编 + TurboMind shift+rebias（Apache-2.0，经 1Cat）；
  ② 打包框架继承 ninfer。flag 定型 `3c30ab4a`/`e9509170`。
- **机制**：packed NVFP4 FP32 scale-after-K-reduction profile + packed MTP W8 arithmetic
  （加载时一次性预打包 5 个 QUASAR MTP W8 矩阵；width=1 用 FP32 split GEMV，width 3..8 形状特化
  QPN 分区 N5120:16、N7168/N17408:8）。qwen4 语境="NVFP4 FP16 activations/FP32 compute"。
- **数值影响**：**非无损，默认关闭**。25 点证据：min-cos 0.99883、max-KL 0.0019、25/25 argmax
  一致，但仅 9/25 通过近无损界（performance.md:1183-1190）。~198.1 tok/s（TP4 语境）。
- **TP2 适用性**：**直接适用**（准入=QUASAR SM70 TP2 Text/None/MTP；qwen4 侧 package.cpp:110
  允许 TP2/TP4）。
- **集成落点**：QPN kernel 自包含（checkpoint-native 布局），可整体移植；依赖 packed NVFP4 工件
  格式与 MTP W8 预打包加载路径；与 normal 路线的 per-group FP16 scaling 共存需保留双路径；
  数值界集成后重测。

### D. volta_long_attention + short-dense — **long-attn 首批；short-dense 随 W16**

- **出处**：③ 原创（Volta INT8 TC attention；survey 记 1Cat grouped-long 影响）。
  long-attn `6b86babd`→`861633e8`；short-dense 随 `fa7dcf87`（前两个带 vLLM SPDX 同款头）。
- **机制**：long-attn=完整历史 INT8 TC 注意力 kernel（`gqa_attention_decode_i8_tc_volta.cuh`，
  TP2/TP4，1..8 请求）；short-dense=selected-page/dense-head-local 短上下文稠密路径
  （`gqa_selected_page4_sm70.cuh`、`gqa_attention_selected.cu`）。
- **数值影响**：long-attn "floating-point output may differ"（cli.md:143）；short-dense 输出 ID
  与接受率可变（cli.md:276）。
- **TP2 适用性**：long-attn **TP2 直接**；short-dense TP2 仅当「text + W16 + MTP4 + fast decode」
  （package.cpp:112-116，device_count==2 强制 hcx_w16 且禁 vision）；row-prefill **TP4-only
  不适用**（文档说明即可）。
- **集成落点**：long-attn kernel 独立性强，优先移植；short-dense 依赖 A 先行；row-prefill 标注不适用。

### E. 融合 allreduce 包 — **只移植 epilogue，不搬传输层**

- **出处**：① 机制谱系=haohervchb/sglang-V100 one-shot push → 1Cat `custom_all_reduce.cuh`
  （survey:318、tp4.md:597-600）；③ 具体实现（UVA pull、三阶段编排、two-epoch）。
  TP2 移植 `e29c7456`+`cee4328c`（neverclover，PR#24）。
- **机制**：三阶段 pull 编排（inputs_ready → peer wait+pull/sum → combine/publish）；
  `pull_peer()`=cudaMemcpyAsync D2D over UVA（**故意不用 cudaMemcpyPeerAsync**——后者在 stream
  capture 内被拒，否则整个 TP decode 不可捕获，allreduce.cu:72-74）；包格式 80KiB 默认/TP2
  direct 640KiB（64 隐藏行）；two-epoch 推送；NaN payload 空槽；FP32 加法单次 round-to-BF16；
  rank0 broadcast（I32 ≤4KiB、BF16 ≤224KiB、DF2 特征块 [10240,T] 至 T64）。
- **数值影响**：TP2 packet 路径**按设计无损**（保留显式 BF16 和边界与原 norm 结合序，
  performance.md:1191-1196）；WSL2 路线输出完全一致；但 T9..64 batch 投影改变 T>32 结合序。
- **TP2 适用性**：**直接适用**（TP2 移植已完成并合格化：640KiB 包、cooperative published-norm、
  packet argmax、rank0 gather、DF2 特征广播均在 TP2 验证）。
- **集成落点**：ninfer-all 已有 tensor_parallel.cu + peer_preflight 覆盖传输层——**不整体搬
  allreduce.cu**，只移植融合 epilogue：① published-norm（allreduce+RMSNorm 单核）；② packet
  argmax；③ rank0 broadcast/gather 包格式；④ 投影发布→collective handoff 时序。风险：UVA pull
  与 ninfer-all 传输抽象对接；CUDA Graph 兼容；two-epoch/NaN-sentinel 与 mailbox 生命周期一致。

### F. MTP prefix reuse + TP2 cooperative decode — **直接适用**

- **出处**：③ 原创（`a7fb6342` 单行 message 无外部归因；扩展上游 prefix reuse 至 MTP/TP2）；
  cooperative 机制源头 1Cat/sglang-V100（① 间接）。`bf3f50cd`（tuxKOH）合格化。
- **机制**：MTP prefix reuse=MTP 草稿/目标共享前缀 KV 跨请求复用（TP2 语境，配合 YaRN 1M 谱系）；
  cooperative decode=两秩协作 published-norm 融合解码（各秩发布本地归约副本，融合核内 sum+norm+
  发布，省独立 allreduce→norm 两趟）。
- **数值影响**：bf3f50cd "preserve registered formats"=保持注册格式保真合格；cooperative-norm
  保留显式 BF16 和边界。
- **TP2 适用性**：**直接适用**（两者本就是 TP2 特性）。
- **集成落点**：prefix reuse 依赖请求计划层结构，ninfer-all 若有对应层可移植策略层；cooperative
  decode 随 E 的 epilogue 移植。

### G. GDN 融合（Volta W8 投影/record/conv/FP16 image）— **随上游 GDN 套件评估**

- **出处**：② 上游 ninfer 谱系（ReplaySSM `bdb0b27d`、fused gdn control `c31b9dc2`、fp8 gdn input
  `47dbfa10`，均 Neroued）；③ v100xN Volta 扩展（`volta_w8_native.cu`、record_batch `fa7dcf87`）；
  FlashQLA/fla-org 仅 A 级**参考**（survey:432-433，无代码归因）。
- **机制**：gdn_input_proj TP2 split 形态；Volta W8 原生路径在投影内直接形成 FP16 image
  （`__half image[8]`/`__float2half_rn`）；record/norm B1..8 用 per-request/head resettable
  completion counters（**用户所称 "last-CTA record/norm fusion" 未在代码中定位到同名实现**，
  如实标注，见未决 #2）；gated-norm FP16 image=BF16→FP16 一次性转换供 packet 投影消费。
- **数值影响**：设计目标保持 FP32 recurrence/BF16 record 原语义；FP16 image 属受控精度路径。
- **TP2 适用性**：**直接适用**（GDN 基础 ops 上游即 TP2；replay 槽 32/ranks 天然适配 TP2）。
- **集成落点**：ninfer-all 已含 GDN 套件 → 只需补 Volta W8 原生投影与 FP16 image 路径。

### H. WSL2 mapped-host packets — **仅作无 P2P 回退**

- **出处**：③ 原创（`e9509170`，无外部归因；mapped pinned host mailbox + system fence 为标准技术）。
- **机制**：`HostPackets::Auto` 当且仅当 kernel_release 含 "WSL2" && !direct_peer_access &&
  device_count==2；每秩 2×kPacketMaxBytes pinned host 内存；`__threadfence_system()` 保证可见性；
  探针工具 `wsl_transport_probe.cu` 独立合格化。
- **数值影响**：**输出完全一致**；小归约 70→136 tok/s（docs/wsl/README.md:47-48）。
- **TP2 适用性**：构造上 TP2-only。裸金属 NVLink 走 P2P 主路线，此项仅作 VM/WSL/无 P2P 回退。
- **集成落点**：随 E 评估；ninfer-all peer_preflight 可扩展 HostPackets 等价物（自动探测）。
  裸金属上不应误启用（Auto 判定已含 kernel_release 检查）。

### I. CLI flag 门控体系 — **移植为 opt-in 模式**

v100xN 的 5 个 flag 门控（package.cpp:85-160、text_decoder.cpp、options.cpp:143-150,228-239）
是「非无损技术默认关、显式开启」的成熟模式，ninfer-volta 直接采用：
`--qwen4-hcx-w16`、`--volta-fast-decode`、`--volta-long-attention`、dflash 资源门控、
packed 工件门控。被门控技术各自影响见上。

---

## 三、TP2 可用 vs TP4-only 清单

**TP2 可用（移植优先级序）**：
1. volta_fast_decode（C）— TP2 主力加速档
2. gated_residual_w16_tp2（A）— 需 direct NVLink + fast decode + 原生 MTP4 + 纯文本
3. volta_long_attention（D）— kernel 独立，优先
4. TP2 packet/cooperative decode epilogue（E+F）— 只移植 epilogue
5. MTP prefix reuse（F）
6. short-dense（D）— 依赖 A（text TP2 W16 MTP4）
7. qwen3_6 Megatron TP2 DFlash2（B）— 替代 qwen4 TP4 路线
8. WSL2 mapped-host（H）— 仅回退
9. GDN Volta W8 投影/FP16 image（G）— 随上游套件

**TP4-only（对 TP2 fork = 适配或文档说明不适用）**：
- DFlash2 资源（qwen4 版）、df2_long_context、row_prefill、mtp4_early_verify、
  MTP4 draft/target dense attention、long MTP4、max_concurrency>1
- 处置：row_prefill/df2_long_context/long MTP4 → 文档标注不适用；DFlash2 → 改走 qwen3_6
  Megatron TP2 路线；其余 → 暂不移植，将来 TP4 时再议。

---

## 四、冲突消解策略（用户指令：留一个评估先进的，或参数化适配不同模型）

ninfer-all 基底与 v100xN 候选之间存在三处技术冲突，消解如下：

### 冲突 1：TP 归约实现（ninfer-all tensor_parallel vs v100xN allreduce.cu）

- **现状**：ninfer-all 有三传输四形态 + 启动实测选最快（成熟、已合格化、CUDA Graph 兼容）；
  v100xN allreduce.cu 是 TP4 设计的三阶段 pull 编排（UVA D2D、two-epoch、640KiB 包）。
- **消解**：**保留 ninfer-all 传输层为默认**（评估更先进：启动实测选择、peer_preflight、
  已有多卡合格化）；v100xN 只移植**融合 epilogue**（published-norm/packet argmax/rank0 gather），
  作为 ninfer-all reduce 阶段的可选融合核。两实现不共存于同一路径——epilogue 经 ninfer-all
  契约对接，不引入第二套 mailbox。
- **参数化**：融合 epilogue 经 `--tensor-parallel` 既有路径自动选择，无需新 flag；若实测
  epilogue 在某种拓扑回退，保留非融合路径为默认。

### 冲突 2：NVFP4 GEMM 数值路线（ninfer-all QPN A16 normal vs v100xN fast-decode profile）

- **现状**：ninfer-all QPN 走 per-group FP16 scaling（normal 路线）；v100xN `--volta-fast-decode`
  走 FP32 scale-after-K-reduction + packed MTP W8（非无损，9/25 近无损）。
- **消解**：**双路径共存，参数门控**——normal 路线为默认（无损规则）；fast-decode profile 为
  opt-in（`--volta-fast-decode`），文档明示数值界。这正是 v100xN 自身的模式（默认关），
  也符合 ninfer 工程规则「非无损必须显式开启 + 文档例外」。
- **参数化**：flag 语义与 v100xN 对齐（同名 `--volta-fast-decode`），降低迁移认知成本。

### 冲突 3：W16 hyper-connections 精度路径（BF16/FP32 参考 vs FP16 MMA）

- **现状**：ninfer-all 基底按 FP32/FP64 oracle 规则要求无损默认；W16 TP2 是 FP16 MMA 路径
  （非无损，改变输出与 draft acceptance）。
- **消解**：**W16 作为 opt-in 权重格式链**（`hcx_w16` 工件 + `--qwen4-hcx-w16`），默认工件
  不走 W16；W16 路径配独立 oracle 对照（FP32 参考前向），接受率/输出漂移在文档记录。
  不删除任何基底路线——W16 是新增可选档，不是替换。
- **参数化**：沿用 v100xN 门控组合（fast decode + 原生 MTP4 + 文本 + prompt≤2051 + direct NVLink），
  在 ninfer-volta 的 package 层复现同样准入检查。

**总原则**：凡「评估更先进」者留为默认（传输层、normal GEMM、无损基底）；凡「非无损/改变输出」
者一律 opt-in + 文档例外 + 独立 oracle（fast-decode、W16、long-attention、DFlash2 跨几何）；
两套同类实现不共存于同一路径，避免维护分叉。

---

## 五、未决问题与风险（如实记录）

1. **W16 的 vLLM SPDX 头无法确证**：归因存疑（可能样板头），Apache-2.0 兼容，移植时原样保留。
2. **"last-CTA record/norm fusion" 未定位**：用户措辞在 v100xN 代码中无同名实现；最接近的是
   record/norm B1..8 resettable completion counters（performance.md:410-413）。若该措辞来自
   1Cat `gdn_verify_sm70.cu`，属外部参考而非 v100xN 实现。整合时按 completion-counter 形态处理。
3. **qwen4-35B-A3B 在 2×16GB TP2 的显存可行性未验证**：package.cpp 允许但无文档基准
   （release 矩阵为 TP4）。**整合前必须实测权重+KV 驻留**；W16 TP2 支持是能力声明而非性能承诺。
4. **W16 TP2 性能数据缺失**：docs 只声明 TP2 text-only 能力；~198.1 tok/s 均为 TP4/qwen3_6 语境。
5. **1Cat-vLLM 本体未直接核验**：所有 1Cat 归因转引自 v100xN docs/survey；组织名两处不一致
   （1CatAI vs 0ics-srls）。移植经 v100xN kernel 间接获得，不直接拉 1Cat 源码。
6. **QPN 三姊妹未移植**：q4/w8/fp8 的 volta_qpn 只在 v100xN；ninfer-all 只有 NVFP4 一支。
   若 qwen4-35B-A3B 需要 W8 投影，评估是否补移植（v100xN `volta_w8_native.cu` 等）。
7. **v100-skinny 许可证文件在 ninfer-all 缺失**：third_party/licenses/v100-skinny.txt 存在于
   v100xN（MIT），ninfer-all 遗漏。fork 应补入该许可证文件。
8. **nvfp4_prepack_qpn_sm70 无调用方**：ninfer-all 内为 dead code（"has no caller yet"）；
   v100xN 有预打包加载路径。移植 fast-decode 时评估是否激活。
9. **commit 信息量低**：v100xN 多数 commit 单行标题；`fa7dcf87` 为 358 文件 squash，掩盖开发
   过程。出处判定主要依赖 docs 与代码头注释（已逐项标注证据）。
10. **构建主机无 GPU**：所有移植只能编译验证；运行时声明必须限定范围。qwen4-35B-A3B TP2
    显存实测需在 2×V100 主机（mikko）进行，超出当前构建环境。
11. **ninfer-all 的 TP git 谱系与 v100xN 线是否同源未核实**：两线 TP 各自独立演进；移植时
    以 ninfer-all 契约为准，不假设 v100xN 的 rank 语义可直译。
12. **rk8v4/rk4v4/rk4v4-e8/rk2v4-e8/k8v4 精确语义未逐一核实**：格式存在与路线已核实，逐位
    布局未读 codec 源码；涉及 INT8 attention 移植时需先补读。

---

## 六、整合顺序（依 TP2 优先级与依赖）

1. **版本标识**（已完成）：Ninfer-volta v0.1.0 build 日期-序号；VERSION 文件记录改动。
2. **架构裁剪**（已完成）：sm_70 唯一；CMake 门控简化。
3. **W16 TP2**（A）：kernel + 转换器 + package 门控；独立 oracle 对照。
4. **volta_fast_decode**（C）：QPN fast-decode profile + packed MTP W8；双路径共存。
5. **long-attention**（D）：INT8 TC kernel 独立移植。
6. **融合 epilogue**（E+F）：published-norm/packet argmax/rank0 gather 对接 ninfer-all TP 契约。
7. **DFlash2 TP2**（B）：qwen3_6 Megatron 路线模板。
8. **MTP prefix reuse**（F）+ **short-dense**（D，依赖 3）。
9. **WSL2 回退**（H）+ **GDN Volta W8**（G，随上游套件评估）。
10. **README/文档收尾**：每落地一项更新 V100-sources 表；未决问题逐条销账或持续标注。

每步完成后运行 `scripts/volta-bump-version.sh` 递增改动计数（VERSION 文件），构建号自动更新。