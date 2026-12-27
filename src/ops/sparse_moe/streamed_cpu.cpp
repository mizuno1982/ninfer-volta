r the codes are stored at
  the widths where that is faster than putting them back into value order, which depends on the
  format and on the architecture (`kOrderedRows`); both forms give the same bits. A `[gate; up]`
  pair of one type is one launch that writes `silu(gate) * up`. A layer's separate products of one
  input format (Inkling's query, gate, relative, key and value rows; Gemma 4's and Flint's query, key and value parts; the Qwen3.8-27B's
  5120-wide inputs) share launches of up to four products and 10 blocks per SM by block type, K and
  row size, whatever products of other types lie between them, each product's rows computed as
  alone, so the outputs are the same bits. Below sm_90 the products at the 27B's widths (K = 5120,
  6144, 10240 and 17408) in `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_K` and
  `Q4_K` take kernels compiled for their K; on sm_90 and newer the kernel of a runtime K is faster
  and takes them (there the compiled `IQ3_XXS` kernel at K = 17408 holds 248 registers a thread, two
  blocks per SM). On an RTX 5090, greedy decode of the 27B in IQ3_S went from 108.3 to 109.3-109.4
  tok/s, both orders, with the same tokens; at the runtime K an RTX 4090 ran 68.4-68.8 against 69.4
  and an RTX A5000 45.1 against 46.3-46.5. On an RTX 5090, greedy decode of the 27B in IQ3_S ran
  105.9 tok/s with only neighbouring products sharing and 106.7 with these launches, Inkling 2 Mini
  224.3 and 226.0, in both orders; Gemma 4 26B-A4B ran 439.0 and 439.1 (438.8 in the reverse order),
  and Flint 422.1 and 421.9 (421.7). In a graph captured on an sm_90+ device the launches
  of one input's groups run as parallel branches of the graph, the group of fewest rows first; below
  sm_90 they keep their order, since an RTX 3090 ran Inkling 2 2.6% and 4.0% slower with branches.
  On an RTX 5090, greedy decode of the 27B in IQ3_S went from 105.7-106.1 to 107.9 tok/s and
  Inkling 2 Mini from 224.0 to 226.2-226.4, both orders, with the same tokens; Ternary Bonsai 2.5
  27B ran 189.0-189.1 either way. A Qwen3.5-core GDN layer's output gate (`z`) products that read
  the norm's `q8_1` take a branch of the captured graph on every architecture
  (`core/graph_branch.h`): the branch forks from the start of the layer's query, key and value
  products and joins before the gated norm, so they run beside the convolution and the recurrence.
  Greedy decode of the 27B in IQ3_S went from 108.4 to 109.9-110.0 tok/s on an RTX 5090, from
  69.0-69.3 to 69.8-70.2 on an RTX 4090 and from 46.8-46.9 to 47.4 on an RTX A5000, both orders,
  with the same tokens with and without MTP drafts; Ternary Bonsai 2.5 27B went from 78.4 to
  79.0-79.1 on the A5000 and from 189.9-190.0 to 189.6 on the 5090, and Qwen3.6-35B-A3B's groupwise
  artifact ran 435.8-436.0 either way on the 5090. The attention layer's gate products that read
  the norm's `q8_1` take a branch the same way: it forks from the start of the query, key and value
  products and joins before the attention, which applies the gate, so they run beside the query
  and key norms and the rotation. Greedy decode of the 27B in IQ3_S went from 47.3-47.4 to
  47.5-47.7 tok/s on an RTX A5000 and from 108.7 to 108.9 on an RTX 5090, Ternary Bonsai 2.5 27B
  from 79.0-79.2 to 79.3-79.4 on the A5000 and from 185.2 to 186.5 on the 5090, with the same
  tokens; an RTX 4090 ran the 27B 70.0-70.2 either way, and Qwen3.6-35B-A3B's groupwise artifact
  ran 435.9-436.0 on the 5090. Qwen3.8-Flash-Next quantizes its GDN input
  inside the projection and keeps its order. `PTQ1_0` has kernels of its own: its bytes hold five
  values that lie 16 (or 8) apart, so a slice's eight words come from different bytes and digits in
  each slice. One column (up to eight before sm_80) takes the lane kernel
  (`src/ops/linear/gguf/ggml_bridge_ptq1.cuh`): a lane takes whole 128-value blocks and walks their
  digits in value order, two rows share each activation load, and 8 lanes take a pair of rows, 16 or
  32 when a product's row pairs would fill fewer than six warps an SM or a lane would walk more than
  12 blocks (the 27B's down product, 5120 rows over K = 17408, takes 35.8 µs at 16 lanes and 41.0 µs
  at 8 on an RTX 3090). It reads its `q8_1` activation transposed, in the order of PrismML's kernel:
  value `e` of a 128-value block lies in plane `e / 16`, so the lanes of a row pair read neighbouring
  16 bytes, and each 32-value slice keeps its scale beside its sum as an exact 16-bit integer. On
  sm_120 each slice loads its own scale and sum; older cards load a block's four at once. On sm_80 and
  newer, 2 to 20 columns take the integer tensor cores
  (`src/ops/linear/gguf/ggml_bridge_ptq1_tc.cuh`): a warp multiplies 16 or 32 rows (or 16 gate rows
  and their 16 up rows) by up to three 8-column tiles with `mma.m16n8k32.s8`, each lane reading three
  of a block's seven words and placing their values in the k slots it shares with the activation's
  bytes, and the eight warps of a block split the rows' blocks, their sums added in warp order. Each
  slice's dot is an exact integer in both kernels, and within a kernel a column's sum does not
  depend on the other columns; the two kernels add a row's blocks in different orders, so a
  verification call's sums may differ from a decode call's in their last bits.
  On sm_80 and newer, the device profile can select `gguf_vector/ptq1_0` for one to 20 columns. Its
  `staged` schedule copies single-column weights into shared memory with `cp.async`. Tensor
  cores use a register ring for one tile and shared memory for two or three. Both schedules
  keep the same reduction order. The RTX 3060 profile uses this schedule through 16 columns.
- **Routed experts of 9 to 32 tokens.** A verification or decode pass of Flash-Next-family models
  with device experts runs them in one call with the bits of calls of eight tokens
  ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#experts-of-9-to-32-columns)).
- **Routed experts of two to eight tokens.** A call of at most 128 pairs runs its down products, and
  its gate and up products but `Q8_0`'s (and `IQ4_NL`'s past four tokens), in one block a
  multiprocessor (`moe_shares_kernel`): the warps of the launch share the call's experts and rows
  evenly, and each decodes four rows of an expert once for all of its tokens. On sm_80 and newer,
  `NVFP4` rows reach the warp through shared memory: while a warp decodes four rows, `cp.async`
  copies its next four into a two-slot ring, 16 bytes a lane, where the format's 36-byte blocks
  leave the words of a lane unaligned for wide loads in place. Its down products of one token take
  this form too, where the ring fits the block's shared memory. Qwen4-35B-A3B's, Qwen3.8-Flash-Next's and, in calls of 2 to 8 tokens, Gemma 4
  26B-A4B's and Flint's device experts take grouped kernels that also quantize their middles once
  ([expert kernels by width](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#expert-kernels-by-width)). One token's other products
  keep a block per expert: even shares decoded Gemma 4 26B-A4B at 451.6 tok/s against 457.9 and
  Flint at 444.7 against 451.6 on an RTX 5090, and Gemma 4 26B-A4B at 207.7 against 210.1 on an RTX
  3090 with its rows through the ring. The sums keep their bits in every form. Inkling 2's down
  products on an RTX 3090 (December 12, 2026), µs, before and after the ring: 24.4 and 22.4 at one
  token, 34.5 and 31.2 at two, 50.2 and 46.5 at four; it decoded 118.2 tok/s and 119.4 without
  drafts, 169.3 and 170.2 with DSpark. `IQ4_NL`'s products at four tokens kept their time through
  the ring (48.8 and 48.9), so the other formats load in place. One layer's gate and up + down
  products on an A40 (300 W, December 8, 2026), µs, before and after the even shares:

  | Tokens | Inkling 2's widths, NVFP4 | DeepSeek-V4.1's widths, IQ1_M and IQ2_XXS |
  |---|---:|---:|
  | 2 | 96.1 + 57.8, 91.6 + 53.4 | 152.3 + 103.3, 150.5 + 88.6 |
  | 4 | 164.6 + 106.6, 160.2 + 90.8 | 371.7 + 251.0, 323.3 + 178.6 |
  | 8 | 342.9 + 254.3, 300.3 + 166.3 | 819.7 + 449.4, 458.0 + 272.0 |

  `IQ4_XS` gate and up products at Inkling 2's widths are slower at three and four tokens (131.3 to
  134.7 and 151.0 to 157.7) and faster at eight (246.4 to 240.8).
- **More columns** (prompts) take llama.cpp's integer tensor-core kernel (`mul_mat_q`, vendored
  in `third_party/ggml-quants` under its MIT license with the changes its `README.ninfer.md`
  lists) with its Ampere tile table; `PTQ1_0` takes it with a tile loader that expands each
  block to int8 values -1, 0 and 1 and reads the scale from its last word in the same pass.
  The four 32-value products share one scale on tensor cores. DP4A keeps four copies.
  Each product applies the weight scale before the activation scale. For `Q2_K`, `Q3_K`, `IQ1_S`,
  `IQ1_M`, `IQ2_*` and `IQ3_*` a block starts the loads of its next weights while it multiplies the
  current ones, at the tile widths and architectures where that measured faster, and looks up the
  codebooks of the `IQ` formats in shared memory. The sums keep their bits. An `IQ3_XXS` matrix of
  39,936 rows and 6,656 columns (Muse Glimmer's gate and up), µs without and with this form,
  December 22, 2026:

  | GPU | 16 tokens | 1,024 tokens |
  |---|---:|---:|
  | RTX 5090 | 133, 91 | 1,668, 1,455 |
  | RTX 4090 | 231, 180 | 2,323, 2,099 |
  | RTX 3090 | 304, 244 | 5,271, 4,920 |
  | RTX 2080 Ti | 563, 475 | 10,400, 9,400 |
  | Tesla V100 | 504, 450 | 15,214, 14,420 |
  | Tesla P40 | 1,110, 998 | — |

  Muse Glimmer IQ3_XXS with 15 DFlash2 drafts a round and `--no-draft-probes`, greedy, tok/s without
  and with it, the replies the same:

  | GPU | C++ queue | Recurrence | Story | 8,191-token summary | First token of it, s |
  |---|---:|---:|---:|---:|---:|
  | RTX 5090, 575 W | 225.5, 253.0 | 470.2, 528.1 | 111.6, 125.5 | 141.8, 157.5 | 1.98, 1.91 |
  | RTX 4090, 450 W | 176.8, 202.7 | 279.6, 321.1 | 78.3, 90.2 | 90.4, 102.5 | 2.47, 2.35 |
  | RTX 3090, 350 W | 100.0, 111.9 | 185.5, 207.5 | 46.6, 52.4 | 54.3, 59.6 | 6.00, 5.71 |

  Rounds of up to eight rows take the vector kernels and kept their speed.

  On the RTX 30 series and the other `sm_86` cards a dense product whose columns leave 1 to 64 past
  whole 128-column tiles computes the rest in a second launch with a narrower tile, where the matrix
  is large enough (24 million weights for up to 32 columns, 80 million above). Products of 39,936
  by 6,656 on an RTX 3090, December 23, 2026, µs without and with it:

  | Format | 129 columns | 160 columns | 192 columns |
  |---|---:|---:|---:|
  | `IQ3_XXS` | 1,148, 791 | 1,074, 905 | 1,084, 973 |
  | `IQ2_S` | 1,363, 946 | 1,365, 998 | 1,378, 1,114 |
  | `Q4_K` | 1,201, 869 | — | 1,206, 1,007 |

  Muse Glimmer IQ3_XXS there reached the first token of a 169-token prompt in 0.182 s instead of
  0.203; prompts of 225, 4,066 and 63,994 tokens kept their time within 2%. An RTX 4090 gained in few
  formats and lost up to 34% in `Q8_0`, so other architectures keep one launch. The sums may differ
  in their last bits from one launch's.

  `IQ1_M` and `MXFP4` have no such kernel for
  dense matrices, whose products of up to 64 columns take the vector kernel in groups of eight and
  wider ones dequantize to BF16 and run cuBLAS. A dense matrix of any format whose rows are no whole
  number of the kernel's 128-row tiles (Qwen4-35B-A3B's Gated DeltaNet a and b projections, 32
  rows) takes the same route. Routed experts in `IQ1_M`
  take that kernel with NInfer's tile loader for the format once a call routes more than 16 rows to
  each expert on average for gate and up products and 6 for down products, the vector kernel in
  groups of eight columns below that and always on Volta (`--iq1m-experts`,
  [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#iq1_m-experts-in-prompt-chunks)).
- **NVFP4 activations on Blackwell.** On a card that runs the 120a code (the RTX 50 series and the
  RTX PRO Blackwell cards), the matrix kernel of NVFP4 routed experts (Inkling 2's UD builds,
  Edge0's NVFP4 latent experts) takes NVFP4 activations and multiplies on the FP4 tensor cores
  (W4A4, the vendored kernel's `GGML_PREC_Q4` tiles) instead of taking `q8_1` on the integer ones;
  calls of up to eight tokens keep the vector kernels and `q8_1`. Each activation column takes the
  factor amax / 1536 of its largest magnitude, and each 16 values the E4M3 scale that maps their
  largest magnitude to 6 or the one that maps it to 4, whichever reconstructs them with the smaller
  sum of absolute errors: the rule of the NVFP4 checkpoints these experts come from (vLLM's
  `fouroversix_mae`). llama.cpp's rule (the factor amax / 2688; of the E4M3 code of the group's
  largest magnitude over 6 and the codes one and two steps from it, the one with the smallest
  squared error) gave Inkling 2 UD-IQ4_XS a perplexity of 6.487822 against this rule's 6.481974
  and `q8_1`'s 6.461859 over the first 40,960 bytes of WikiText's `00.txt` on an RTX 5090.
  `--nvfp4-w4a16` and `--nvfp4-w4a8-int` keep `q8_1`. On an RTX 5090 it prefilled a 12K-token
  prompt of Inkling 2 UD-IQ4_XS at 11.3k instead of 9.96-9.97k tokens/s
  ([Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs), [Edge0](https://iamwavecut.github.io/ninfer-all/docs/edge0.html#perplexity)).
- **NVFP4 device banks in decode calls.** A decode or verification call of up to eight tokens over
  device banks whose gate, up and down are NVFP4 (Qwen4-35B-A3B's
  [NVFP4 conversions](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-a-modelopt-nvfp4-checkpoint)) multiplies on the BF16
  tensor cores of sm_80 and newer cards (`src/ops/moe_experts/moe_experts_nvfp4_tc.cu`). An NVFP4
  weight, its E2M1 code times its block's E4M3 scale, is a BF16 value exactly, so the kernels form
  the stored weights as BF16 operands and multiply them by the BF16 inputs and middles as they
  are: no activation is quantized, and a row's sum is the tensor cores' FP32 sum of exact
  products. An expert's multipliers, SiLU and the per-pair rounding into the fixed-point sum are
  the integer kernels'. Each tensor-core operand pairs the two codes in one stored byte to keep
  the FP32 reduction order. The RTX 50 series converts each byte directly. On sm_80 through sm_89
  the kernels expand each byte to a BF16 pair with integer operations and multiply its block scale
  into both values. CPU threads do not reproduce these sums, so host and disk
  banks keep the vector kernels and `q8_1`, which `--nvfp4-w4a8-int` selects for device banks too.
  This form belongs to the Flash-Next expert kernels; Inkling 2's NVFP4 experts and Edge0's latent
  ones keep their vector kernels ([measurements](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#an-nvfp4-checkpoint)).
- **Routed experts in decode and verification calls of 9 to 64 columns** (DeepSeek-V4.1, and Gemma
  4, Flint and Inkling 2 host or disk experts the device cache does not hold entirely, serving more
  than eight requests or verifying more than eight draft rows) take the vector kernel, two of an
  expert's columns a pass (`gguf::moe_columns`; the Flash-Next family's vector pairs too): few of
  such a call's pairs share an expert, and over eight pairs of formats and shapes on an RTX 3090,
  4090 and 5090 a product at two columns took a median of 0 to 2% longer than at its best number, at
  eight 10 to 49%. Gemma 4, Flint and Inkling 2 take that kernel whenever the CPU computes a share
  of the layer's misses (the default; `--expert-dma-share 1` turns the share off). DeepSeek-V4.1,
  and the others without that share, take it where it is no slower than the matrix kernel: a route
  table fitted on an RTX 3090 at eight columns a pass (`gguf::moe_vector_call_pays`) gives the
  vector kernel's time over the matrix kernel's for the format, the expert shape, the call's pairs
  and the layer's experts, and the call takes the vector kernels when the gate-and-up and down
  ratios weighted by their weights' bytes come to at most 1. DeepSeek-V4.1 compares each product by
  itself and takes the vector kernels only where no product is faster on the matrix kernel (`IQ1_M`
  by the row limits above). Other cards take the RTX 3090's table. A host or disk call on the vector
  kernels leaves part of its misses to the CPU share, also one that routes to half the layer's
  experts or 