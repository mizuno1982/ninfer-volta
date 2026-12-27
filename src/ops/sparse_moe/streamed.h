2-value blocks repeats the scale |
| `U81_1` (TernaryNet: 81 levels, -40 to 40) | `Q8_0` | the same, codes of eight bits |
| `F8_E4M3` | BF16; an n-gram or Engram table as `fp8_e4m3fn_row_fp16` rows | BF16 holds every finite E4M3 value; a table row keeps its codes with a scale of one, about half of BF16's bytes |

Agention's six trellis types, `TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6` and `TQP7` (1.625 to 3.625 bits a
value), hold the routed experts of its Gyro releases of Qwen3.8-Flash-Next ([Gyro
GGUFs](https://iamwavecut.github.io/ninfer-all/docs/qwen3-8-flash-next.html#gyro-ggufs)). They are stored as they are and run in routed experts
only, on the vector and the matrix kernels and the CPU.

TernaryNet's `T3_2` (512 ternary values in four groups of 128, each group times an entry of a fixed grid
of scales; 1.6875 bits a value) and `P5_1` (128 values from -2 to 2 and a binary16 scale; 2.5 bits)
hold the routed experts of its `T-*` releases ([T-Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/qwen4-conversion.html#from-ternarynets-ggufs)). They
run in routed experts only. One bank mixes the two: an expert's pointer tells which type its blocks have,
and one kernel launch computes both.

An NVFP4 matrix may have a factor of its own beside it (`<name>.scale`; one an expert for a routed
bank), as in the NVFP4 GGUFs of [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#converting), Inkling 2 Mini and Muse Glimmer.
The products apply it in FP32: a matrix's to its sums before the epilogue, an expert's gate and up
factors before SwiGLU and its down factor with the route weight. The recipes of the other families
stop at a factor other than 1.

`Q8_1`, `Q8_K`, `I16` and `F64` tensors stop the conversion with their name: llama.cpp has no product
for weights of these types. A format being supported does not add a model architecture: the GGUF must
be of a [supported model](https://iamwavecut.github.io/ninfer-all/docs/models.html).

## Products

The [scaled Hadamard path](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#scaled-hadamard-projections)
takes Muse Glimmer's `TQ1_G` blocks (256 trits, sixteen gains and two logarithmic scales
in 58 bytes), `Q8_0`, `Q4_0` and `Q4_1`. Its transformed activations and products are FP32.

Each ordinary GGUF product quantizes its BF16 activation to ggml's `q8_1` numbers, one scale and one sum per 32
values, as llama.cpp does, and accumulates in FP32; the weights' represented values are exactly
those of `ggml-quants.c`. The vector kernel stores both in binary16, as does the matrix kernel for
the types whose products read the sum (Q4_K, Q5_K, Q4_1, Q5_1 and IQ1_S among them): a 32-value block whose
largest magnitude passes 127 × 65,504 (about 8.3 million) overflows such a scale, and one whose sum
passes 65,504 overflows the sum. Flint's routed SwiGLU
products reach the second limit, so its executor scales them ([F16 activation
sums](https://iamwavecut.github.io/ninfer-all/docs/flint.html#f16-activation-sums)). With
[`--gguf-shared-scales`](https://iamwavecut.github.io/ninfer-all/docs/maintainer/quality-trade-experiments.html#shared-activation-scales) (lossy, off by default) the 128 values of a block share one scale in
dense products of more than 64 columns.

- **Up to eight columns** (decode, speculative verification, small batches; `PTQ1_0` up to 20 on
  sm_80 and newer), the vector kernel
  (`src/ops/linear/gguf/ggml_bridge_vec.cuh`) decodes each 32-value slice of a row once into int8
  words and dots it with every column. A warp owns two rows (four in routed expert products whose
  slices are not a whole number of 32): lane `l` adds slices `l`, `l + 32`, ... and the warp then
  sums its lanes. When
  a row's slices are not a whole number of 32, the rows' last slices spread over all lanes and
  each product returns to the lane that adds it, so the sums keep their bits while no lane waits
  idle (every format but `Q2_K` and `IQ2_XS`, whose slices keep to the lane loop). The 4-bit codes
  of `IQ4_NL`, `IQ4_XS`, `NVFP4` and `MXFP4` select thei