#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// In-place, load-time permutation from the portable NVFP4 artifact layout to the fragment order
// consumed by Volta QPN2. The payload size is unchanged and no transformed copy is retained.
//
// Who may call it: a weight whose every consumer is the QPN family (the Volta QPN2 GEMM and its
// batch sibling), because those are the only routes here that read the prepacked image. Every
// other route in this fork reads the checkpoint-native layout -- the W4A4 route, the SIMT A16
// routes, the FP32 tensor-parallel partial sum -- and the QPN family itself declines a geometry
// or a token count it does not cover (it admits t <= 32 on its own geometries), so a projection
// read at prefill's token count reaches a native-layout route whatever the loader did.
//
// The artifact loader therefore must not prepack: a projection is read at every token count, so
// no loader-side promise can hold. The artifact stays in the checkpoint-native layout and the
// QPN family's native-layout kernel (nvfp4_volta_qpn_gemm_kernel, which permutes the
// activations in registers instead) serves it. The reference line (v100xN) can prepack at load
// because its consumers -- the QPN family and the CUTLASS sm_70 route -- are both prepack-aware;
// this fork has no CUTLASS sm_70 route.
//
// validate_nvfp4_weight accepts only QuantLayout::BlockScaleK16M128x4, so a prepacked weight
// that reaches an Op is refused loudly instead of being read as scrambled bytes.
void nvfp4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream = nullptr);

} // namespace ninfer::ops::detail
