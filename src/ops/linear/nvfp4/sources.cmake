target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_format.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_int8_grouped.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_int8_fused_norm_quant.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_w4a4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_a4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_general.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_general_a4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_dispatch_unified.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n14336_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n14336_k5120_unified.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n16384_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n16384_k5120_unified.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n34816_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n34816_k5120_unified.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k6144.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k6144_unified.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k17408.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k17408_unified.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n8192_k4096_unified.cu"
)

# The Blackwell TMA units (nvfp4_a4_tma.cu, nvfp4_w4a4_tma.cu) compiled into the 120a-only non-RDC
# archive in the parent engine; that archive does not exist here and the files are not compiled.

# SM70 NVFP4 tensor-core QPN decode route: the small-T QPN2 kernel, its batch (contiguous-output,
# prepacked) sibling, and the load-time permutation that produces the QPN weight image. They carry
# sm_70 m8n8k4 PTX; ninfer-volta builds 70 only, so they are always part of this build.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_volta_qpn_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_volta_batch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4_prepack_sm70.cu"
)
