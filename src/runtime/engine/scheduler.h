og2_weight_denom);
        slice_param->delta_chroma_weight_l0[i][0] = sh->chroma_weight_l0[i][0] - (1 << sh->chroma_log2_weight_denom);
        slice_param->delta_chroma_weight_l0[i][1] = sh->chroma_weight_l0[i][1] - (1 << sh->chroma_log2_weight_denom);
        if (!is_rext) {
            slice_param->luma_offset_l0[i] = sh->luma_offset_l0[i];
            slice_param->ChromaOffsetL0[i][0] = sh->chroma_offset_l0[i][0];
            slice_param->ChromaOffsetL0[i][1] = sh->chroma_offset_l0[i][1];
        }
    }

    if (sh->slice_type == HEVC_SLICE_B) {
        for (i = 0; i < 15 && i < sh->nb_refs[L1]; i++) {
            slice_param->delta_luma_weight_l1[i] = sh->luma_weight_l1[i] - (1 << sh->luma_log2_weight_denom);
            slice_param->delta_chroma_weight_l1[i][0] = sh->chroma_weight_l1[i][0] - (1 << sh->chroma_log2_weight_denom);
            slice_param->delta_chroma_weight_l1[i][1] = sh->chroma_weight_l1[i][1] - (1 << sh->chroma_log2_weight_denom);
            if (!is_rext) {
                slice_param->luma_offset_l1[i] = sh->luma_offset_l1[i];
                slice_param->ChromaOffsetL1[i][0] = sh->chroma_offset_l1[i][0];
                slice_param->ChromaOffsetL1[i][1] = sh->chroma_offset_l1[i][1];
            }
        }
    }
}

static uint8_t get_ref_pic_index(const HEVCContext *h, const HEVCFrame *frame)
{
    VAAPIDecodePictureHEVC *pic = h->cur_frame->hwaccel_picture_private;
    VAPictureParameterBufferHEVC *pp = (VAPictureParameterBufferHEVC *)&pic->pic_param;
    uint8_t i;

    if (!frame)
        return 0xff;

    for (i = 0; i < FF_ARRAY_ELEMS(pp->ReferenceFrames); i++) {
        VASurfaceID pid = pp->ReferenceFrames[i].picture_id;
        int poc = pp->ReferenceFrames[i].pic_order_cnt;
        if (pid != VA_INVALID_ID && pid == ff_vaapi_get_surface_id(frame->f) && poc == frame->poc)
            return i;
    }

    return 0xff;
}

static int vaapi_hevc_decode_slice(AVCodecContext *avctx,
                                   const uint8_t  *buffer,
                                   uint32_t        size)
{
    const HEVCContext        *h = avctx->priv_data;
    const SliceHeader       *sh = &h->sh;
    VAAPIDecodePictureHEVC *pic = h->cur_frame->hwaccel_picture_private;
    VASliceParameterBufferHEVC *last_slice_param = (VASliceParameterBufferHEVC *)&pic->last_slice_param;

    int slice_param_size = avctx->profile >= AV_PROFILE_HEVC_REXT ?
                            sizeof(pic->last_slice_param) : sizeof(VASliceParameterBufferHEVC);

    int nb_list = (sh->slice_type == HEVC_SLICE_B) ?
                  2 : (sh->slice_type == HEVC_SLICE_I ? 0 : 1);

    int err, i, list_idx;

    if (!sh->first_slice_in_pic_flag) {
        err = ff_vaapi_decode_make_slice_buffer(avctx, &pic->pic,
                                                &pic->last_slice_param, 1, slice_param_size,
                                                pic->last_buffer, pic->last_size);
        pic->last_buffer = NULL;
        pic->last_size   = 0;
        if (err) {
            ff_vaapi_decode_cancel(avctx, &pic->pic);
            return err;
        }
    }

    *last_slice_param = (VASliceParameterBufferHEVC) {
        .slice_data_size               = size,
        .slice_data_offset             = 0,
        .slice_data_flag               = VA_SLICE_DATA_FLAG_ALL,
        .slice_data_byte_offset        = sh->data_offset,
        .slice_segment_address         = sh->slice_segment_addr,
        .slice_qp_delta                = sh->slice_qp_delta,
        .slice_cb_qp_offset            = sh->slice_cb_qp_offset,
        .slice_cr_qp_offset            = sh->slice_cr_qp_offset,
        .slice_beta_offset_div2        = sh->beta_offset / 2,
        .slice_tc_offset_div2          = sh->tc_offset / 2,
        .collocated_ref_idx            = sh->slice_temporal_mvp_enabled_flag ? sh->collocated_ref_idx : 0xFF,
        .five_minus_max_num_merge_cand = sh->slice_type == HEVC_SLICE_I ? 0 : 5 - sh->max_num_merge_cand,
        .num_ref_idx_l0_active_minus1  = sh->nb_refs[L0] ? sh->nb_refs[L0] - 1 : 0,
        .num_ref_idx_l1_active_minus1  = sh->nb_refs[L1] ? sh->nb_refs[L1] - 1 : 0,

        .LongSliceFlags.fields = {
            .dependent_slice_segment_flag                 = sh->dependent_slice_segment_flag,
            .slice_type                                   = sh->slice_type,
            .color_plane_id                               = sh->colour_plane_id,
            .mvd_l1_zero_flag                             = sh->mvd_l1_zero_flag,
            .cabac_init_flag                              = sh->cabac_init_flag,
            .slice_temporal_mvp_enabled_flag              = sh->slice_temporal_mvp_enabled_flag,
            .slice_deblocking_filter_disabled_flag        = sh->disable_deblocking_filter_flag,
            .collocated_from_l0_flag                      = sh->collocated_list == L0 ? 1 : 0,
            .slice_loop_filter_across_slices_enabled_flag = sh->slice_loop_filter_across_slices_enabled_flag,
            .slice_sao_luma_flag                          = sh->slice_sample_adaptive_offset_flag[0],
            .slice_sao_chroma_flag                        = sh->slice_sample_adaptive_offset_flag[1],
        },
    };

    memset(last_slice_param->RefPicList, 0xFF, sizeof(last_slice_param->RefPicList));

    for (list_idx = 0; list_idx < nb_list; list_idx++) {
        RefPicList *rpl = &h->cur_frame->refPicList[list_idx];

        for (i = 0; i < rpl->nb_refs; i++)
            last_slice_param->RefPicList[list_idx][i] = get_ref_pic_index(h, rpl->ref[i]);
    }

    fill_pred_weight_table(avctx, h, sh, last_slice_param);

#if VA_CHECK_VERSION(1, 2, 0)
    if (avctx->profile >= AV_PROFILE_HEVC_REXT) {
        pic->last_slice_param.rext = (VASliceParameterBufferHEVCRext) {
            .slice_ext_flags.bits = {
                .cu_chroma_qp_offset_enabled_flag = sh->cu_chroma_qp_offset_enabled_flag,
                .use_integer_mv_flag = sh->use_integer_mv_flag,
            },
            .slice_act_y_qp_offset  = sh->slice_act_y_qp_offset,
            .slice_act_cb_qp_offset = sh->slice_act_cb_qp_offset,
            .slice_act_cr_qp_offset = sh->slice_act_cr_qp_offset,
        };
        for (i = 0; i < 15 && i < sh->nb_refs[L0]; i++) {
            pic->last_slice_param.rext.luma_offset_l0[i] = sh->luma_offset_l0[i];
            pic->last_slice_param.rext.ChromaOffsetL0[i][0] = sh->chroma_offset_l0[i][0];
            pic->last_slice_param.rext.ChromaOffsetL0[i][1] = sh->chroma_offset_l0[i][1];
        }

        if (sh->slice_type == HEVC_SLICE_B) {
            for (i = 0; i < 15 && i < sh->nb_refs[L1]; i++) {
                pic->last_slice_param.rext.luma_offset_l1[i] = sh->luma_offset_l1[i];
                pic->last_slice_param.rext.ChromaOffsetL1[i][0] = sh->chroma_offset_l1[i][0];
                pic->last_slice_param.rext.ChromaOffsetL1[i][1] = sh->chroma_offset_l1[i][1];
            }
        }
    }
#endif

    pic->last_buffer = buffer;
    pic->last_size   = size;

    return 0;
}

static int ptl_convert(const PTLCommon *general_ptl, H265RawProfileTierLevel *h265_raw_ptl)
{
    h265_raw_ptl->general_profile_space = general_ptl->profile_space;
    h265_raw_ptl->general_tier_flag     = general_ptl->tier_flag;
    h265_raw_ptl->general_profile_idc   = general_ptl->profile_idc;

    memcpy(h265_raw_ptl->general_profile_compatibility_flag,
                                  general_ptl->profile_compatibility_flag, 32 * sizeof(uint8_t));

#define copy_field(name) h265_raw_ptl->general_ ## name = general_ptl->name
    copy_field(progressive_source_flag);
    copy_field(interlaced_source_flag);
    copy_field(non_packed_constraint_flag);
    copy_field(frame_only_constraint_flag);
    copy_field(max_12bit_constraint_flag);
    copy_field(max_10bit_constraint_flag);
    copy_field(max_8bit_constraint_flag);
    copy_field(max_422chroma_constraint_flag);
    copy_field(max_420chroma_constraint_flag);
    copy_field(max_monochrome_constraint_flag);
    copy_field(intra_constraint_flag);
    copy_field(one_picture_only_constraint_flag);
    copy_field(lower_bit_rate_constraint_flag);
    copy_field(max_14bit_constraint_flag);
    copy_field(inbld_flag);
    copy_field(level_idc);
#undef copy_field

    return 0;
}

/*
 * Find exact va_profile for HEVC Range Extension and Screen Content Coding Extension
 */
VAProfile ff_vaapi_parse_hevc_rext_scc_profile(AVCodecContext *avctx)
{
    const HEVCContext *h = avctx->priv_data;
    const HEVCSPS *sps = h->pps->sps;
    const PTL *ptl = &sps->ptl;
    const PTLCommon *general_ptl = &ptl->general_ptl;
    const H265ProfileDescriptor *profile;
    H265RawProfileTierLevel h265_raw_ptl = {0};

    /* convert PTLCommon to H265RawProfileTierLevel */
    ptl_convert(general_ptl, &h265_raw_ptl);

    profile = ff_h265_get_profile(&h265_raw_ptl);
    if (!profile) {
        av_log(avctx, AV_LOG_WARNING, "HEVC profile is not found.\n");
        goto end;
    } else {
        av_log(avctx, AV_LOG_VERBOSE, "HEVC profile %s is found.\n", profile->name);
    }

#if VA_CHECK_VERSION(1, 2, 0)
    if (!strcmp(profile->name, "Main 12") ||
        !strcmp(profile->name, "Main 12 Intra"))
        return VAProfileHEVCMain12;
    else if (!strcmp(profile->name, "Main 4:2:2 10") ||
        !strcmp(profile->name, "Main 4:2:2 10 Intra"))
        return VAProfileHEVCMain422_10;
    else if (!strcmp(profile->name, "Main 4:2:2 12") ||
        !strcmp(profile->name, "Main 4:2:2 12 Intra"))
        return VAProfileHEVCMain422_12;
    else if (!strcmp(profile->name, "Main 4:4:4") ||
             !strcmp(profile->name, "Main 4:4:4 Intra"))
        return VAProfileHEVCMain444;
    else if (!strcmp(profile->name, "Main 4:4:4 10") ||
             !strcmp(profile->name, "Main 4:4:4 10 Intra"))
        return VAProfileHEVCMain444_10;
    else if (!strcmp(profile->name, "Main 4:4:4 12") ||
             !strcmp(profile->name, "Main 4:4:4 12 Intra"))
        return VAProfileHEVCMain444_12;
    else if (!strcmp(profile->name, "Screen-Extended Main"))
        return VAProfileHEVCSccMain;
    else if (!strcmp(profile->name, "Screen-Extended Main 10"))
        return VAProfileHEVCSccMain10;
    else if (!strcmp(profile->name, "Screen-Extended Main 4:4:4"))
        return VAProfileHEVCSccMain444;
#if VA_CHECK_VERSION(1, 8, 0)
    else if (!strcmp(profile->name, "Screen-Extended Main 4:4:4 10"))
        return VAProfileHEVCSccMain444_10;
#endif
#else
    av_log(avctx, AV_LOG_WARNING, "HEVC profile %s is "
           "not supported with this VA version.\n", profile->name);
#endif

end:
    if (avctx->hwaccel_flags & AV_HWACCEL_FLAG_ALLOW_PROFILE_MISMATCH) {
        // Default to selecting Main profile if profile mismatch is allowed
        return VAProfileHEVCMain;
    } else
        return VAProfileNone;
}

const FFHWAccel ff_hevc_vaapi_hwaccel = {
    .p.name               = "hevc_vaapi",
    .p.type               = AVMEDIA_TYPE_VIDEO,
    .p.id                 = AV_CODEC_ID_HEVC,
    .p.pix_fmt            = AV_PIX_FMT_VAAPI,
    .start_frame          = vaapi_hevc_start_frame,
    .end_frame            = vaapi_hevc_end_frame,
    .decode_slice         = vaapi_hevc_decode_slice,
    .frame_priv_data_size = sizeof(VAAPIDecodePictureHEVC),
    .init                 = ff_vaapi_decode_init,
    .uninit               = ff_vaapi_decode_uninit,
    .frame_params         = ff_vaapi_common_frame_params,
    .priv_data_size       = sizeof(VAAPIDecodeContext),
    .caps_internal        = HWACCEL_CAP_ASYNC_SAFE,
};
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            /*
 * Copyright (c) The mlkem-native project authors
 * Copyright (c) The mldsa-native project authors
 * Copyright (c) 2021-2022 Arm Limited
 * Copyright (c) 2022 Matthias Kannwischer
 * SPDX-License-Identifier: Apache-2.0 OR ISC OR MIT
 */

// Author: Hanno Becker <hannobecker@posteo.de>
// Author: Matthias Kannwischer <matthias@kannwischer.eu>

#include "../../../../common.h"
#if defined(MLD_FIPS202_AARCH64_NEED_X4_V8A_V84A_SCALAR_HYBRID) && \
    !defined(MLD_CONFIG_MULTILEVEL_NO_SHARED)

#if defined(__ARM_FEATURE_SHA3)

/*
 * WARNING: This file is auto-derived from the mldsa-native source file
 *   dev/fips202/aarch64/src/keccak_f1600_x4_v8a_v84a_scalar_hybrid_asm.S using scripts/simpasm. Do not modify it directly.
 */

#if defined(__ELF__)
.section .note.GNU-stack,"",@progbits
#endif

.text
.balign 4
.global MLD_ASM_NAMESPACE(keccak_f1600_x4_scalar_v8a_v84a_hybrid_asm)
MLD_ASM_FN_SYMBOL(keccak_f1600_x4_scalar_v8a_v84a_hybrid_asm)

        .cfi_startproc
        sub	sp, sp, #0xe0
        .cfi_adjust_cfa_offset 0xe0
        stp	x19, x20, [sp, #0x30]
        .cfi_rel_offset x19, 0x30
        .cfi_rel_offset x20, 0x38
        stp	x21, x22, [sp, #0x40]
        .cfi_rel_offset x21, 0x40
        .cfi_rel_offset x22, 0x48
        stp	x23, x24, [sp, #0x50]
        .cfi_rel_offset x23, 0x50
        .cfi_rel_offset x24, 0x58
        stp	x25, x26, [sp, #0x60]
        .cfi_rel_offset x25, 0x60
        .cfi_rel_offset x26, 0x68
        stp	x27, x28, [sp, #0x70]
        .cfi_rel_offset x27, 0x70
        .cfi_rel_offset x28, 0x78
        stp	x29, x30, [sp, #0x80]
        .cfi_rel_offset x29, 0x80
        .cfi_rel_offset x30, 0x88
        stp	d8, d9, [sp, #0x90]
        .cfi_rel_offset d8, 0x90
        .cfi_rel_offset d9, 0x98
        stp	d10, d11, [sp, #0xa0]
        .cfi_rel_offset d10, 0xa0
        .cfi_rel_offset d11, 0xa8
        stp	d12, d13, [sp, #0xb0]
        .cfi_rel_offset d12, 0xb0
        .cfi_rel_offset d13, 0xb8
        stp	d14, d15, [sp, #0xc0]
        .cfi_rel_offset d14, 0xc0
        .cfi_rel_offset d15, 0xc8
        mov	x29, x1
        mov	x30, #0x0               // =0
        str	x30, [sp, #0x20]
        str	x29, [sp, #0x8]
        str	x29, [sp, #0x10]
        str	x0, [sp]
        add	x4, x0, #0xc8
        ldp	q25, q26, [x0]
        ldp	q27, q28, [x4]
        trn1	v0.2d, v25.2d, v27.2d
        trn2	v1.2d, v25.2d, v27.2d
        trn1	v2.2d, v26.2d, v28.2d
        trn2	v3.2d, v26.2d, v28.2d
        ldp	q25, q26, [x0, #0x20]
        ldp	q27, q28, [x4, #0x20]
        trn1	v4.2d, v25.2d, v27.2d
        trn2	v5.2d, v25.2d, v27.2d
        trn1	v6.2d, v26.2d, v28.2d
        trn2	v7.2d, v26.2d, v28.2d
        ldp	q25, q26, [x0, #0x40]
        ldp	q27, q28, [x4, #0x40]
        trn1	v8.2d, v25.2d, v27.2d
        trn2	v9.2d, v25.2d, v27.2d
        trn1	v10.2d, v26.2d, v28.2d
        trn2	v11.2d, v26.2d, v28.2d
        ldp	q25, q26, [x0, #0x60]
        ldp	q27, q28, [x4, #0x60]
        trn1	v12.2d, v25.2d, v27.2d
        trn2	v13.2d, v25.2d, v27.2d
        trn1	v14.2d, v26.2d, v28.2d
        trn2	v15.2d, v26.2d, v28.2d
        ldp	q25, q26, [x0, #0x80]
        ldp	q27, q28, [x4, #0x80]
        trn1	v16.2d, v25.2d, v27.2d
        trn2	v17.2d, v25.2d, v27.2d
        trn1	v18.2d, v26.2d, v28.2d
        trn2	v19.2d, v26.2d, v28.2d
        ldp	q25, q26, [x0, #0xa0]
        ldp	q27, q28, [x4, #0xa0]
        trn1	v20.2d, v25.2d, v27.2d
        trn2	v21.2d, v25.2d, v27.2d
        trn1	v22.2d, v26.2d, v28.2d
        trn2	v23.2d, v26.2d, v28.2d
        ldr	d25, [x0, #0xc0]
        ldr	d27, [x4, #0xc0]
        trn1	v24.2d, v25.2d, v27.2d
        add	x0, x0, #0x190
        ldp	x1, x6, [x0]
        ldp	x11, x16, [x0, #0x10]
        ldp	x21, x2, [x0, #0x20]
        ldp	x7, x12, [x0, #0x30]
        ldp	x17, x22, [x0, #0x40]
        ldp	x3, x8, [x0, #0x50]
        ldp	x13, x28, [x0, #0x60]
        ldp	x23, x4, [x0, #0x70]
        ldp	x9, x14, [x0, #0x80]
        ldp	x19, x24, [x0, #0x90]
        ldp	x5, x10, [x0, #0xa0]
        ldp	x15, x20, [x0, #0xb0]
        ldr	x25, [x0, #0xc0]
        sub	x0, x0, #0x190

Lkeccak_f1600_x4_scalar_v8a_v84a_hybrid_initial:
        eor	x30, x24, x25
        eor	x27, x9, x10
        eor3	v30.16b, v0.16b, v5.16b, v10.16b
        eor	v30.16b, v30.16b, v15.16b
        eor	x0, x30, x21
        eor	x26, x27, x6
        eor	v30.16b, v30.16b, v20.16b
        eor	x27, x26, x7
        eor	x29, x0, x22
        eor3	v29.16b, v1.16b, v6.16b, v11.16b
        eor	x26, x29, x23
        eor	x29, x4, x5
        eor	v29.16b, v29.16b, v16.16b
        eor	x30, x29, x1
        eor	x0, x27, x8
        eor	v29.16b, v29.16b, v21.16b
        eor	x29, x30, x2
        eor	x30, x19, x20
        eor3	v28.16b, v2.16b, v7.16b, v12.16b
        eor	x30, x30, x16
        eor	x27, x26, x0, ror #63
        eor	v28.16b, v28.16b, v17.16b
        eor	x4, x4, x27
        eor	x30, x30, x17
        eor	v28.16b, v28.16b, v22.16b
        eor	x30, x30, x28
        eor	x29, x29, x3
        eor3	v27.16b, v3.16b, v8.16b, v13.16b
        eor	x0, x0, x30, ror #63
        eor	x30, x30, x29, ror #63
        eor	v27.16b, v27.16b, v18.16b
        eor	x22, x22, x30
        eor	v27.16b, v27.16b, v23.16b
        eor	x23, x23, x30
        str	x23, [sp, #0xd0]
        eor3	v26.16b, v4.16b, v9.16b, v14.16b
        eor	x23, x14, x15
        eor	x14, x14, x0
        eor	v26.16b, v26.16b, v19.16b
        eor	x23, x23, x11
        eor	x15, x15, x0
        eor	v26.16b, v26.16b, v24.16b
        eor	x1, x1, x27
        eor	x23, x23, x12
        rax1	v25.2d, v30.2d, v28.2d
        eor	x23, x23, x13
        eor	x11, x11, x0
        add	v31.2d, v26.2d, v26.2d
        eor	x29, x29, x23, ror #63
        eor	x23, x23, x26, ror #63
        sri	v31.2d, v26.2d, #0x3f
        eor	x26, x13, x0
        eor	x13, x28, x23
        eor	v28.16b, v31.16b, v28.16b
        eor	x28, x24, x30
        eor	x24, x16, x23
        rax1	v26.2d, v26.2d, v29.2d
        eor	x16, x21, x30
        eor	x21, x25, x30
        add	v31.2d, v27.2d, v27.2d
        eor	x30, x19, x23
        sri	v31.2d, v27.2d, #0x3f
        eor	x19, x20, x23
        eor	x20, x17, x23
        eor	v29.16b, v31.16b, v29.16b
        eor	x17, x12, x0
        eor	x0, x2, x27
        rax1	v27.2d, v27.2d, v30.2d
        eor	x2, x6, x29
        eor	x6, x8, x29
        eor	v30.16b, v0.16b, v26.16b
        bic	x8, x28, x13, ror #47
        eor	x12, x3, x27
        eor	v31.16b, v2.16b, v29.16b
        bic	x3, x13, x17, ror #19
        eor	x5, x5, x27
        shl	v0.2d, v31.2d, #0x3e
        ldr	x27, [sp, #0xd0]
        bic	x25, x17, x2, ror #5
        sri	v0.2d, v31.2d, #0x2
        eor	x9, x9, x29
        eor	x23, x25, x5, ror #52
        xar	v2.2d, v12.2d, v29.2d, #0x15
        eor	x3, x3, x2, ror #24
        eor	x8, x8, x17, ror #2
        eor	v31.16b, v13.16b, v28.16b
        eor	x17, x10, x29
        bic	x25, x12, x22, ror #47
        shl	v12.2d, v31.2d, #0x19
        eor	x29, x7, x29
        bic	x10, x4, x27, ror #2
        sri	v12.2d, v31.2d, #0x27
        bic	x7, x5, x28, ror #10
        xar	v13.2d, v19.2d, v27.2d, #0x38
        eor	x10, x10, x20, ror #50
        eor	x13, x7, x13, ror #57
        eor	v31.16b, v23.16b, v28.16b
        bic	x7, x2, x5, ror #47
        eor	x2, x25, x24, ror #39
        shl	v19.2d, v31.2d, #0x38
        bic	x25, x20, x11, ror #57
        bic	x5, x17, x4, ror #25
        sri	v19.2d, v31.2d, #0x8
        eor	x25, x25, x17, ror #53
        bic	x17, x11, x17, ror #60
        xar	v23.2d, v15.2d, v26.2d, #0x17
        eor	x28, x7, x28, ror #57
        bic	x7, x9, x12, ror #42
        eor	v31.16b, v1.16b, v25.16b
        eor	x7, x7, x22, ror #25
        bic	x22, x22, x24, ror #56
        shl	v15.2d, v31.2d, #0x1
        bic	x24, x24, x15, ror #31
        eor	x22, x22, x15, ror #23
        sri	v15.2d, v31.2d, #0x3f
        bic	x20, x27, x20, ror #48
        bic	x15, x15, x9, ror #16
        xar	v1.2d, v8.2d, v28.2d, #0x9
        eor	x12, x15, x12, ror #58
        eor	x15, x5, x27, ror #27
        eor	v31.16b, v16.16b, v25.16b
        eor	x5, x20, x11, ror #41
        shl	v8.2d, v31.2d, #0x2d
        ldr	x11, [sp, #0x8]
        eor	x20, x17, x4, ror #21
        sri	v8.2d, v31.2d, #0x13
        eor	x17, x24, x9, ror #47
        mov	x24, #0x1               // =1
        xar	v16.2d, v7.2d, v29.2d, #0x3a
        bic	x9, x0, x16, ror #9
        str	x24, [sp, #0x18]
        eor	v31.16b, v10.16b, v26.16b
        bic	x24, x29, x1, ror #44
        bic	x27, x1, x21, ror #50
        shl	v7.2d, v31.2d, #0x3
        bic	x4, x26, x29, ror #63
        eor	x1, x1, x4, ror #21
        sri	v7.2d, v31.2d, #0x3d
        ldr	x11, [x11]
        bic	x4, x21, x30, ror #57
        xar	v10.2d, v3.2d, v28.2d, #0x24
        eor	x21, x24, x21, ror #30
        eor	x24, x9, x19, ror #44
        eor	v31.16b, v18.16b, v28.16b
        bic	x9, x14, x6, ror #5
        eor	x9, x9, x0, ror #43
        shl	v3.2d, v31.2d, #0x15
        bic	x0, x6, x0, ror #38
        eor	x1, x1, x11
        sri	v3.2d, v31.2d, #0x2b
        eor	x11, x4, x26, ror #35
        eor	x4, x0, x16, ror #47
        xar	v18.2d, v17.2d, v29.2d, #0x31
        bic	x0, x16, x19, ror #35
        eor	v31.16b, v11.16b, v25.16b
        eor	x16, x27, x30, ror #43
        bic	x27, x30, x26, ror #42
        shl	v17.2d, v31.2d, #0xa
        bic	x26, x19, x14, ror #41
        eor	x19, x0, x14, ror #12
        sri	v17.2d, v31.2d, #0x36
        eor	x14, x26, x6, ror #46
        eor	x6, x27, x29, ror #41
        xar	v11.2d, v9.2d, v27.2d, #0x2c
        eor	x0, x15, x11, ror #52
        eor	x0, x0, x13, ror #48
        eor	v31.16b, v22.16b, v29.16b
        eor	x26, x8, x9, ror #57
        eor	x27, x0, x14, ror #10
        shl	v9.2d, v31.2d, #0x3d
        eor	x29, x16, x28, ror #63
        eor	x26, x26, x6, ror #51
        sri	v9.2d, v31.2d, #0x3
        eor	x30, x23, x22, ror #50
        eor	x0, x26, x10, ror #31
        xar	v22.2d, v14.2d, v27.2d, #0x19
        eor	x29, x29, x19, ror #37
        eor	x27, x27, x12, ror #5
        eor	v31.16b, v20.16b, v26.16b
        eor	x