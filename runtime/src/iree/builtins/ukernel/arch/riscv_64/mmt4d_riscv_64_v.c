// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <riscv_vector.h>

#include "iree/builtins/ukernel/arch/riscv_64/common_riscv_64.h"
#include "iree/builtins/ukernel/arch/riscv_64/mmt4d_riscv_64_internal.h"

IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void
iree_uk_mmt4d_tile_f32f32f32_1xXXx1_to_7xXXx1_riscv_64_v(
    void* IREE_UK_RESTRICT out_tile, const void* IREE_UK_RESTRICT lhs_panel,
    const void* IREE_UK_RESTRICT rhs_panel,
    const iree_uk_mmt4d_params_t* params, int M0) {
  IREE_UK_ASSERT(M0 >= 1 && M0 <= 7);
  const float* IREE_UK_RESTRICT lhs_ptr = lhs_panel;
  const float* IREE_UK_RESTRICT rhs_ptr = rhs_panel;
  float* IREE_UK_RESTRICT out_ptr = out_tile;

  vfloat32m4_t acc0, acc1, acc2, acc3, acc4, acc5, acc6;

  int N0 = params->N0;
  size_t vl = N0;
  if (M0 == 1) {
    if (params->flags & IREE_UK_FLAG_MMT4D_ACCUMULATE) {
      acc0 = __riscv_vle32_v_f32m4(out_ptr, vl);
    } else {
      acc0 = __riscv_vfmv_v_f_f32m4(0.0, vl);
    }
    for (int k = 0; k < params->K; ++k) {
      vfloat32m4_t rhs = __riscv_vle32_v_f32m4(rhs_ptr, vl);
      rhs_ptr += N0;
      float lhs = *lhs_ptr++;
      acc0 = __riscv_vfmacc_vf_f32m4(acc0, lhs, rhs, vl);
    }
    __riscv_vse32_v_f32m4(out_ptr, acc0, vl);
  } else if (M0 == 2) {
    if (params->flags & IREE_UK_FLAG_MMT4D_ACCUMULATE) {
      acc0 = __riscv_vle32_v_f32m4(out_ptr, vl);
      acc1 = __riscv_vle32_v_f32m4(out_ptr + N0, vl);
    } else {
      acc0 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc1 = __riscv_vfmv_v_f_f32m4(0.0, vl);
    }
    for (int k = 0; k < params->K; ++k) {
      vfloat32m4_t rhs = __riscv_vle32_v_f32m4(rhs_ptr, vl);
      rhs_ptr += N0;
      float lhs[2];
      IREE_UK_UNROLL for (int i = 0; i < M0; ++i) { lhs[i] = *lhs_ptr++; }
      acc0 = __riscv_vfmacc_vf_f32m4(acc0, lhs[0], rhs, vl);
      acc1 = __riscv_vfmacc_vf_f32m4(acc1, lhs[1], rhs, vl);
    }
    __riscv_vse32_v_f32m4(out_ptr, acc0, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0, acc1, vl);
  } else if (M0 == 4) {
    if (params->flags & IREE_UK_FLAG_MMT4D_ACCUMULATE) {
      acc0 = __riscv_vle32_v_f32m4(out_ptr, vl);
      acc1 = __riscv_vle32_v_f32m4(out_ptr + N0, vl);
      acc2 = __riscv_vle32_v_f32m4(out_ptr + N0 * 2, vl);
      acc3 = __riscv_vle32_v_f32m4(out_ptr + N0 * 3, vl);
    } else {
      acc0 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc1 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc2 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc3 = __riscv_vfmv_v_f_f32m4(0.0, vl);
    }
    for (int k = 0; k < params->K; ++k) {
      vfloat32m4_t rhs = __riscv_vle32_v_f32m4(rhs_ptr, vl);
      rhs_ptr += N0;
      float lhs[4];
      IREE_UK_UNROLL for (int i = 0; i < M0; ++i) { lhs[i] = *lhs_ptr++; }
      acc0 = __riscv_vfmacc_vf_f32m4(acc0, lhs[0], rhs, vl);
      acc1 = __riscv_vfmacc_vf_f32m4(acc1, lhs[1], rhs, vl);
      acc2 = __riscv_vfmacc_vf_f32m4(acc2, lhs[2], rhs, vl);
      acc3 = __riscv_vfmacc_vf_f32m4(acc3, lhs[3], rhs, vl);
    }
    __riscv_vse32_v_f32m4(out_ptr, acc0, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0, acc1, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 2, acc2, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 3, acc3, vl);
  } else if (M0 == 7) {
    if (params->flags & IREE_UK_FLAG_MMT4D_ACCUMULATE) {
      acc0 = __riscv_vle32_v_f32m4(out_ptr, vl);
      acc1 = __riscv_vle32_v_f32m4(out_ptr + N0, vl);
      acc2 = __riscv_vle32_v_f32m4(out_ptr + N0 * 2, vl);
      acc3 = __riscv_vle32_v_f32m4(out_ptr + N0 * 3, vl);
      acc4 = __riscv_vle32_v_f32m4(out_ptr + N0 * 4, vl);
      acc5 = __riscv_vle32_v_f32m4(out_ptr + N0 * 5, vl);
      acc6 = __riscv_vle32_v_f32m4(out_ptr + N0 * 6, vl);
    } else {
      acc0 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc1 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc2 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc3 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc4 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc5 = __riscv_vfmv_v_f_f32m4(0.0, vl);
      acc6 = __riscv_vfmv_v_f_f32m4(0.0, vl);
    }
    for (int k = 0; k < params->K; ++k) {
      vfloat32m4_t rhs = __riscv_vle32_v_f32m4(rhs_ptr, vl);
      rhs_ptr += N0;
      float lhs[7];
      IREE_UK_UNROLL for (int i = 0; i < M0; ++i) { lhs[i] = *lhs_ptr++; }
      acc0 = __riscv_vfmacc_vf_f32m4(acc0, lhs[0], rhs, vl);
      acc1 = __riscv_vfmacc_vf_f32m4(acc1, lhs[1], rhs, vl);
      acc2 = __riscv_vfmacc_vf_f32m4(acc2, lhs[2], rhs, vl);
      acc3 = __riscv_vfmacc_vf_f32m4(acc3, lhs[3], rhs, vl);
      acc4 = __riscv_vfmacc_vf_f32m4(acc4, lhs[4], rhs, vl);
      acc5 = __riscv_vfmacc_vf_f32m4(acc5, lhs[5], rhs, vl);
      acc6 = __riscv_vfmacc_vf_f32m4(acc6, lhs[6], rhs, vl);
    }
    __riscv_vse32_v_f32m4(out_ptr, acc0, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0, acc1, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 2, acc2, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 3, acc3, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 4, acc4, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 5, acc5, vl);
    __riscv_vse32_v_f32m4(out_ptr + N0 * 6, acc6, vl);
  }
}

IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_f32f32f32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_f32f32f32_1xXXx1_riscv_64_v, 1)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_f32f32f32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_f32f32f32_2xXXx1_riscv_64_v, 2)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_f32f32f32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_f32f32f32_4xXXx1_riscv_64_v, 4)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_f32f32f32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_f32f32f32_7xXXx1_riscv_64_v, 7)

// ----------------------------------------------------------------------------
// s8s8s32 path (from Halo/30_kernels/iree_riscv_s8_ukernel_proposal.c).
// Pattern: load rhs as i8 LMUL=1, widen to i16 LMUL=2 via vsext.vf2, then
// vwmacc.vx (i16 scalar × i16 vec → i32 widening MAC) into an i32 LMUL=4
// accumulator. K0=1, M0 ∈ {1, 2, 4, 7}.
// ----------------------------------------------------------------------------

IREE_UK_ATTRIBUTE_ALWAYS_INLINE static inline void
iree_uk_mmt4d_tile_s8s8s32_1xXXx1_to_7xXXx1_riscv_64_v(
    void* IREE_UK_RESTRICT out_tile, const void* IREE_UK_RESTRICT lhs_panel,
    const void* IREE_UK_RESTRICT rhs_panel,
    const iree_uk_mmt4d_params_t* params, int M0) {
  IREE_UK_ASSERT(M0 >= 1 && M0 <= 7);
  const int8_t* IREE_UK_RESTRICT lhs_ptr = lhs_panel;
  const int8_t* IREE_UK_RESTRICT rhs_ptr = rhs_panel;
  int32_t* IREE_UK_RESTRICT out_ptr = out_tile;

  vint32m4_t acc0, acc1, acc2, acc3, acc4, acc5, acc6;

  const int N0 = params->N0;
  const size_t vl = N0;

#define INIT_OR_LOAD_ACC_I32M4(i)                                              \
  do {                                                                         \
    if (params->flags & IREE_UK_FLAG_MMT4D_ACCUMULATE) {                       \
      acc##i = __riscv_vle32_v_i32m4(out_ptr + N0 * (i), vl);                  \
    } else {                                                                   \
      acc##i = __riscv_vmv_v_x_i32m4(0, vl);                                   \
    }                                                                          \
  } while (0)

  switch (M0) {
    case 7: INIT_OR_LOAD_ACC_I32M4(6);  /* fall through */
    case 6: INIT_OR_LOAD_ACC_I32M4(5);  /* fall through */
    case 5: INIT_OR_LOAD_ACC_I32M4(4);  /* fall through */
    case 4: INIT_OR_LOAD_ACC_I32M4(3);  /* fall through */
    case 3: INIT_OR_LOAD_ACC_I32M4(2);  /* fall through */
    case 2: INIT_OR_LOAD_ACC_I32M4(1);  /* fall through */
    case 1: INIT_OR_LOAD_ACC_I32M4(0); break;
  }

  for (int k = 0; k < params->K; ++k) {
    vint8m1_t  rhs_i8  = __riscv_vle8_v_i8m1(rhs_ptr, vl);
    vint16m2_t rhs_i16 = __riscv_vsext_vf2_i16m2(rhs_i8, vl);
    rhs_ptr += N0;

    int16_t lhs[7];
    for (int i = 0; i < M0; ++i) {
      lhs[i] = (int16_t)(*lhs_ptr++);
    }

    if (M0 >= 1) acc0 = __riscv_vwmacc_vx_i32m4(acc0, lhs[0], rhs_i16, vl);
    if (M0 >= 2) acc1 = __riscv_vwmacc_vx_i32m4(acc1, lhs[1], rhs_i16, vl);
    if (M0 >= 3) acc2 = __riscv_vwmacc_vx_i32m4(acc2, lhs[2], rhs_i16, vl);
    if (M0 >= 4) acc3 = __riscv_vwmacc_vx_i32m4(acc3, lhs[3], rhs_i16, vl);
    if (M0 >= 5) acc4 = __riscv_vwmacc_vx_i32m4(acc4, lhs[4], rhs_i16, vl);
    if (M0 >= 6) acc5 = __riscv_vwmacc_vx_i32m4(acc5, lhs[5], rhs_i16, vl);
    if (M0 >= 7) acc6 = __riscv_vwmacc_vx_i32m4(acc6, lhs[6], rhs_i16, vl);
  }

  switch (M0) {
    case 7: __riscv_vse32_v_i32m4(out_ptr + N0 * 6, acc6, vl);  /* fall through */
    case 6: __riscv_vse32_v_i32m4(out_ptr + N0 * 5, acc5, vl);  /* fall through */
    case 5: __riscv_vse32_v_i32m4(out_ptr + N0 * 4, acc4, vl);  /* fall through */
    case 4: __riscv_vse32_v_i32m4(out_ptr + N0 * 3, acc3, vl);  /* fall through */
    case 3: __riscv_vse32_v_i32m4(out_ptr + N0 * 2, acc2, vl);  /* fall through */
    case 2: __riscv_vse32_v_i32m4(out_ptr + N0 * 1, acc1, vl);  /* fall through */
    case 1: __riscv_vse32_v_i32m4(out_ptr + N0 * 0, acc0, vl); break;
  }
#undef INIT_OR_LOAD_ACC_I32M4
}

IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_s8s8s32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_s8s8s32_1xXXx1_riscv_64_v, 1)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_s8s8s32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_s8s8s32_2xXXx1_riscv_64_v, 2)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_s8s8s32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_s8s8s32_4xXXx1_riscv_64_v, 4)
IREE_UK_MMT4D_TILE_FUNC_IMPL_FOR_M0(
    iree_uk_mmt4d_tile_s8s8s32_1xXXx1_to_7xXXx1_riscv_64_v,
    iree_uk_mmt4d_tile_s8s8s32_7xXXx1_riscv_64_v, 7)
