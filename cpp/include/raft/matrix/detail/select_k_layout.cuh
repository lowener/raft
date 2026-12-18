/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>

#include <cstddef>
#include <utility>

namespace raft {
namespace matrix::detail::select {

/**
 * Row-layout policy for dense matrices where every row has the same length.
 * Returns the linear offset as size_t to avoid overflow when the product exceeds IdxT range.
 */
template <typename IdxT>
struct dense_layout {
  static constexpr bool is_uniform = true;

  static RAFT_DEVICE_INLINE_FUNCTION auto compute(IdxT len,
                                                  size_t offset,
                                                  size_t batch_id,
                                                  const IdxT*) -> std::pair<IdxT, size_t>
  {
    return {len, (offset + batch_id) * len};
  }

  /** The maximum number of elements to select from a row of length `len` (given by `compute`). */
  static RAFT_DEVICE_INLINE_FUNCTION auto max_k(IdxT len, size_t, const IdxT*) -> IdxT
  {
    return len;
  }
};

/**
 * Row-layout policy for CSR-like matrices where row lengths are given by an
 * indptr array: row `i` spans `[indptr[i], indptr[i+1])`.
 */
template <typename IdxT>
struct csr_layout {
  static constexpr bool is_uniform = false;

  static RAFT_DEVICE_INLINE_FUNCTION auto compute(IdxT, size_t, size_t batch_id, const IdxT* indptr)
    -> std::pair<IdxT, IdxT>
  {
    return {indptr[batch_id + 1] - indptr[batch_id], indptr[batch_id]};
  }

  /** The maximum number of elements to select from a row of length `len` (given by `compute`). */
  static RAFT_DEVICE_INLINE_FUNCTION auto max_k(IdxT len, size_t, const IdxT*) -> IdxT
  {
    return len;
  }
};

/**
 * Row-layout policy for merging the per-block results of a multi-block selection over a CSR matrix.
 * The merged rows are dense (as in `dense_layout`), but the number of elements to select from row
 * `i` is still bounded by the length of the original CSR row `[indptr[i], indptr[i+1])`.
 */
template <typename IdxT>
struct csr_merge_layout {
  static constexpr bool is_uniform = false;

  static RAFT_DEVICE_INLINE_FUNCTION auto compute(IdxT len,
                                                  size_t offset,
                                                  size_t batch_id,
                                                  const IdxT* indptr) -> std::pair<IdxT, size_t>
  {
    return dense_layout<IdxT>::compute(len, offset, batch_id, indptr);
  }

  static RAFT_DEVICE_INLINE_FUNCTION auto max_k(IdxT, size_t batch_id, const IdxT* indptr) -> IdxT
  {
    return indptr[batch_id + 1] - indptr[batch_id];
  }
};

}  // namespace matrix::detail::select
}  // namespace raft
