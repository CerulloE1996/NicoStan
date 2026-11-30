#ifndef STAN_MATH_PRIM_FUN_CSR_EXTRACT_V_HPP
#define STAN_MATH_PRIM_FUN_CSR_EXTRACT_V_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <vector>
#include <numeric>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/** \addtogroup csr_format
 *  @{
 */

/**
 * Extract the column indexes for non-zero value from a sparse
 * matrix.
 *
 * @tparam T type of elements in the matrix
 * @param A Sparse matrix.
 * @return Array of column indexes for non-zero entries of A.
 */
template <typename T>
const std::vector<int> csr_extract_v(
    const Eigen::SparseMatrix<T, Eigen::RowMajor>& A) {
  std::vector<int> v(A.nonZeros());
  for (int nze = 0; nze < A.nonZeros(); ++nze) {
    v[nze] = *(A.innerIndexPtr() + nze) + stan::error_index::value;
  }
  return v;
}

/**
 * Extract the column indexes for non-zero values from a dense
 * matrix by converting to sparse and calling the sparse matrix
 * extractor.
 *
 * @tparam T type of elements in the matrix
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 *
 * @param[in] A dense matrix.
 * @return Array of column indexes to non-zero entries of A.
 */
template <typename T, require_eigen_dense_base_t<T>* = nullptr>
const std::vector<int> csr_extract_v(const T& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 031, 25 Nov: a dense matrix of vars has no chunked route yet (its result is stock's std::vector<int> of
  ////  the non-zeros' columns, a whole container by stock's signature); above min(50, chunk_size) elements during an
  ////  evaluation it stops, naming the call. The earlier held-operation route below pushed back into a std::vector
  ////  during sampling and is commented out)
  if constexpr (stan::is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_extract_v", static_cast<long>(A.size()));
  }
#endif
#if 0
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (::nico::auto_chunking::more_than_one_chunk()) {
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      const auto& a_st = reinterpret_cast<const mat_st_t&>(A);
      const bool a_in_cols = a_st.nico_in_columns()
          && (A.cols() == 0
              || (a_st.nico_operation_of_the_column(0)
                  & (static_cast<std::uintptr_t>(1) << 50)) == 0);
      const bool a_in_rows = a_st.nico_in_rows();
      if (a_in_cols || a_in_rows) {
        const Eigen::Index R = A.rows();
        const Eigen::Index C = A.cols();
        auto elem_at = [&](const Eigen::Index r, const Eigen::Index c) -> v_t {
          vec_t slice_v;
          if (a_in_cols) {
            const std::uintptr_t h = a_st.nico_operation_of_the_column(c);
            ::nico::auto_chunking::operation_is_shared(h);
            reinterpret_cast<col_st_t&>(slice_v).nico_hold(h, R);
            return ::nico::auto_chunking::element_of_a_held_vector(slice_v, r);
          } else {
            const std::uintptr_t h = a_st.nico_operation_of_the_row(r);
            ::nico::auto_chunking::operation_is_shared(h);
            reinterpret_cast<col_st_t&>(slice_v).nico_hold(h, C);
            return ::nico::auto_chunking::element_of_a_held_vector(slice_v, c);
          }
        };
        std::vector<int> v;
        for (Eigen::Index r = 0; r < R; r++) {
          for (Eigen::Index c = 0; c < C; c++) {
            if (!(elem_at(r, c).val() == 0.0)) {
              v.push_back(static_cast<int>(c) + stan::error_index::value);
            }
          }
        }
        return v;
      }
    }
  }
#endif
#endif
  // conversion to sparse seems to touch data twice, so we need to call to_ref
  Eigen::SparseMatrix<scalar_type_t<T>, Eigen::RowMajor> B
      = to_ref(A).sparseView();
  std::vector<int> v = csr_extract_v(B);
  return v;
}

/** @} */  // end of csr_format group

}  // namespace math
}  // namespace stan

#endif
