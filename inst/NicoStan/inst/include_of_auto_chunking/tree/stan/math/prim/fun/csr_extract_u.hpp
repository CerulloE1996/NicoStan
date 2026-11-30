#ifndef STAN_MATH_PRIM_FUN_CSR_EXTRACT_U_HPP
#define STAN_MATH_PRIM_FUN_CSR_EXTRACT_U_HPP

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
 * Extract the NZE index for each entry from a sparse matrix.
 *
 * @tparam T type of elements in the matrix
 * @param A Sparse matrix.
 * @return Array of indexes into non-zero entries of A.
 */
template <typename T>
const std::vector<int> csr_extract_u(
    const Eigen::SparseMatrix<T, Eigen::RowMajor>& A) {
  std::vector<int> u(A.outerSize() + 1);  // last entry is garbage.
  for (int nze = 0; nze <= A.outerSize(); ++nze) {
    u[nze] = *(A.outerIndexPtr() + nze) + stan::error_index::value;
  }
  return u;
}

/**
 * Extract the NZE index for each entry from a sparse matrix.
 *
 * @tparam T type of elements in the matrix
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 * @param A Dense matrix.
 * @return Array of indexes into non-zero entries of A.
 */
template <typename T, require_eigen_dense_base_t<T>* = nullptr>
const std::vector<int> csr_extract_u(const T& A) {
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
        std::vector<int> u(static_cast<std::size_t>(R) + 1);
        int running = stan::error_index::value;
        for (Eigen::Index r = 0; r < R; r++) {
          u[static_cast<std::size_t>(r)] = running;
          for (Eigen::Index c = 0; c < C; c++) {
            if (!(elem_at(r, c).val() == 0.0)) ++running;
          }
        }
        u[static_cast<std::size_t>(R)] = running;
        return u;
      }
    }
  }
  //// (agent 030, 25 Nov: no chunked route took a matrix of vars: Stan's own whole body (its sparseView copy) never runs
  ////  above min(50, chunk_size) elements whilst an evaluation runs outside a chunk)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_extract_u", static_cast<long>(A.size()));
  }
#endif
  // conversion to sparse seems to touch data twice, so we need to call to_ref
  Eigen::SparseMatrix<scalar_type_t<T>, Eigen::RowMajor> B
      = to_ref(A).sparseView();
  std::vector<int> u = csr_extract_u(B);
  return u;
}

/** @} */  // end of csr_format group

}  // namespace math
}  // namespace stan

#endif
