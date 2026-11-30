#ifndef STAN_MATH_PRIM_FUN_CSR_EXTRACT_HPP
#define STAN_MATH_PRIM_FUN_CSR_EXTRACT_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace stan {
namespace math {

/** \addtogroup csr_format
 *  @{
 */

/**
 * Extract the non-zero values, column indexes for non-zero values, and
 * the NZE index for each entry from a sparse matrix.
 *
 * @tparam T type of elements in the matrix
 * @param[in] A sparse matrix.
 * @return a tuple W,V,U.
 */
template <typename T>
const std::tuple<Eigen::Matrix<T, -1, 1>, std::vector<int>,
                 std::vector<int>>
csr_extract(const Eigen::SparseMatrix<T, Eigen::RowMajor>& A) {
  auto a_nonzeros = A.nonZeros();
  Eigen::Matrix<T, -1, 1> w
      = Eigen::Matrix<T, -1, 1>::Zero(a_nonzeros);
  std::vector<int> v(a_nonzeros);
  for (int nze = 0; nze < a_nonzeros; ++nze) {
    w[nze] = *(A.valuePtr() + nze);
    v[nze] = *(A.innerIndexPtr() + nze) + stan::error_index::value;
  }
  std::vector<int> u(A.outerSize() + 1);  // last entry is garbage.
  for (int nze = 0; nze <= A.outerSize(); ++nze) {
    u[nze] = *(A.outerIndexPtr() + nze) + stan::error_index::value;
  }
  return std::make_tuple(std::move(w), std::move(v), std::move(u));
}

/* Extract the non-zero values from a dense matrix by converting
 * to sparse and calling the sparse matrix extractor.
 *
 * @tparam T type of elements in the matrix
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 *
 * @param[in] A dense matrix.
 * @return a tuple W,V,U.
 */
template <typename T, require_eigen_dense_base_t<T>* = nullptr>
const std::tuple<Eigen::Matrix<scalar_type_t<T>, -1, 1>,
                 std::vector<int>, std::vector<int>>
csr_extract(const T& A) {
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
        std::vector<int> v;
        const Eigen::Index S_seed = (R > C) ? R : C;
        vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(S_seed));
        if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
          throw std::logic_error("nico::auto_chunking: csr_extract requires chunked seed for held matrix");
        }
        vec_t w_acc = z_seed;
        Eigen::Index nnz = 0;
        Eigen::Matrix<stan::math::var_value<double>, -1, 1> tile
            = ::nico::chunked_var::stans_own_body(
                []() -> Eigen::Matrix<stan::math::var_value<double>, -1, 1> {
                  return Eigen::Matrix<stan::math::var_value<double>, -1, 1>(50);
                });
        Eigen::Index nb = 0;
        int running = stan::error_index::value;
        for (Eigen::Index r = 0; r < R; r++) {
          u[static_cast<std::size_t>(r)] = running;
          for (Eigen::Index c = 0; c < C; c++) {
            const stan::math::var_value<double> val = elem_at(
                r,
                c);
            if (!(val.val() == 0.0)) {
              running++;
              nnz++;
              v.push_back(static_cast<int>(c) + stan::error_index::value);
              tile.coeffRef(nb++) = val;
              if (nb == 50) {
                w_acc = stan::math::append_row(
                    w_acc,
                    tile);
                nb = 0;
              }
            }
          }
        }
        u[static_cast<std::size_t>(R)] = running;
        if (nb > 0) {
          vec_t piece = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
            vec_t p(nb);
            for (Eigen::Index k = 0; k < nb; k++) p.coeffRef(k) = tile.coeff(k);
            return p;
          });
          w_acc = append_row(w_acc, piece);
        }
        vec_t w_out = (nnz == 0) ? vec_t(0) : tail(w_acc, static_cast<int>(nnz));
        return std::make_tuple(std::move(w_out), std::move(v), std::move(u));
      }
    }
  }
  //// (agent 030, 25 Nov: no chunked route took a matrix of vars: Stan's own whole body (its sparseView copy and its
  ////  w of every non-zero) never runs at min(49, chunk_size) elements or more whilst an evaluation runs outside a chunk)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_extract", static_cast<long>(A.size()));
  }
#endif
  // conversion to sparse seems to touch data twice, so we need to call to_ref
  Eigen::SparseMatrix<scalar_type_t<T>, Eigen::RowMajor> B
      = to_ref(A).sparseView();
  return csr_extract(B);
}

/** @} */  // end of csr_format group

}  // namespace math
}  // namespace stan

#endif
