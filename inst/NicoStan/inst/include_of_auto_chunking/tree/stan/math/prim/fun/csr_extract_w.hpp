#ifndef STAN_MATH_PRIM_FUN_CSR_EXTRACT_W_HPP
#define STAN_MATH_PRIM_FUN_CSR_EXTRACT_W_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_extract_w_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
namespace nico {
namespace chunked_functions {
//// (a dense matrix of vars of more than min(49, chunk_size) elements; defined in functions/csr_extract_w.hpp, included
////  after the engine; the result the engine's held column, as copy_by_chunks gives to_vector)
template <typename Result, typename DenseOfVars>
Result csr_extract_w_of_a_dense_matrix_by_chunks(const DenseOfVars& A);
}  // namespace chunked_functions
}  // namespace nico
#endif

namespace stan {
namespace math {

/** \addtogroup csr_format
 *  @{
 */

/* Extract the non-zero values from a sparse matrix.
 *
 * @tparam T type of elements in the matrix
 * @param[in] A sparse matrix.
 * @return Vector of non-zero entries of A.
 */
template <typename T>
const Eigen::Matrix<T, -1, 1> csr_extract_w(
    const Eigen::SparseMatrix<T, Eigen::RowMajor>& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/csr_extract_w.hpp (agent 031, 25 Nov): a sparse matrix of vars with
  ////  more than min(49, chunk_size) non-zeros during an evaluation; the result a handle with no rows of its own, the
  ////  engine's held column over two stores of the evaluation, filled in by reference, as cumulative_sum.hpp:83-85)
  if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.nonZeros()))) {
      stan::plain_type_t<Eigen::Map<const Eigen::Matrix<T, -1, 1>>> nico_result;
      ::nico::chunked_functions::csr_extract_w_by_chunks(nico_result, A);
      return nico_result;
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(49, chunk_size) elements; a
    ////  sparse matrix of numbers is data, never stopped)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_extract_w", static_cast<long>(A.nonZeros()));
  }
#if 0
  //// (the earlier route of this overload, commented out by agent 031, 25 Nov: it grew a whole vector by append_row
  ////  during sampling)
  if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
    const Eigen::Index a_nonzeros = A.nonZeros();
    if (a_nonzeros > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
      const Eigen::Index s_seed = std::max<Eigen::Index>(
          65,
          a_nonzeros);
      const Eigen::Matrix<T, -1, 1> z_seed
          = stan::math::rep_vector(
                T(0.0),
                static_cast<int>(s_seed));
      if (reinterpret_cast<const Eigen::DenseStorage<T, -1, -1, 1, 0>&>(
              z_seed).nico_holds_an_operation()) {
        Eigen::Matrix<T, -1, 1> w_acc = z_seed;
        for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < a_nonzeros; pos += nico_piece) {
          const Eigen::Index blk = (a_nonzeros - pos < nico_piece) ? (a_nonzeros - pos) : nico_piece;
          Eigen::Map<Eigen::Matrix<T, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
          for (Eigen::Index q = 0; q < blk; q++) {
            tile.coeffRef(q) = *(A.valuePtr() + pos + q);
          }
          w_acc = stan::math::append_row(
              w_acc,
              tile);
        }
        return stan::math::tail(
            w_acc,
            static_cast<int>(a_nonzeros));
      }
    }
  }
#endif
#endif
  auto a_nonzeros = A.nonZeros();
  Eigen::Matrix<T, -1, 1> w
      = Eigen::Matrix<T, -1, 1>::Zero(a_nonzeros);
  for (int nze = 0; nze < a_nonzeros; ++nze) {
    w[nze] = *(A.valuePtr() + nze);
  }
  return w;
}

/* Extract the non-zero values from a dense matrix by converting
 * to sparse and calling the sparse matrix extractor.
 *
 * @tparam T type of elements in the matrix
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 *
 * @param[in] A dense matrix.
 * @return Vector of non-zero entries of A.
 */
template <typename T, require_eigen_dense_base_t<T>* = nullptr>
const Eigen::Matrix<scalar_type_t<T>, -1, 1> csr_extract_w(
    const T& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 031, 25 Nov: a dense matrix of vars has no chunked route yet (the count of its non-zeros is read from its
  ////  values); above min(49, chunk_size) elements during an evaluation it stops, naming the call. The earlier
  ////  held-operation route below grew whole vectors by append_row during sampling and is commented out)
  if constexpr (stan::is_var<scalar_type_t<T>>::value) {
    //// (chunk by chunk, functions/csr_extract_w.hpp: the engine's one rearrangement over A's kept elements in row-major
    ////  order, as stock's sparseView then csr_extract_w(B) below; the stop stays for every call the route does not take)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size()))) {
      return ::nico::chunked_functions::csr_extract_w_of_a_dense_matrix_by_chunks<
          Eigen::Matrix<scalar_type_t<T>, -1, 1>>(A);
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_extract_w", static_cast<long>(A.size()));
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
        const Eigen::Index S_seed = std::max<Eigen::Index>(
            65,
            (R > C) ? R : C);
        vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(S_seed));
        if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
          throw std::logic_error("nico::auto_chunking: csr_extract_w requires chunked seed for held matrix");
        }
        vec_t w_acc = z_seed;
        Eigen::Index nnz = 0;
        Eigen::Matrix<stan::math::var_value<double>, -1, 1> tile
            = ::nico::chunked_var::stans_own_body(
                []() -> Eigen::Matrix<stan::math::var_value<double>, -1, 1> {
                  return Eigen::Matrix<stan::math::var_value<double>, -1, 1>(50);
                });
        Eigen::Index nb = 0;
        for (Eigen::Index r = 0; r < R; r++) {
          for (Eigen::Index c = 0; c < C; c++) {
            const stan::math::var_value<double> val = elem_at(
                r,
                c);
            if (!(val.val() == 0.0)) {
              tile.coeffRef(nb++) = val;
              nnz++;
              if (nb == 50) {
                w_acc = stan::math::append_row(
                    w_acc,
                    tile);
                nb = 0;
              }
            }
          }
        }
        if (nb > 0) {
          vec_t piece = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
            vec_t p(nb);
            for (Eigen::Index k = 0; k < nb; k++) p.coeffRef(k) = tile.coeff(k);
            return p;
          });
          w_acc = append_row(w_acc, piece);
        }
        if (nnz == 0) return vec_t(0);
        return tail(w_acc, static_cast<int>(nnz));
      }
    }
  }
#endif
#endif
  // conversion to sparse seems to touch data twice, so we need to call to_ref
  Eigen::SparseMatrix<scalar_type_t<T>, Eigen::RowMajor> B
      = to_ref(A).sparseView();
  return csr_extract_w(B);
}

/** @} */  // end of csr_format group

}  // namespace math
}  // namespace stan

#endif
