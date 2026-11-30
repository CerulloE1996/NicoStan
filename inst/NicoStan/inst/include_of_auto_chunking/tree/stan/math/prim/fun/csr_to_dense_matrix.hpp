#ifndef STAN_MATH_PRIM_FUN_CSR_TO_DENSE_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_CSR_TO_DENSE_MATRIX_HPP

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/csr_u_to_z.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_to_dense_matrix_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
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
 * Construct a dense Eigen matrix from the CSR format components.
 *
 * @tparam T type of the matrix
 * @param[in] m Number of matrix rows.
 * @param[in] n Number of matrix columns.
 * @param[in] w Values of non-zero matrix entries.
 * @param[in] v Column index for each value in w.
 * @param[in] u Index of where each row starts in w.
 * @return Dense matrix defined by previous arguments.
 * @throw std::domain_error If the arguments do not define a matrix.
 * @throw std::invalid_argument if m/n/w/v/u are not internally
 *   consistent, as defined by the indexing scheme.  Extractors are
 *   defined in Stan which guarantee a consistent set of m/n/w/v/u
 *   for a given sparse matrix.
 * @throw std::out_of_range if any of the indices are out of range.
 */
template <typename T>
inline Eigen::Matrix<value_type_t<T>, -1, -1>
csr_to_dense_matrix(int m, int n, const T& w, const std::vector<int>& v,
                    const std::vector<int>& u) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/csr_to_dense_matrix.hpp (agent 031, 25 Nov): w a column of vars, the
  ////  m x n result of min(49, chunk_size) elements or more during an evaluation; the result the engine's held
  ////  columns (or rows) over two stores of the evaluation, filled in by reference, as operations_piece_11.hpp 3748-3767)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    const long nico_elements = static_cast<long>(m) * static_cast<long>(n);
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)
        && ::nico::chunked_functions::rows_are_read_by_chunks(w)) {
      stan::plain_type_t<Eigen::Map<const Eigen::Matrix<value_type_t<T>, -1, -1>>> nico_result;
      if (::nico::chunked_functions::csr_to_dense_matrix_by_chunks(nico_result, m, n, w, v, u)) {
        return nico_result;
      }
    }
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more; a
    ////  column of numbers is data, never stopped)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("csr_to_dense_matrix", nico_elements);
  }
#endif
  using Eigen::Matrix;

  check_positive("csr_to_dense_matrix", "m", m);
  check_positive("csr_to_dense_matrix", "n", n);
  check_size_match("csr_to_dense_matrix", "m", m, "u", u.size() - 1);
  check_size_match("csr_to_dense_matrix", "w", w.size(), "v", v.size());
  check_size_match("csr_to_dense_matrix", "u/z",
                   u[m - 1] + csr_u_to_z(u, m - 1) - 1, "v", v.size());
  for (int i : v) {
    check_range("csr_to_dense_matrix", "v[]", n, i);
  }
#if 0
  //// (the earlier held-operation route of this file, commented out by agent 031, 25 Nov: it grew whole vectors by
  ////  append_row during sampling; the route above takes its calls)
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<value_type_t<T>, stan::math::var_value<double>>::value) {
    if (::nico::auto_chunking::more_than_one_chunk()) {
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      auto w_is_held = [&]() -> bool {
        if constexpr (std::is_same<std::decay_t<T>, vec_t>::value) {
          return reinterpret_cast<const col_st_t&>(w).nico_holds_an_operation();
        } else if constexpr (std::is_same<std::decay_t<T>, rv_t>::value) {
          return reinterpret_cast<const row_st_t&>(w).nico_holds_an_operation();
        } else {
          return false;
        }
      };
      const bool held_w = w_is_held();
      vec_t w_held_buf;
      if constexpr (std::is_same<std::decay_t<T>, rv_t>::value) {
        if (held_w) {
          w_held_buf = to_vector(w);
        }
      }
      auto w_at = [&](const Eigen::Index nze) -> v_t {
        if constexpr (std::is_same<std::decay_t<T>, vec_t>::value) {
          if (held_w) return ::nico::auto_chunking::element_of_a_held_vector(w, nze);
          return w.coeff(nze);
        } else if constexpr (std::is_same<std::decay_t<T>, rv_t>::value) {
          if (held_w) return ::nico::auto_chunking::element_of_a_held_vector(w_held_buf, nze);
          return w.coeff(nze);
        } else {
          scalar_seq_view<T> w_seq(w);
          return w_seq[static_cast<std::size_t>(nze)];
        }
      };
      for (int row_i = 0; row_i < m; row_i++) {
        const int row_nnz = csr_u_to_z(u, row_i);
        if (row_nnz > 0) {
          const int row_end_in_w = (u[static_cast<std::size_t>(row_i)] - stan::error_index::value) + row_nnz;
          check_range("csr_to_dense_matrix", "w", w.size(), row_end_in_w);
          for (int nze = u[static_cast<std::size_t>(row_i)] - stan::error_index::value; nze < row_end_in_w; nze++) {
            check_range("csr_to_dense_matrix", "j", n, v[static_cast<std::size_t>(nze)]);
          }
        }
      }
      const bool cut_m = ::nico::auto_chunking::buffer_can_wait(m)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m));
      const bool cut_n = ::nico::auto_chunking::buffer_can_wait(n)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n));
      const int w_sz = held_w ? static_cast<int>(w.size()) : 0;
      if (cut_m && (!cut_n || m >= n)) {
        const int S_m = (m > 65 ? (m > w_sz ? m : w_sz) : (65 > w_sz ? 65 : w_sz));
        vec_t z_seed = rep_vector(v_t(0.0), S_m);
        vec_t z_full = (S_m == m) ? z_seed : head(z_seed, m);
        if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait(m, n);
          bool all_ok = true;
          for (int j = 0; j < n; j++) {
            const int target_col = j + stan::error_index::value;
            bool col_has_nz = false;
            for (std::size_t k = 0; k < v.size(); k++) {
              if (v[k] == target_col) { col_has_nz = true; break; }
            }
            vec_t col_j;
            if (!col_has_nz) {
              col_j = z_full;
            } else {
              vec_t acc = z_seed;
              //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
              for (int pos = 0, nico_piece = static_cast<int>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); pos < m; pos += nico_piece) {
                const int blk = (m - pos < nico_piece) ? (m - pos) : nico_piece;
                bool blk_has_nz = false;
                for (int r = pos; r < pos + blk && !blk_has_nz; r++) {
                  const int row_nnz = csr_u_to_z(u, r);
                  const int start_nze = u[static_cast<std::size_t>(r)] - stan::error_index::value;
                  for (int nze = start_nze; nze < start_nze + row_nnz; nze++) {
                    if (v[static_cast<std::size_t>(nze)] == target_col) { blk_has_nz = true; break; }
                  }
                }
                if (!blk_has_nz) {
                  acc = append_row(acc, head(z_seed, blk));
                } else {
                  Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  ::nico::chunked_var::stans_own_body([&]() -> bool {
                    for (int k = 0; k < blk; k++) tile.coeffRef(k) = v_t(0.0);
                    return true;
                  });
                  for (int r = pos; r < pos + blk; r++) {
                    const int row_nnz = csr_u_to_z(u, r);
                    const int start_nze = u[static_cast<std::size_t>(r)] - stan::error_index::value;
                    for (int nze = start_nze; nze < start_nze + row_nnz; nze++) {
                      if (v[static_cast<std::size_t>(nze)] == target_col) {
                        tile.coeffRef(r - pos) = w_at(static_cast<Eigen::Index>(nze));
                      }
                    }
                  }
                  acc = append_row(acc, tile);
                }
              }
              col_j = tail(acc, m);
            }
            if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
              all_ok = false;
              break;
            }
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(j, h);
          }
          if (all_ok) return out;
        }
      } else if (cut_n) {
        const int S_n = (n > 65 ? (n > w_sz ? n : w_sz) : (65 > w_sz ? 65 : w_sz));
        vec_t z_seed = rep_vector(v_t(0.0), S_n);
        vec_t z_full = (S_n == n) ? z_seed : head(z_seed, n);
        if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait_in_rows(m, n);
          bool all_ok = true;
          for (int r = 0; r < m; r++) {
            const int row_nnz = csr_u_to_z(u, r);
            const int start_nze = u[static_cast<std::size_t>(r)] - stan::error_index::value;
            vec_t row_r;
            if (row_nnz == 0) {
              row_r = z_full;
            } else {
              vec_t acc = z_seed;
              //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
              for (int pos = 0, nico_piece = static_cast<int>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); pos < n; pos += nico_piece) {
                const int blk = (n - pos < nico_piece) ? (n - pos) : nico_piece;
                bool blk_has_nz = false;
                for (int nze = start_nze; nze < start_nze + row_nnz; nze++) {
                  const int cj = v[static_cast<std::size_t>(nze)] - stan::error_index::value;
                  if (cj >= pos && cj < pos + blk) { blk_has_nz = true; break; }
                }
                if (!blk_has_nz) {
                  acc = append_row(acc, head(z_seed, blk));
                } else {
                  Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  ::nico::chunked_var::stans_own_body([&]() -> bool {
                    for (int k = 0; k < blk; k++) tile.coeffRef(k) = v_t(0.0);
                    return true;
                  });
                  for (int nze = start_nze; nze < start_nze + row_nnz; nze++) {
                    const int cj = v[static_cast<std::size_t>(nze)] - stan::error_index::value;
                    if (cj >= pos && cj < pos + blk) {
                      tile.coeffRef(cj - pos) = w_at(static_cast<Eigen::Index>(nze));
                    }
                  }
                  acc = append_row(acc, tile);
                }
              }
              row_r = tail(acc, n);
            }
            if (!reinterpret_cast<const col_st_t&>(row_r).nico_holds_an_operation()) {
              all_ok = false;
              break;
            }
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_r).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_row(r, h);
          }
          if (all_ok) return out;
        }
      } else if (held_w) {
        Eigen::Matrix<stan::value_type_t<T>, -1, -1> result
            = ::nico::chunked_var::stans_own_body(
                  [&]() -> Eigen::Matrix<stan::value_type_t<T>, -1, -1> {
                    Eigen::Matrix<stan::value_type_t<T>, -1, -1> res(
                        m,
                        n);
                    for (int j = 0; j < n; j++) {
                      for (int i = 0; i < m; i++) {
                        res.coeffRef(
                            i,
                            j) = stan::value_type_t<T>(0.0);
                      }
                    }
                    return res;
                  });
        for (int r = 0; r < m; r++) {
          const int row_nnz = stan::math::csr_u_to_z(
              u,
              r);
          const int start_nze = u[static_cast<std::size_t>(r)] - stan::error_index::value;
          for (int nze = start_nze; nze < start_nze + row_nnz; nze++) {
            result.coeffRef(
                r,
                v[static_cast<std::size_t>(nze)] - stan::error_index::value)
                = w_at(static_cast<Eigen::Index>(nze));
          }
        }
        return result;
      }
      if constexpr (std::is_same<std::decay_t<T>, vec_t>::value
                    || std::is_same<std::decay_t<T>, rv_t>::value) {
        if (held_w) {
          (void)w.data();
        }
      }
    }
  }
#endif
#endif
  const auto& w_ref = to_ref(w);
  Matrix<value_type_t<T>, -1, -1> result(m, n);
  result.setZero();
  for (int row = 0; row < m; ++row) {
    int row_nnz = csr_u_to_z(u, row);

    if (row_nnz > 0) {
      int row_end_in_w = (u[row] - stan::error_index::value) + row_nnz;
      check_range("csr_to_dense_matrix", "w", w.size(), row_end_in_w);
      for (int nze = u[row] - stan::error_index::value; nze < row_end_in_w;
           ++nze) {
        // row is row index, v[nze] is column index. w[nze] is entry value.
        check_range("csr_to_dense_matrix", "j", n, v[nze]);
        result(row, v[nze] - stan::error_index::value) = w_ref.coeff(nze);
      }
    }
  }
  return result;
}
/** @} */  // end of csr_format group

}  // namespace math
}  // namespace stan

#endif
