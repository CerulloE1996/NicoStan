#pragma once
//// csr_to_dense_matrix of a column of vars chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/fun/csr_to_dense_matrix.hpp: the m x n result set to zero, then for each row
//// and each of its non-zeros nze, result(row, v[nze] - 1) = w[nze], with stock's checks. The result's values and
//// adjoints sit in the store of the evaluation made once (column-major, element k = row + col m), cut by the
//// calculator; the result is handed back as the engine hands back a held matrix (operations_piece_11.hpp 3748-3767:
//// one held column per column when the rows are cut, else one held row per row). One node, made before the result is
//// handed back: its reverse adds the result's adjoint at (row, v[nze] - 1) to w[nze]'s adjoint, chunk by chunk over
//// the rows. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_to_dense_matrix_declared.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <stan/math/prim/err/check_range.hpp>
#include <stan/math/prim/fun/csr_u_to_z.hpp>
#include <algorithm>
#include <vector>

namespace nico {
namespace chunked_functions {

//// A1 (#2's ruling 21:44, #3's QC 21:5x; agent 099, 25 Nov; the text above is of before it): stock's
//// csr_to_dense_matrix has no partials of its own (prim/fun only); its body makes result(m, n), result.setZero() (one
//// Scalar(0), Eigen's scalar_constant_op, copied into every element), then result(row, v[nze] - 1) = w_ref.coeff(nze),
//// w's own var. So each chunk now places the same vars, in stock's order: one Stan var(0.0) made once for the call,
//// copied into every element chunk by chunk, then, row by row chunk by chunk, w's own vars at their places, with
//// stock's checks in stock's order. No new vari carries an adjoint that Stan would not have made; no partial is
//// written here. The result's vars sit in the store of the evaluation made once (numbers_of_the_evaluation, as
//// functions/ordered_free.hpp:137-138), read in place by the engine's own read of vars (read_of_the_parameters,
//// operations_piece_02.hpp:164-192). The hand adjoints are kept below, never compiled.
template <typename Result, typename T>
bool csr_to_dense_matrix_by_chunks(Result& result,
                                   const int m,
                                   const int n,
                                   const T& w,
                                   const std::vector<int>& v,
                                   const std::vector<int>& u) {

      namespace ac = ::nico::auto_chunking;
      const long M = static_cast<long>(m);
      const long N = static_cast<long>(n);
      //// (Stan's own checks, as stock makes them)
      stan::math::check_positive("csr_to_dense_matrix", "m", m);
      stan::math::check_positive("csr_to_dense_matrix", "n", n);
      stan::math::check_size_match("csr_to_dense_matrix", "m", m, "u", u.size() - 1);
      stan::math::check_size_match("csr_to_dense_matrix", "w", w.size(), "v", v.size());
      stan::math::check_size_match("csr_to_dense_matrix", "u/z",
                                   u[m - 1] + stan::math::csr_u_to_z(u, m - 1) - 1, "v", v.size());
      for (int i : v) {
            stan::math::check_range("csr_to_dense_matrix", "v[]", n, i);
      }
      const long elements = M * N;
      //// (the calculator's chunk sizes: over the elements, one var written, 8 bytes; over the rows, a row's u and its
      ////  non-zeros' v and w read)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 8);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(M, 32);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a var is one node's pointer, one number");
      stan::math::var* const x = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(elements));
      //// (stock: result.setZero(), one Scalar(0) copied into every element)
      stan::math::var zero;
      {
            ac::inside_the_engine in_a_chunk;
            zero = stan::math::var(0.0);
      }
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            for (long k = s; k < e; k++) {
                  new (&x[k]) stan::math::var(zero);
            }
      }
      //// (stock's loop: each row's non-zeros, with its check_range of w and of the column; w's own vars, read where
      ////  they are, as stock's w_ref = to_ref(w) of a plain vector reads them)
      //// (cut CSR1: a held w (nico_holds_an_operation) must not call w.data(), which forces w whole; read w in slices
      ////  bounded by the calculator over nnz through vars_of_the_operation_at_rows, reusing one workspace index buffer;
      ////  a plain w keeps w.data(), as functions/diag_matrix.hpp:85-103)
      // const stan::math::var* const w_elements = w.data();
      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      const long nnz = static_cast<long>(w.size());
      bool w_is_held = false;
      std::uintptr_t w_operation = 0;
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            const auto& w_storage = ac::storage_of(const_cast<std::decay_t<T>&>(w));
            if (w_storage.nico_holds_an_operation()) {
                  w_is_held = true;
                  w_operation = w_storage.nico_operation();
            }
      }
      const stan::math::var* const w_elements = w_is_held ? nullptr : w.data();
      const long nnz_of_a_chunk = (w_is_held && nnz > 0) ? rows_of_a_chunk_by_the_calculator(nnz, 16L) : 0L;
      long* const w_indices = (w_is_held && nnz_of_a_chunk > 0)
                                  ? reinterpret_cast<long*>(ac::numbers_of_the_evaluation(nnz_of_a_chunk))
                                  : nullptr;
      long w_chunk_start = 0;
      long w_chunk_end = 0;
      const stan::math::var* w_of_the_chunk = nullptr;
      for (long s = 0; s < M; s += rows_of_a_chunk) {
            const long e = std::min(M, s + rows_of_a_chunk);
            ac::inside_the_engine in_a_chunk;
            for (long row = s; row < e; row++) {
                  const int row_nnz = stan::math::csr_u_to_z(u, static_cast<int>(row));
                  if (row_nnz > 0) {
                        const int row_end_in_w = (u[row] - stan::error_index::value) + row_nnz;
                        stan::math::check_range("csr_to_dense_matrix", "w", w.size(), row_end_in_w);
                        for (int nze = u[row] - stan::error_index::value; nze < row_end_in_w; nze++) {
                              stan::math::check_range("csr_to_dense_matrix", "j", n, v[nze]);
                              // x[row + static_cast<long>(v[nze] - stan::error_index::value) * M] = w_elements[nze];
                              if (w_is_held) {
                                    const long nze_l = static_cast<long>(nze);
                                    if (nze_l < w_chunk_start || nze_l >= w_chunk_end) {
                                          const long c_len = std::min(nnz - nze_l, nnz_of_a_chunk);
                                          for (long q = 0; q < c_len; q++) w_indices[q] = nze_l + q;
                                          w_of_the_chunk = ac::vars_of_the_operation_at_rows(w_operation, w_indices, c_len);
                                          w_chunk_start = nze_l;
                                          w_chunk_end = nze_l + c_len;
                                    }
                                    x[row + static_cast<long>(v[nze] - stan::error_index::value) * M]
                                        = w_of_the_chunk[nze_l - w_chunk_start];
                              } else {
                                    x[row + static_cast<long>(v[nze] - stan::error_index::value) * M] = w_elements[nze];
                              }
                        }
                  }
            }
      }
      ac::read_of_the_parameters(result, x, M, N);
      return true;

}

#ifdef NICOSTAN_THE_HAND_ADJOINTS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand adjoints of before #2's A1 ruling of 21:44, kept, never compiled)
class node_of_csr_to_dense_matrix_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks w_;
      const double* u_;
      const double* v_;
      const double* result_adjoints_;
      const long m_;
      const long rows_of_a_chunk_;

      node_of_csr_to_dense_matrix_run_by_chunks(const operand_run_by_chunks& w,
                                                const double* u,
                                                const double* v,
                                                const double* result_adjoints,
                                                const long m,
                                                const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            w_(w),
            u_(u),
            v_(v),
            result_adjoints_(result_adjoints),
            m_(m),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            for (long s = 0; s < m_; s += rows_of_a_chunk_) {
                  const long e = std::min(m_, s + rows_of_a_chunk_);
                  for (long row = s; row < e; row++) {
                        const long first = static_cast<long>(u_[row]);
                        const long end = static_cast<long>(u_[row + 1]);
                        for (long nze = first; nze < end; nze++) {
                              w_.add_to_the_adjoint(nze, result_adjoints_[row + static_cast<long>(v_[nze]) * m_]);
                        }
                  }
            }

      }

};

template <typename Result, typename T>
bool csr_to_dense_matrix_by_chunks(Result& result,
                                   const int m,
                                   const int n,
                                   const T& w,
                                   const std::vector<int>& v,
                                   const std::vector<int>& u) {

      namespace ac = ::nico::auto_chunking;
      const long M = static_cast<long>(m);
      const long N = static_cast<long>(n);
      if (!ac::rows_are_cut(M) && !ac::rows_are_cut(N)) return false;
      //// (Stan's own checks, as stock makes them)
      stan::math::check_positive("csr_to_dense_matrix", "m", m);
      stan::math::check_positive("csr_to_dense_matrix", "n", n);
      stan::math::check_size_match("csr_to_dense_matrix", "m", m, "u", u.size() - 1);
      stan::math::check_size_match("csr_to_dense_matrix", "w", w.size(), "v", v.size());
      stan::math::check_size_match("csr_to_dense_matrix", "u/z",
                                   u[m - 1] + stan::math::csr_u_to_z(u, m - 1) - 1, "v", v.size());
      for (int i : v) {
            stan::math::check_range("csr_to_dense_matrix", "v[]", n, i);
      }
      const long N_w = static_cast<long>(w.size());
      const long elements = M * N;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(M, 32);
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      operand_run_by_chunks w_o = operand_of(w, N_w);
      for (long s = 0; s < N_w; s += rows_of_a_chunk) fill_the_rows_of(w_o, w, s, std::min(N_w - s, rows_of_a_chunk));
      //// (Stan's u - 1 and v - 1, in the store of the evaluation, each an exact whole number)
      double* const u_store = ac::numbers_of_the_evaluation(M + 1);
      double* const v_store = ac::numbers_of_the_evaluation(N_w);
      for (long s = 0; s <= M; s += rows_of_a_chunk) {
            const long e = std::min(M + 1, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) u_store[i] = static_cast<double>(u[i] - 1);
      }
      for (long s = 0; s < N_w; s += rows_of_a_chunk) {
            const long e = std::min(N_w, s + rows_of_a_chunk);
            for (long k = s; k < e; k++) v_store[k] = static_cast<double>(v[k] - 1);
      }
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      //// (Stan's result.setZero(), chunk by chunk over the elements)
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  result_values[k] = 0.0;
                  result_adjoints[k] = 0.0;
            }
      }
      //// (Stan's loop: each row's non-zeros, with its check_range of w and of the column)
      for (long s = 0; s < M; s += rows_of_a_chunk) {
            const long e = std::min(M, s + rows_of_a_chunk);
            for (long row = s; row < e; row++) {
                  const int row_nnz = stan::math::csr_u_to_z(u, static_cast<int>(row));
                  if (row_nnz > 0) {
                        const int row_end_in_w = (u[row] - stan::error_index::value) + row_nnz;
                        stan::math::check_range("csr_to_dense_matrix", "w", w.size(), row_end_in_w);
                        for (int nze = u[row] - stan::error_index::value; nze < row_end_in_w; ++nze) {
                              stan::math::check_range("csr_to_dense_matrix", "j", n, v[nze]);
                              result_values[row + static_cast<long>(v[nze] - stan::error_index::value) * M]
                                  = w_o.value(nze);
                        }
                  }
            }
      }
      (void)(new node_of_csr_to_dense_matrix_run_by_chunks(w_o, u_store, v_store, result_adjoints, M,
                                                           rows_of_a_chunk));
      //// (handed back as the engine hands back a held matrix, operations_piece_11.hpp 3748-3767)
      auto& st = reinterpret_cast<ac::var_matrix_storage&>(result);
      if (ac::rows_are_cut(M) && (!ac::rows_are_cut(N) || M >= N)) {
            st.nico_wait(M, N);
            for (long c = 0; c < N; c++) {
                  st.nico_hold_the_column(c, ac::hold_an_arena_column_with_adjoints(result_values + c * M,
                                                                                   result_adjoints + c * M, M, 1));
            }
      } else {
            st.nico_wait_in_rows(M, N);
            for (long r = 0; r < M; r++) {
                  st.nico_hold_the_row(r, ac::hold_an_arena_column_with_adjoints(result_values + r,
                                                                                result_adjoints + r, N, M));
            }
      }
      return true;

}
#endif

}  // namespace chunked_functions
}  // namespace nico
