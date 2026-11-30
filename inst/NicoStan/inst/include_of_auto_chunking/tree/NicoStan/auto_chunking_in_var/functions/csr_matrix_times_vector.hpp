#pragma once
//// csr_matrix_times_vector chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths
//// of stan/math/rev/fun/csr_matrix_times_vector.hpp. The forward: row i of the result is the sum over the row's
//// non-zeros k (u[i] - 1 <= k < u[i + 1] - 1) of w_k times b at column v[k] - 1, in k order, as Stan's row-major
//// sparse times dense adds them (w_mat_arena.val() * value_of(b_arena)). The reverse, as Stan's csr_adjoint::chain:
//// first w.adj() += res.adj() * b.val().transpose() (w_k's adjoint += res_i's adjoint times b at column v[k] - 1),
//// then b.adj() += w.val().transpose() * res.adj() (b at column v[k] - 1 takes w_k times res_i's adjoint). The
//// operands' nodes, the two index lists (u - 1 and v - 1, each an exact whole number) and the result's values and
//// adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation); the rows are cut by the
//// calculator (rows_of_a_chunk_by_the_calculator); one node, made before the result is handed back, so its reverse
//// runs after every reader of the result. The result is the caller's, filled in by reference. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/csr_matrix_times_vector_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/check_size_match.hpp>
#include <stan/math/prim/err/check_range.hpp>
#include <stan/math/prim/fun/csr_u_to_z.hpp>
#include <algorithm>
#include <vector>

namespace nico {
namespace chunked_functions {

class node_of_csr_matrix_times_vector_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks& w_;
      operand_run_by_chunks& b_;
      const double* u_;
      const double* v_;
      const double* result_adjoints_;
      const long m_;
      const long rows_of_a_chunk_;

      node_of_csr_matrix_times_vector_run_by_chunks(const operand_run_by_chunks& w,
                                                     const operand_run_by_chunks& b,
                                                     const double* u,
                                                     const double* v,
                                                     const double* result_adjoints,
                                                     const long m,
                                                     const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            w_(a_record_in_the_store_of_the_evaluation(w)),
            b_(a_record_in_the_store_of_the_evaluation(b)),
            u_(u),
            v_(v),
            result_adjoints_(result_adjoints),
            m_(m),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            //// (Stan's first line: w_mat.adj() += res.adj() * b.val().transpose(), the non-zeros only)
            if (w_.has_vars) {
                  for (long s = 0; s < m_; s += rows_of_a_chunk_) {
                        const long e = std::min(m_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              const long first = static_cast<long>(u_[i]);
                              const long end = static_cast<long>(u_[i + 1]);
                              for (long k = first; k < end; k++) {
                                    w_.add_to_the_adjoint(k, result_adjoints_[i] * b_.value(static_cast<long>(v_[k])));
                              }
                        }
                  }
            }
            //// (Stan's second line: b.adj() += w_mat.val().transpose() * res.adj())
            if (b_.has_vars) {
                  for (long s = 0; s < m_; s += rows_of_a_chunk_) {
                        const long e = std::min(m_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              const long first = static_cast<long>(u_[i]);
                              const long end = static_cast<long>(u_[i + 1]);
                              for (long k = first; k < end; k++) {
                                    b_.add_to_the_adjoint(static_cast<long>(v_[k]), w_.value(k) * result_adjoints_[i]);
                              }
                        }
                  }
            }

      }

};

template <typename Result, typename T1, typename T2>
void csr_matrix_times_vector_by_chunks(Result& result,
                                       const int m,
                                       const int n,
                                       const T1& w,
                                       const std::vector<int>& v,
                                       const std::vector<int>& u,
                                       const T2& b) {

      namespace ac = ::nico::auto_chunking;
      //// (Stan's own checks, as stock makes them)
      stan::math::check_positive("csr_matrix_times_vector", "m", m);
      stan::math::check_positive("csr_matrix_times_vector", "n", n);
      stan::math::check_size_match("csr_matrix_times_vector", "n", n, "b", b.size());
      stan::math::check_size_match("csr_matrix_times_vector", "w", w.size(), "v", v.size());
      stan::math::check_size_match("csr_matrix_times_vector", "m", m, "u", u.size() - 1);
      stan::math::check_size_match("csr_matrix_times_vector", "u/z",
                                   u[m - 1] + stan::math::csr_u_to_z(u, m - 1) - 1, "v", v.size());
      for (int i : v) {
            stan::math::check_range("csr_matrix_times_vector", "v[]", n, i);
      }
      const long M = static_cast<long>(m);
      const long N_b = static_cast<long>(b.size());
      const long N_w = static_cast<long>(w.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(M, 32);
      //// (cut KP1d: w and b are read again in the reverse, after the call returned, so a column of numbers is copied
      ////  into the store chunk by chunk (kind 3) and a column of vars keeps its nodes (kind 1))
      operand_run_by_chunks w_o = operand_of_a_function_of_a_pair(w, N_w);
      operand_run_by_chunks b_o = operand_of_a_function_of_a_pair(b, N_b);
      //// (the operands' nodes into their stores chunk by chunk: b is read at any column, so all of it first)
      for (long s = 0; s < N_w; s += rows_of_a_chunk) fill_the_rows_of(w_o, w, s, std::min(N_w - s, rows_of_a_chunk));
      for (long s = 0; s < N_b; s += rows_of_a_chunk) fill_the_rows_of(b_o, b, s, std::min(N_b - s, rows_of_a_chunk));
      //// (Stan's u - 1 and v - 1 (its u_arena, v_arena), in the store of the evaluation)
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
      double* const result_values = ac::numbers_of_the_evaluation(M);
      double* const result_adjoints = ac::numbers_of_the_evaluation(M);
      for (long s = 0; s < M; s += rows_of_a_chunk) {
            const long e = std::min(M, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  double row_sum = 0.0;
                  const long first = static_cast<long>(u_store[i]);
                  const long end = static_cast<long>(u_store[i + 1]);
                  for (long k = first; k < end; k++) row_sum += w_o.value(k) * b_o.value(static_cast<long>(v_store[k]));
                  result_values[i] = row_sum;
                  result_adjoints[i] = 0.0;
            }
      }
      (void)(new node_of_csr_matrix_times_vector_run_by_chunks(w_o, b_o, u_store, v_store, result_adjoints, M,
                                                               rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operation over its values and adjoints,
      ////  as functions/cumulative_sum.hpp hands its result)
      ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, M, 1), M);

}

}  // namespace chunked_functions
}  // namespace nico
