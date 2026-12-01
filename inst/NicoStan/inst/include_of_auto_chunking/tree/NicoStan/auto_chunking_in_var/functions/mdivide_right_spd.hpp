#pragma once
//// mdivide_right_spd(b, A) of b (R x K or 1 x K) and a symmetric positive-definite K x K A, numbers or vars, chunk by
//// chunk (agent 101, 25 Nov). Stock's body (prim/fun/mdivide_right_spd.hpp): check_multiplicable, check_symmetric,
//// check_not_nan, then mdivide_left_spd(A, b^T)^T, whose reverse is stock's own (rev/fun/mdivide_left_spd.hpp:286-296).
//// A's LLT held once in the store, every row of b solved through it: functions/rows_solved_through_a_matrix_held_once.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_spd_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_low.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>

namespace nico {
namespace chunked_functions {

//// (a result of vars: stock's mdivide_left_spd(A, b^T)^T on stock's level-3 kernels, a chunk of b's rows after another.
////  X^T = L^-T L^-1 b^T by Eigen's own blocked triangular solves through A's LLT held once; the reverse stock's
////  rev/fun/mdivide_left_spd.hpp in its left form: adjB = A^-1 adjX^T by the same two solves, b's adjoints += adjB^T,
////  A's adjoints -= adjB X, a blocked product on each chunk; the packing panels in the store)
class node_of_mdivide_right_spd_by_chunks_of_rows final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks a_;
      matrix_operand_run_by_chunks b_;
      const double* factor_;
      const double* xt_values_;
      const double* x_adjoints_;
      double* work_;
      double* a_adjoint_work_;
      level3_blocking_in_the_store blocking_;
      const long R_;
      const long K_;
      const long rows_of_a_chunk_;

      node_of_mdivide_right_spd_by_chunks_of_rows(const matrix_operand_run_by_chunks& a,
                                                  const matrix_operand_run_by_chunks& b,
                                                  const double* factor,
                                                  const double* xt_values,
                                                  const double* x_adjoints,
                                                  double* work,
                                                  double* a_adjoint_work,
                                                  const level3_blocking_in_the_store& blocking,
                                                  const long R,
                                                  const long K,
                                                  const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            a_(a),
            b_(b),
            factor_(factor),
            xt_values_(xt_values),
            x_adjoints_(x_adjoints),
            work_(work),
            a_adjoint_work_(a_adjoint_work),
            blocking_(blocking),
            R_(R),
            K_(K),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const long R = R_;
            const long K = K_;
            if (a_.has_vars) {
                  for (long k = 0; k < K * K; k++) a_adjoint_work_[k] = 0.0;
            }
            for (long s = 0; s < R; s += rows_of_a_chunk_) {
                  const long m = std::min(R - s, rows_of_a_chunk_);
                  //// (stock: adjB = A^-1 res.adj() through the LLT, res.adj() the chunk's rows of adjX, transposed)
                  for (long j = 0; j < m; j++) {
                        for (long k = 0; k < K; k++) work_[k + j * K] = x_adjoints_[(s + j) + k * R];
                  }
                  blocked_triangle_solved_into<Eigen::Lower, Eigen::ColMajor>(factor_, K, work_, m, blocking_);
                  blocked_triangle_solved_into<Eigen::Upper, Eigen::RowMajor>(factor_, K, work_, m, blocking_);
                  //// (stock: arena_B.adj() += adjB, b's rows s.. the columns of b^T)
                  if (b_.has_vars) {
                        for (long j = 0; j < m; j++) {
                              for (long k = 0; k < K; k++) b_.add_to_the_adjoint((s + j) + k * R, work_[k + j * K]);
                        }
                  }
                  //// (stock: arena_A.adj() -= adjB * res.val().transpose(), the chunk's part)
                  if (a_.has_vars) {
                        blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(a_adjoint_work_, K, K, K, m, work_, K,
                                                                               xt_values_ + s * K, K, -1.0, blocking_);
                  }
            }
            if (a_.has_vars) {
                  for (long k = 0; k < K * K; k++) a_.add_to_the_adjoint(k, a_adjoint_work_[k]);
            }

      }

};

template <typename Plain, typename TB, typename TA>
inline result_of_rows_solved_t<Plain> mdivide_right_spd_by_chunks(const TB& b,
                                                                  const TA& A) {

      static constexpr const char* function = "mdivide_right_spd";
      stan::math::check_multiplicable(function, "b", b, "A", A);
      if constexpr (!std::is_same<typename Plain::Scalar, double>::value) {
            namespace ac = ::nico::auto_chunking;
            const long R = static_cast<long>(b.rows());
            const long K = static_cast<long>(A.rows());
            //// (cut MD1, as QF3: size slice chunks by exact per-slice stores x_values, x_adjoints, work, plus xt_values
            ////  when A has stan::math::var entries = (3 or 4)*K doubles instead of 0 bytes, avoiding thin-panel TRSM/GEMM)
            constexpr bool a_has_vars = !stan::is_constant_all<TA>::value;
            // const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
            const long rows_of_a_chunk
                = std::max(1L, rows_of_a_chunk_by_the_calculator(R, std::max(1L, K) * (a_has_vars ? 32L : 24L)));
            const long m_of_a_chunk = std::min(R, rows_of_a_chunk);
            const long elements_of_a_read = rows_of_a_chunk_by_the_calculator(K * K, 0);
            rows_solved_through_a_matrix_held_once h;
            h.R = R;
            h.K = K;
            h.f.K = K;
            h.f.factor = ac::numbers_of_the_evaluation(K * K);
            matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
            //// (stock: check_symmetric(function, "A", A_ref); check_not_nan(function, "A", A_ref), on the values in place)
            values_of_A_into_the_block(a_o, A, h.f.factor, K, elements_of_a_read, function, "A", true);
            //// (stock's mdivide_left_spd: its LLT of A and its not-positive-definite message)
            llt_of_the_block_held_once(h, "mdivide_left_spd");
            matrix_operand_run_by_chunks b_o = matrix_operand_of(b);
            //// (cut MS2: X^T is kept whole only when A has vars, the one case whose reverse reads it (the a-adjoint
            ////  product); with A of numbers each chunk is solved in work, the K x m room the reverse takes only after the
            ////  forward ends: the same copy in, the same two solves, the same transpose back)
            double* const xt_values = a_o.has_vars ? ac::numbers_of_the_evaluation(K * R) : nullptr;
            double* const x_values = ac::numbers_of_the_evaluation(R * K);
            double* const x_adjoints = ac::numbers_of_the_evaluation(R * K);
            double* const work = ac::numbers_of_the_evaluation(K * m_of_a_chunk);
            double* const a_adjoint_work = a_o.has_vars ? ac::numbers_of_the_evaluation(K * K) : nullptr;
            level3_blocking_in_the_store blocking(K, K, m_of_a_chunk, m_of_a_chunk);
            for (long s = 0; s < R * K; s += elements_of_a_read) fill_the_elements_of(b_o, b, s, std::min(R * K - s, elements_of_a_read));
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  double* const xt_of_the_chunk = xt_values != nullptr ? xt_values + s * K : work;
                  //// (b^T's columns s.., the chunk's rows of b)
                  for (long j = 0; j < m; j++) {
                        for (long k = 0; k < K; k++) xt_of_the_chunk[k + j * K] = b_o.value((s + j) + k * R);
                  }
                  //// (stock's LLT solve of mdivide_left_spd: L, then L^T)
                  blocked_triangle_solved_into<Eigen::Lower, Eigen::ColMajor>(h.f.factor, K, xt_of_the_chunk, m, blocking);
                  blocked_triangle_solved_into<Eigen::Upper, Eigen::RowMajor>(h.f.factor, K, xt_of_the_chunk, m, blocking);
                  //// (stock's transpose back: X's rows s..)
                  for (long j = 0; j < m; j++) {
                        for (long k = 0; k < K; k++) {
                              x_values[(s + j) + k * R] = xt_of_the_chunk[k + j * K];
                              x_adjoints[(s + j) + k * R] = 0.0;
                        }
                  }
            }
            (void)(new node_of_mdivide_right_spd_by_chunks_of_rows(a_o, b_o, h.f.factor, xt_values, x_adjoints, work,
                                                                   a_adjoint_work, blocking, R, K, rows_of_a_chunk));
            return result_of_vars_held_over_the_store<Plain>(x_values, x_adjoints, R, K);
      }
      rows_solved_through_a_matrix_held_once h;
      h.kind = static_cast<int>(matrix_held_for_rows::symmetric_factor);
      h.R = static_cast<long>(b.rows());
      h.K = static_cast<long>(A.rows());
      const long K = h.K;
      h.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(h.R, bytes_of_a_row_of<TB>() + 16);
      h.f.kind = static_cast<int>(factor_of_a_left_solve::llt);
      h.f.K = K;
      h.f.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, bytes_of_a_row_of<TB>() + 16);
      h.f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(A);
      //// (stock: check_symmetric(function, "A", A_ref); check_not_nan(function, "A", A_ref), on the values in place)
      values_of_A_into_the_block(a_o, A, h.f.factor, K, h.f.rows_of_a_chunk, function, "A", true);
      //// (stock's mdivide_left_spd: its LLT of A and its not-positive-definite message)
      llt_of_the_block_held_once(h, "mdivide_left_spd");
      const matrix_operand_run_by_chunks b_o = operand_of_b_read_by_chunks(b, h.R, K, h.rows_of_a_chunk);
      if constexpr (std::is_same<typename Plain::Scalar, double>::value) {
            return rows_of_numbers_solved<Plain>(h, b_o, false);
      } else {
            return rows_of_vars_solved<Plain>(h, a_o, b_o, false);
      }

}

}  // namespace chunked_functions
}  // namespace nico
