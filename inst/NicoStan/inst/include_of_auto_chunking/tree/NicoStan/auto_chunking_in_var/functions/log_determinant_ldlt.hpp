#pragma once
//// log_determinant_ldlt of an LDLT_factor chunk by chunk (agent 090, 25 Nov; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/log_determinant_ldlt.hpp (and
//// prim/fun/log_determinant_ldlt.hpp for numbers). The factor is the one the LDLT_factor already holds (made by
//// make_ldlt_factor, in the storage made once as ldlt_of_the_held_numbers). The value is Stan's
//// sum(log(A.ldlt().vectorD().array())), a chunk of the diagonal at a time. For vars: A's elements read chunk by chunk
//// (matrix_operand_of, as functions/log_determinant.hpp, agent 047), Stan's arena_A_inv = Identity;
//// A.ldlt().solveInPlace(arena_A_inv) solved a chunk of columns at a time into a K x K piece of the store, and Stan's
//// reverse arena_A.adj() += log_det.adj() * arena_A_inv chunk by chunk over the elements through agent 047's
//// node_of_log_determinant_run_by_chunks (it adds f times the numbers it is given, here A^{-1} as Stan adds it).
//// Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_spd.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

template <typename F>
std::conditional_t<stan::is_var<stan::scalar_type_t<std::decay_t<decltype(std::declval<F&>().matrix())>>>::value,
                   stan::math::var, double>
log_determinant_ldlt_by_chunks(F& A) {

      namespace ac = ::nico::auto_chunking;
      using matrix_t = std::decay_t<decltype(A.matrix())>;
      constexpr bool of_vars = stan::is_var<stan::scalar_type_t<matrix_t>>::value;
      const long K = static_cast<long>(A.matrix().rows());
      const double log_det = sum_of_the_log_of_the_diagonal_by_chunks(A.ldlt(), K);
      if constexpr (!of_vars) {
            return log_det;
      } else {
            const long elements = K * static_cast<long>(A.matrix().cols());
            const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
            matrix_operand_run_by_chunks a_o = matrix_operand_of(A.matrix());
            for (long s = 0; s < elements; s += elements_of_a_chunk) {
                  const long n = std::min(elements, s + elements_of_a_chunk) - s;
                  fill_the_elements_of(a_o, A.matrix(), s, n);
            }
            double* const inverse = ac::numbers_of_the_evaluation(elements);
            inverse_by_the_ldlt_a_chunk_of_columns_at_a_time(A.ldlt(), inverse, K);
            return stan::math::var(
                new node_of_log_determinant_run_by_chunks(log_det, a_o, inverse, elements, elements_of_a_chunk));
      }

}

//// ---- log_determinant_ldlt of an LDLT factor held once in a held_factor_of_a_left_solve (kind ldlt), for a chunk's
//// nested tape (moved here from agent 097's ldlt_and_quad_form_of_a_block_held_once.hpp by agent 103, 25 Nov, #2's
//// dedupe; #3 read 097's maths as PASS). Value: prim/fun/log_determinant_ldlt.hpp, sum(log(A.ldlt().vectorD())),
//// the held factor's diagonal. Reverse: rev/fun/log_determinant_ldlt.hpp:33-36, A.adj += log_det.adj A^-1, A^-1
//// solved a chunk of columns at a time (each column 089's solve_with_the_held_factor of a column of the identity) in
//// the K x columns_of_a_chunk numbers of work given by the caller. A's adjoints go into the numbers given, or nowhere
//// (a var holding the number) when A is data.
class node_of_log_determinant_ldlt_of_the_held_factor final : public stan::math::vari {

public:
      held_factor_of_a_left_solve f_;
      double* a_adjoints_;
      double* work_;
      const long columns_of_a_chunk_;

      node_of_log_determinant_ldlt_of_the_held_factor(const double value,
                                                      const held_factor_of_a_left_solve& f,
                                                      double* a_adjoints,
                                                      double* work,
                                                      const long columns_of_a_chunk)
          : stan::math::vari(value),
            f_(f),
            a_adjoints_(a_adjoints),
            work_(work),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
            const long K = f_.K;
            for (long s = 0; s < K; s += columns_of_a_chunk_) {
                  const long m = std::min(K - s, columns_of_a_chunk_);
                  block_t inverse_c(work_, K, m);
                  inverse_c.setZero();
                  for (long jj = 0; jj < m; jj++) inverse_c(s + jj, jj) = 1.0;
                  //// (cut LDL1: LDLT and LLT both solve the chunk's m identity columns via BLAS3 TRSM; other kinds
                  ////  preserved in else)
                  if (f_.kind == static_cast<int>(factor_of_a_left_solve::ldlt)) {
                        const block_t factor(f_.factor, K, K);
                        solve_in_place_by_the_ldlt_of_a_block(factor, f_.transpositions, inverse_c);
                  } else if (f_.kind == static_cast<int>(factor_of_a_left_solve::llt)) {
                        const block_t factor(f_.factor, K, K);
                        factor.template triangularView<Eigen::Lower>().solveInPlace(inverse_c);
                        factor.template triangularView<Eigen::Lower>().transpose().solveInPlace(inverse_c);
                  } else {
                        for (long jj = 0; jj < m; jj++) solve_with_the_held_factor(f_, work_ + jj * K);
                  }
                  block_t(a_adjoints_ + s * K, K, m) += adj_ * inverse_c;
            }

      }

};

inline stan::math::var log_determinant_ldlt_of_the_held_factor(const held_factor_of_a_left_solve& f,
                                                               double* a_adjoints,
                                                               double* work,
                                                               const long columns_of_a_chunk) {

      //// (cut MST1: an LLT factor's log determinant is 2 sum log L_kk; an LDLT's, sum log D_kk, as before)
      const double sum_of_the_log_of_the_diagonal
          = Eigen::Map<Eigen::Matrix<double, -1, -1>>(f.factor, f.K, f.K).diagonal().array().log().sum();
      const double value = f.kind == static_cast<int>(factor_of_a_left_solve::llt) ? 2.0 * sum_of_the_log_of_the_diagonal
                                                                                    : sum_of_the_log_of_the_diagonal;
      if (a_adjoints == nullptr) return stan::math::var(value);
      return stan::math::var(new node_of_log_determinant_ldlt_of_the_held_factor(
          value, f, a_adjoints, work, std::max(1L, std::min(f.K, columns_of_a_chunk))));

}

}  // namespace chunked_functions
}  // namespace nico
