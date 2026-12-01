#pragma once
//// wishart_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562).
//// Stock (stan/math/prim/prob/wishart_lpdf.hpp) has no partials of its own: its gradient is Stan's autodiff through the
//// calls of its body. So the chunks run those calls in stock's order, and every partial is the partial of one call, from
//// that call's own stock rev file, chained in the order Stan's reverse runs them (agent 097, 25 Nov, A1 ruling of #2
//// 21:44):
////   ldlt_W = make_ldlt_factor(W), ldlt_S = make_ldlt_factor(S), their checks     (Eigen's LDLT, in place on a block)
////   lp -= nu k HALF_LOG_TWO; lp -= lmgamma(k, 0.5 nu)            (Stan's own scalar functions, run on nu as stock does)
////   lp -= 0.5 nu log_determinant_ldlt(ldlt_S)          (rev/fun/log_determinant_ldlt.hpp:33-36: A.adj += adj A^-1)
////   lp -= 0.5 trace(mdivide_left_ldlt(ldlt_S, W))      (rev/fun/trace.hpp:29: res.adj's diagonal += adj;
////                                                       rev/fun/mdivide_left_ldlt.hpp:46-49: adjB = A.solve(res.adj),
////                                                       A.adj -= adjB res^T, B.adj += adjB)
////   lp += 0.5 (nu - k - 1) log_determinant_ldlt(ldlt_W)              (log_determinant_ldlt.hpp:33-36 again)
//// nu's partials are Stan's own autodiff of these scalar products (nu a var times a number). Stan's reverse runs the
//// last first: W.adj = 0.5 (nu - k - 1) W^-1; then trace and mdivide_left_ldlt: W.adj += adjB, S.adj -= adjB res^T;
//// then S.adj += -0.5 nu S^-1. The two LDLT factors are each held once in one k x k block of the store of the evaluation
//// (as stock's LDLT_factor holds them), made by Eigen's own ldlt_inplace<Lower>::unblocked (agent 077's
//// ldlt_in_place_of_a_block, functions/inv_wishart_rng.hpp) and solved by Eigen's own LDLT solve step for step
//// (solve_in_place_by_the_ldlt_of_a_block, same file). Every working matrix (the chunk's columns of res, of an inverse,
//// of adjB) is k x columns_of_a_chunk, one block each, taken once and reused for every chunk of columns, the last chunk a
//// view of it: A^-1 = A.solve(I) and res = A.solve(W) are run column chunk by column chunk, and adjB res^T as the sum
//// over the chunks of adjB_c res_c^T, Eigen's own product added into S's partials. Stan's checks run on the blocks; only
//// when one fails does stock's own check run on the whole operand, to throw Stan's message. Nothing bigger than
//// min(50, chunk_size) is made outside the store.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_rng.hpp>
//// (22:5x, agent 103, #2's dedupe: 097's held routes now sit in their own files on 089's held_factor_of_a_left_solve:
////  log_determinant_ldlt_of_the_held_factor (functions/log_determinant_ldlt.hpp) and
////  mdivide_left_ldlt_of_a_block_of_the_held_factor (functions/solve_of_a_column_through_a_factor_held_once.hpp);
////  the maths are the same)
// #include <NicoStan/auto_chunking_in_var/functions/ldlt_and_quad_form_of_a_block_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <type_traits>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// REDONE 22:0x (agent 097; #2's and #3's QC of 21:5x): no partial is written by hand. Each chunk makes its own vars in
//// a nested_rev_autodiff (the engine's way of running Stan's own body, operations_piece_09.hpp 2040-2052) and runs
//// stock's own calls on them through ::nico::chunked_var::stans_own_body in stock's order; grad() gives Stan's own
//// adjoints, copied into the operand store. The K x K calls are the block routes of
//// functions/ldlt_and_quad_form_of_a_block_held_once.hpp (each a node of the chunk's tape whose chain() is stock's own
//// reverse, line for line, adding the factor's adjoints into its operand's partials):
////   the terms read once (one nested scope): - nu k HALF_LOG_TWO - lmgamma(k, 0.5 nu) - 0.5 nu log_determinant_ldlt(ldlt_S)
////     + 0.5 (nu - k - 1) log_determinant_ldlt(ldlt_W), on nu as a new var
////   the columns of W, chunk by chunk: - 0.5 trace(mdivide_left_ldlt(ldlt_S, block)), the block's share of the trace
////     (the diagonal of res in the block's columns), the block's columns of W new vars of the chunk
//// The version of 21:5x, which wrote the chain rule by hand, is kept below as a comment.
template <bool WHasVars, bool NuHasVars, bool SHasVars>
class node_of_wishart_lpdf_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks w_m_;
      matrix_operand_run_by_chunks s_m_;
      const double* w_adjoints_;
      const double* s_adjoints_;
      stan::math::vari* nu_node_;
      const double d_nu_;
      const long R_;
      const long rows_of_a_chunk_;

      node_of_wishart_lpdf_run_by_chunks(const double value,
                                         const matrix_operand_run_by_chunks& w_m,
                                         const matrix_operand_run_by_chunks& s_m,
                                         const double* w_adjoints,
                                         const double* s_adjoints,
                                         stan::math::vari* nu_node,
                                         const double d_nu,
                                         const long R,
                                         const long rows_of_a_chunk)
          : stan::math::vari(value),
            w_m_(w_m),
            s_m_(s_m),
            w_adjoints_(w_adjoints),
            s_adjoints_(s_adjoints),
            nu_node_(nu_node),
            d_nu_(d_nu),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const double a = this->adj_;
            if constexpr (WHasVars) {
                  for (long s = 0; s < R_; s += rows_of_a_chunk_) {
                        const long e_end = std::min(R_, s + rows_of_a_chunk_);
                        for (long e = s; e < e_end; e++) {
                              w_m_.add_to_the_adjoint(e, a * w_adjoints_[e]);
                        }
                  }
            }
            if constexpr (NuHasVars) {
                  if (nu_node_ != nullptr) nu_node_->adj_ += a * d_nu_;
            }
            if constexpr (SHasVars) {
                  for (long s = 0; s < R_; s += rows_of_a_chunk_) {
                        const long e_end = std::min(R_, s + rows_of_a_chunk_);
                        for (long e = s; e < e_end; e++) {
                              s_m_.add_to_the_adjoint(e, a * s_adjoints_[e]);
                        }
                  }
            }

      }

};

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> wishart_lpdf_by_chunks(const T_y& W,
                                                                const T_dof& nu,
                                                                const T_scale& S) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::include_summand;
      static constexpr const char* function = "wishart_lpdf";
      const long k = static_cast<long>(W.rows());
      stan::math::check_size_match(function, "Rows of random variable", W.rows(), "columns of scale parameter",
                                   S.rows());
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      stan::math::check_square(function, "random variable", W);
      stan::math::check_square(function, "scale parameter", S);
      const double nu_val = number_of(nu);
      constexpr bool W_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool S_has_vars = !stan::is_constant_all<T_scale>::value;
      const long R = k * k;
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, k));
      matrix_operand_run_by_chunks w_m = matrix_operand_of(W);
      matrix_operand_run_by_chunks s_m = matrix_operand_of(S);
      double* const W_adjoints = W_has_vars ? ac::numbers_of_the_evaluation(R) : nullptr;
      double* const S_adjoints = S_has_vars ? ac::numbers_of_the_evaluation(R) : nullptr;
      held_factor_of_a_left_solve hW;
      held_factor_of_a_left_solve hS;
      hW.kind = hS.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      hW.K = hS.K = k;
      hW.rows_of_a_chunk = hS.rows_of_a_chunk = columns_of_a_chunk;
      hW.factor = ac::numbers_of_the_evaluation(R);
      hS.factor = ac::numbers_of_the_evaluation(R);
      double* const work_of_the_routes = ac::numbers_of_the_evaluation(2 * k * columns_of_a_chunk);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> W_factor(hW.factor, k, k);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> S_factor(hS.factor, k, k);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_elements_of(w_m, W, s, n);
            fill_the_elements_of(s_m, S, s, n);
            for (long e = s; e < s + n; e++) {
                  hW.factor[e] = w_m.value(e);
                  hS.factor[e] = s_m.value(e);
                  if constexpr (W_has_vars) W_adjoints[e] = 0.0;
                  if constexpr (S_has_vars) S_adjoints[e] = 0.0;
            }
      }
      const auto symmetric_in_the_block = [&](const Eigen::Map<Eigen::Matrix<double, -1, -1>>& y) {
            bool symmetric = true;
            for (long m = 0; m < k; m++) {
                  for (long n = m + 1; n < k; n++) {
                        symmetric = symmetric && (std::fabs(y(m, n) - y(n, m)) <= stan::math::CONSTRAINT_TOLERANCE);
                  }
            }
            return symmetric;
      };
      if (!symmetric_in_the_block(W_factor) || !symmetric_in_the_block(S_factor)) {
            stan::math::check_symmetric(function, "random variable", W_factor);
            stan::math::check_symmetric(function, "scale parameter", S_factor);
      }
      bool W_is_positive = false;
      bool S_is_positive = false;
      const bool W_factored = ldlt_in_place_of_a_block(W_factor, hW.transpositions, W_is_positive);
      if (!W_factored || !W_is_positive || !(W_factor.diagonal().array() > 0).all()) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_elements_of(w_m, W, s, n);
                  for (long e = s; e < s + n; e++) hW.factor[e] = w_m.value(e);
            }
            auto ldlt_W = stan::math::make_ldlt_factor(W_factor);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of random variable", ldlt_W);
      }
      const bool S_factored = ldlt_in_place_of_a_block(S_factor, hS.transpositions, S_is_positive);
      if (!S_factored || !S_is_positive || !(S_factor.diagonal().array() > 0).all()) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_elements_of(s_m, S, s, n);
                  for (long e = s; e < s + n; e++) hS.factor[e] = s_m.value(e);
            }
            auto ldlt_S = stan::math::make_ldlt_factor(S_factor);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_S);
      }
      double lp = 0.0;
      double d_nu = 0.0;
      {
            ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
            std::conditional_t<nu_has_vars, stan::math::var, double> nu_v = nu_val;
            stan::math::var lp_once = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_v = 0.0;
                  if constexpr (include_summand<propto, T_dof>::value) {
                        lp_v -= nu_v * k * stan::math::HALF_LOG_TWO;
                  }
                  if constexpr (include_summand<propto, T_dof>::value) {
                        lp_v -= stan::math::lmgamma(static_cast<int>(k), 0.5 * nu_v);
                  }
                  if constexpr (include_summand<propto, T_dof, T_scale>::value) {
                        lp_v -= 0.5 * nu_v
                                * log_determinant_ldlt_of_the_held_factor(hS, S_adjoints, work_of_the_routes,
                                                                          columns_of_a_chunk);
                  }
                  if (include_summand<propto, T_y, T_dof>::value && nu_val != (k + 1)) {
                        lp_v += 0.5 * (nu_v - k - 1.0)
                                * log_determinant_ldlt_of_the_held_factor(hW, W_adjoints, work_of_the_routes,
                                                                          columns_of_a_chunk);
                  }
                  return lp_v;
            });
            lp += lp_once.val();
            lp_once.grad();
            if constexpr (nu_has_vars) d_nu += nu_v.adj();
      }
      if constexpr (include_summand<propto, T_scale, T_y>::value) {
            double* const values_of_the_block = ac::numbers_of_the_evaluation(k * columns_of_a_chunk);
            double* const adjoints_of_the_block = ac::numbers_of_the_evaluation(k * columns_of_a_chunk);
            stan::math::var* const res_room = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(k * columns_of_a_chunk));
            for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                  const long m = std::min(k - c0, columns_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
                  for (long j = 0; j < m; j++) {
                        for (long i = 0; i < k; i++) {
                              values_of_the_block[j * k + i] = w_m.value((c0 + j) * k + i);
                        }
                  }
                  stan::math::var lp_block = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        const stan::math::var* const res
                            = mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor(hS,
                                                                                         S_adjoints,
                                                                                         values_of_the_block,
                                                                                         W_has_vars ? adjoints_of_the_block : nullptr,
                                                                                         m,
                                                                                         work_of_the_routes,
                                                                                         res_room);
                        stan::math::var trace_of_the_block = 0.0;
                        for (long j = 0; j < m; j++) trace_of_the_block += res[j * k + c0 + j];
                        return -0.5 * trace_of_the_block;
                  });
                  lp += lp_block.val();
                  lp_block.grad();
                  if constexpr (W_has_vars) {
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) W_adjoints[(c0 + j) * k + i] += adjoints_of_the_block[j * k + i];
                        }
                  }
            }
      }
      if constexpr (!W_has_vars && !nu_has_vars && !S_has_vars) {
            return lp;
      } else {
            stan::math::vari* nu_node = nullptr;
            if constexpr (nu_has_vars) nu_node = nu.vi_;
            return stan::math::var(new node_of_wishart_lpdf_run_by_chunks<W_has_vars, nu_has_vars, S_has_vars>(lp,
                                                                                                               w_m,
                                                                                                               s_m,
                                                                                                               W_adjoints,
                                                                                                               S_adjoints,
                                                                                                               nu_node,
                                                                                                               d_nu,
                                                                                                               R,
                                                                                                               rows_of_a_chunk));
      }

}

/* (the version of 21:5x, the chain rule written by hand; kept as a comment, agent 097, 22:0x)
template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> wishart_lpdf_by_chunks_with_its_derived_partials(const T_y& W,
                                                                const T_dof& nu,
                                                                const T_scale& S) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::include_summand;
      using T_return = stan::return_type_t<T_y, T_dof, T_scale>;
      using block_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      static constexpr const char* function = "wishart_lpdf";
      //// (Stan's own checks of the sizes and of nu, in Stan's order: nothing of k x k is read for them)
      const long k = static_cast<long>(W.rows());
      stan::math::check_size_match(function, "Rows of random variable", W.rows(), "columns of scale parameter",
                                   S.rows());
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      stan::math::check_square(function, "random variable", W);
      stan::math::check_square(function, "scale parameter", S);
      const double nu_val = number_of(nu);
      constexpr bool W_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool S_has_vars = !stan::is_constant_all<T_scale>::value;
      const long R = k * k;
      //// (the chunks cut the k columns; a column is k elements of W and of S)
      const long bytes_of_a_row = k * (bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      const long columns_of_a_chunk = rows_of_a_chunk_by_the_calculator(k, bytes_of_a_row);
      //// (operand 0: W's k x k elements, operand 1: S's, column-major)
      operand_run_by_chunks o[2] = {operand_of(W, R), operand_of(S, R)};
      operand_run_by_chunks& W_o = o[0];
      operand_run_by_chunks& S_o = o[1];
      //// (the two factors, held once; the three working blocks, k x columns_of_a_chunk each)
      block_t W_factor(ac::numbers_of_the_evaluation(R), k, k);
      block_t S_factor(ac::numbers_of_the_evaluation(R), k, k);
      double* const first_numbers = ac::numbers_of_the_evaluation(k * columns_of_a_chunk);
      double* const second_numbers = ac::numbers_of_the_evaluation(k * columns_of_a_chunk);
      double* const third_numbers = ac::numbers_of_the_evaluation(k * columns_of_a_chunk);
      //// (set up, chunk by chunk of columns: the nodes of the vars, their partials zeroed, W's and S's values into
      ////  their factors' blocks)
      for (long s = 0; s < k; s += columns_of_a_chunk) {
            const long m = std::min(k - s, columns_of_a_chunk);
            fill_the_rows_of(W_o, W, s * k, m * k);
            fill_the_rows_of(S_o, S, s * k, m * k);
            for (long jj = 0; jj < m; jj++) {
                  for (long i = 0; i < k; i++) {
                        W_factor(i, s + jj) = stan::math::value_of(W.coeff(i, s + jj));
                        S_factor(i, s + jj) = stan::math::value_of(S.coeff(i, s + jj));
                  }
            }
            if constexpr (W_has_vars) partials_of_a_chunk(W_o.partials + s * k, m * k).setZero();
            if constexpr (S_has_vars) partials_of_a_chunk(S_o.partials + s * k, m * k).setZero();
      }
      //// (Stan's check_symmetric of W, then of S (prim/err/check_symmetric.hpp: |y(m, n) - y(n, m)| <=
      ////  CONSTRAINT_TOLERANCE for n > m), on the blocks; stock's own checks on the whole operands only when one failed)
      const auto symmetric_in_the_block = [&](const block_t& y) {
            bool symmetric = true;
            for (long m = 0; m < k; ++m) {
                  for (long n = m + 1; n < k; ++n) {
                        symmetric = symmetric && (std::fabs(y(m, n) - y(n, m)) <= stan::math::CONSTRAINT_TOLERANCE);
                  }
            }
            return symmetric;
      };
      if (!symmetric_in_the_block(W_factor) || !symmetric_in_the_block(S_factor)) {
            stan::math::check_symmetric(function, "random variable", W);
            stan::math::check_symmetric(function, "scale parameter", S);
      }
      //// (Stan's make_ldlt_factor and check_ldlt_factor (prim/err/check_ldlt_factor.hpp: info() == Success,
      ////  isPositive(), every element of vectorD() > 0): Eigen's own LDLT, in place on the block)
      int* W_transpositions = nullptr;
      int* S_transpositions = nullptr;
      bool W_is_positive = false;
      bool S_is_positive = false;
      const bool W_factored = ldlt_in_place_of_a_block(W_factor, W_transpositions, W_is_positive);
      if (!W_factored || !W_is_positive || !(W_factor.diagonal().array() > 0).all()) {
            auto ldlt_W = stan::math::make_ldlt_factor(W);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of random variable", ldlt_W);
      }
      const bool S_factored = ldlt_in_place_of_a_block(S_factor, S_transpositions, S_is_positive);
      if (!S_factored || !S_is_positive || !(S_factor.diagonal().array() > 0).all()) {
            auto ldlt_S = stan::math::make_ldlt_factor(S);
            stan::math::check_ldlt_factor(function, "LDLT_Factor of scale parameter", ldlt_S);
      }
      //// (Stan's log_determinant_ldlt: the sum of the logs of vectorD, prim/fun/log_determinant_ldlt.hpp)
      const double log_det_W = W_factor.diagonal().array().log().sum();
      const double log_det_S = S_factor.diagonal().array().log().sum();
      //// (the chunk's columns of the identity, of W, into a working block)
      const auto columns_of_the_identity = [&](block_t& b, const long s, const long m) {
            b.setZero();
            for (long jj = 0; jj < m; jj++) b(s + jj, jj) = 1.0;
      };
      const auto columns_of_W = [&](block_t& b, const long s, const long m) {
            for (long jj = 0; jj < m; jj++) {
                  for (long i = 0; i < k; i++) b(i, jj) = stan::math::value_of(W.coeff(i, s + jj));
            }
      };
      //// (Stan's lp, term for term in its order; nu's terms on nu itself, Stan's own autodiff of them)
      constexpr bool takes_the_trace = include_summand<propto, T_scale, T_y>::value;
      const bool takes_the_log_det_W = include_summand<propto, T_y, T_dof>::value && nu_val != (k + 1);
      T_return lp(0.0);
      if constexpr (include_summand<propto, T_dof>::value) {
            lp -= nu * k * stan::math::HALF_LOG_TWO;
      }
      if constexpr (include_summand<propto, T_dof>::value) {
            lp -= stan::math::lmgamma(static_cast<int>(k), 0.5 * nu);
      }
      if constexpr (include_summand<propto, T_dof, T_scale>::value) {
            lp -= 0.5 * nu * log_det_S;
      }
      //// (trace(mdivide_left_ldlt(ldlt_S, W)): res = S^-1 W chunk by chunk of columns, its diagonal summed)
      double trace_of_res = 0.0;
      if (takes_the_trace) {
            for (long s = 0; s < k; s += columns_of_a_chunk) {
                  const long m = std::min(k - s, columns_of_a_chunk);
                  block_t res_c(first_numbers, k, m);
                  columns_of_W(res_c, s, m);
                  solve_in_place_by_the_ldlt_of_a_block(S_factor, S_transpositions, res_c);
                  for (long jj = 0; jj < m; jj++) trace_of_res += res_c(s + jj, jj);
            }
      }
      const double value = takes_the_trace ? -0.5 * trace_of_res : 0.0;
      if (takes_the_log_det_W) {
            lp += 0.5 * (nu - k - 1.0) * log_det_W;
      }
      if constexpr (!W_has_vars && !S_has_vars) {
            return lp + value;
      } else {
            //// (the reverse, Stan's order. Pass 1, chunk by chunk of columns: log_determinant_ldlt(ldlt_W)'s
            ////  W.adj += 0.5 (nu - k - 1) W^-1 (log_determinant_ldlt.hpp:33-36, W^-1 = W.ldlt().solve(I) on the chunk);
            ////  trace's res.adj = -0.5 I (trace.hpp:29); mdivide_left_ldlt's adjB = S.solve(res.adj), S.adj -= adjB res^T,
            ////  W.adj += adjB (mdivide_left_ldlt.hpp:46-49))
            for (long s = 0; s < k; s += columns_of_a_chunk) {
                  const long m = std::min(k - s, columns_of_a_chunk);
                  if constexpr (W_has_vars) {
                        if (takes_the_log_det_W) {
                              block_t W_inverse_c(first_numbers, k, m);
                              columns_of_the_identity(W_inverse_c, s, m);
                              solve_in_place_by_the_ldlt_of_a_block(W_factor, W_transpositions, W_inverse_c);
                              block_t(W_o.partials + s * k, k, m) += (0.5 * (nu_val - k - 1.0)) * W_inverse_c;
                        }
                  }
                  if (takes_the_trace) {
                        block_t adjB_c(second_numbers, k, m);
                        columns_of_the_identity(adjB_c, s, m);
                        adjB_c *= -0.5;
                        solve_in_place_by_the_ldlt_of_a_block(S_factor, S_transpositions, adjB_c);
                        if constexpr (S_has_vars) {
                              block_t res_c(third_numbers, k, m);
                              columns_of_W(res_c, s, m);
                              solve_in_place_by_the_ldlt_of_a_block(S_factor, S_transpositions, res_c);
                              block_t(S_o.partials, k, k).noalias() -= adjB_c * res_c.transpose();
                        }
                        if constexpr (W_has_vars) {
                              block_t(W_o.partials + s * k, k, m) += adjB_c;
                        }
                  }
            }
            //// (pass 2, chunk by chunk of columns: log_determinant_ldlt(ldlt_S)'s S.adj += -0.5 nu S^-1)
            if constexpr (S_has_vars && include_summand<propto, T_dof, T_scale>::value) {
                  for (long s = 0; s < k; s += columns_of_a_chunk) {
                        const long m = std::min(k - s, columns_of_a_chunk);
                        block_t S_inverse_c(first_numbers, k, m);
                        columns_of_the_identity(S_inverse_c, s, m);
                        solve_in_place_by_the_ldlt_of_a_block(S_factor, S_transpositions, S_inverse_c);
                        block_t(S_o.partials + s * k, k, m) += (-0.5 * nu_val) * S_inverse_c;
                  }
            }
            return lp + stan::math::var(new node_of_a_function_run_by_chunks<2>(value, o, R, columns_of_a_chunk * k));
      }

}
*/

}  // namespace chunked_functions
}  // namespace nico
