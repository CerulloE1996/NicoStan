#pragma once
//// lkj_corr_cholesky_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562). Stock (stan/math/prim/prob/lkj_corr_cholesky_lpdf.hpp) has no partials of its own: its gradient is Stan's
//// autodiff through the calls of its body. So each chunk of the K - 1 diagonal rows L(k + 1, k + 1) runs those calls in
//// stock's order, and its partials are only the partials of each call, from that call's own stock rev file, chained in
//// the order Stan's reverse runs them (agent 097, 25 Nov, A1 ruling of #2 21:44):
////   forward, stock's order:  log_diagonals = log(L.diagonal().tail(K - 1))                       (rev/fun/log.hpp)
////                            values(k) = (K - 1 - k - 1) * log_diagonals(k)          (int times a var, operator*)
////                            [eta not the constant 1] c = 2 eta - 2; values += multiply(c, log_diagonals)
////                                                                       (rev/fun/multiply.hpp:150-172, add)
////                            lp += sum(values)                                                (rev/fun/sum.hpp)
////   reverse, Stan's order:   sum's partial: values.adj += 1 (rev/fun/sum.hpp:33)
////                            the add's partial: multiply's result.adj += values.adj
////                            multiply's partials: log_diagonals.adj += res.adj * c; c.adj += sum(res.adj * log_diagonals)
////                                                 (rev/fun/multiply.hpp:151-152, 172); eta.adj += 2 c.adj (2.0 * eta)
////                            operator*'s partial: log_diagonals.adj += values.adj * (K - 1 - k - 1)
////                            log's partial: L(k + 1, k + 1).adj += log_diagonals.adj / L(k + 1, k + 1) (rev/fun/log.hpp:53-54)
//// Stan's constant do_lkj_constant(eta, K) is Stan's own scalar function, run on eta as stock runs it. Each chunk's
//// diagonal is a view of L; log_diagonals and each call's adjoints are held in the one workspace of the chunks
//// (workspace_of_a_chunk, taken once, reused for every chunk). Stan's check_cholesky_factor runs on the values in place;
//// only when one fails does Stan's own check run on the whole operand, to throw Stan's message. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_cholesky_lpdf_declared.hpp>
#include <stan/math/prim/prob/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// REDONE 22:0x (agent 097; #2's and #3's QC of 21:5x): no partial is written by hand. Each chunk of the K - 1 diagonal
//// rows makes its own vars in a nested_rev_autodiff, as the engine runs Stan's own body (operations_piece_09.hpp
//// 2040-2052): the chunk's L(k + 1, k + 1) and eta are new vars of the chunk's tape (the engine's new_vars_of_a_chunk);
//// stock's own calls run on them through ::nico::chunked_var::stans_own_body, in stock's order (log of each diagonal,
//// (Km1 - k - 1) times it, plus (2 eta - 2) times it unless eta is the constant 1, summed; do_lkj_constant(eta, K) in
//// the first chunk); grad() gives Stan's own adjoints, copied into the operand store. The version of 21:5x, which wrote
//// the chain rule by hand, is kept below as a comment.
struct node_of_lkj_corr_cholesky_held_diagonal final : public stan::math::vari {
      double* const L_adjoints_;
      const double* const diag_partials_;
      const long K_;
      const long Km1_;
      stan::math::vari* const eta_node_;
      const double d_eta_;
      inline node_of_lkj_corr_cholesky_held_diagonal(const double lp,
                                                     double* const L_adjoints,
                                                     const double* const diag_partials,
                                                     const long K,
                                                     const long Km1,
                                                     stan::math::vari* const eta_node,
                                                     const double d_eta)
          : stan::math::vari(lp),
            L_adjoints_(L_adjoints),
            diag_partials_(diag_partials),
            K_(K),
            Km1_(Km1),
            eta_node_(eta_node),
            d_eta_(d_eta) {}
      void chain() final {
            const double a = adj_;
            if (L_adjoints_ != nullptr) {
                  for (long k = 0; k < Km1_; k++) {
                        L_adjoints_[(k + 1) * (K_ + 1)] += a * diag_partials_[k];
                  }
            }
            if (eta_node_ != nullptr) {
                  eta_node_->adj_ += a * d_eta_;
            }
      }
};

template <bool propto, typename T_covar, typename T_shape>
stan::return_type_t<T_covar, T_shape> lkj_corr_cholesky_lpdf_by_chunks(const T_covar& L,
                                                                       const T_shape& eta) {

      using stan::math::include_summand;
      //// using new_vars = ::nico::auto_chunking::new_vars_of_a_chunk;
      static constexpr const char* function = "lkj_corr_cholesky_lpdf";
      stan::math::check_positive(function, "Shape parameter", eta);
      //// (Stan's check_cholesky_factor on the values in place: columns <= rows, columns > 0, zero above the diagonal,
      ////  a positive diagonal; Stan's own check on the whole operand only when one fails, to throw Stan's message)
      const long K = static_cast<long>(L.rows());
      matrix_operand_run_by_chunks L_held;
      bool L_is_held = false;
      if constexpr (std::is_same<std::decay_t<T_covar>, ::nico::auto_chunking::var_matrix>::value) {
            if (::nico::chunked_var::aov_is_held_var_eigen(L)) {
                  L_held = matrix_operand_of(L);
                  L_is_held = L_held.held_in_columns_or_rows;
            }
      }
      auto L_val_at = [&](const long r, const long c) -> double {
            if (L_is_held) return L_held.values[r + c * K];
            return stan::math::value_of(L.coeff(r, c));
      };
      bool every_row_checks = L.cols() <= L.rows() && L.cols() > 0;
      for (long j = 1; every_row_checks && j < static_cast<long>(L.cols()); j++) {
            for (long i = 0; i < j && i < K; i++) {
                  if (L_val_at(i, j) != 0.0) {
                        every_row_checks = false;
                        break;
                  }
            }
      }
      for (long k = 0; every_row_checks && k < K; k++) {
            if (!(L_val_at(k, k) > 0.0)) every_row_checks = false;
      }
      if (!every_row_checks) {
            if (L_is_held) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_view(L_held.values, K,
                                                                               static_cast<long>(L.cols()));
                  stan::math::check_cholesky_factor(function, "Random variable", L_view);
            } else {
                  stan::math::check_cholesky_factor(function, "Random variable", L);
            }
      }
      if (K == 0) {
            return 0.0;
      }
      if constexpr (!include_summand<propto, T_covar, T_shape>::value) {
            //// (only Stan's scalar constant, run on eta as stock runs it)
            stan::return_type_t<T_covar, T_shape> lp(0.0);
            if constexpr (include_summand<propto, T_shape>::value) {
                  lp += stan::math::do_lkj_constant(eta, static_cast<unsigned int>(K));
            }
            return lp;
      } else {
            const long Km1 = K - 1;
            const long R = Km1 > 0 ? Km1 : 1;
            constexpr bool L_has_vars = !stan::is_constant_all<T_covar>::value;
            constexpr bool eta_has_vars = !stan::is_constant_all<T_shape>::value;
            constexpr long bytes_of_a_row = bytes_of_a_row_of<T_covar>() + bytes_of_a_row_of<T_shape>();
            const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
            //// (operand 0: the K - 1 diagonal vars of L, their nodes and partials in the store of the evaluation (the one
            ////  operand of a multivariate density, multi_normal_cholesky_lpdf.hpp); operand 1: eta)
            operand_run_by_chunks o[2] = {L_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                          operand_of(eta, R)};
            operand_run_by_chunks& L_o = o[0];
            operand_run_by_chunks& eta_o = o[1];
            const double eta_val = stan::math::value_of(eta);
            double lp = 0.0;
            double d_eta = 0.0;
            //// (cut LCC1: evaluate scalar do_lkj_constant(eta, K) once, then replace the per-chunk nested tape & d room
            ////  over the K - 1 diagonals with exact Stock rev/fun/log.hpp + multiply callbacks on doubles; old loop under #if 0)
            if constexpr (include_summand<propto, T_shape>::value) {
                  if constexpr (eta_has_vars) {
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        stan::math::var eta_v = eta_val;
                        stan::math::var c_val = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              return stan::math::do_lkj_constant(eta_v, static_cast<unsigned int>(K));
                        });
                        lp += c_val.val();
                        c_val.grad();
                        d_eta += eta_v.adj();
                  } else {
                        lp += stan::math::do_lkj_constant(eta_val, static_cast<unsigned int>(K));
                  }
            }
            const bool eta_const_one = (eta_val == 1.0) && stan::is_constant_all<stan::scalar_type_t<T_shape>>::value;
            const double two_eta_m_2 = eta_const_one ? 0.0 : (2.0 * eta_val - 2.0);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  const long rows_of_the_diagonal = (Km1 > 0) ? m : 0;
                  double chunk_lp = 0.0;
                  double chunk_d_eta = 0.0;
                  for (long i = 0; i < rows_of_the_diagonal; i++) {
                        const long k = s + i;
                        const double L_kk = L_val_at(k + 1, k + 1);
                        if constexpr (L_has_vars) {
                              if (!L_is_held) L_o.nodes[k] = L.coeff(k + 1, k + 1).vi_;
                        }
                        const double log_diag = std::log(L_kk);
                        const double w_base = static_cast<double>(Km1 - k - 1);
                        double row_lp = w_base * log_diag;
                        if (!eta_const_one) row_lp += two_eta_m_2 * log_diag;
                        chunk_lp += row_lp;
                        if constexpr (L_has_vars) {
                              L_o.partials[k] = (w_base + two_eta_m_2) / L_kk;
                        }
                        if constexpr (eta_has_vars) {
                              if (!eta_const_one) chunk_d_eta += 2.0 * log_diag;
                        }
                  }
                  if constexpr (L_has_vars) {
                        for (long i = rows_of_the_diagonal; i < m; i++) L_o.partials[s + i] = 0.0;
                  }
                  lp += chunk_lp;
                  if constexpr (eta_has_vars) d_eta += chunk_d_eta;
            }
#if 0
            //// (old per-chunk nested tape replaced by LCC1, kept under #if 0)
            stan::math::var* const d
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk > 0 ? rows_of_a_chunk : 1));
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  const bool first_chunk = (s == 0);
                  const long rows_of_the_diagonal = (Km1 > 0) ? m : 0;
                  ::nico::auto_chunking::inside_the_engine in_a_chunk; const stan::math::nested_rev_autodiff nested;
                  std::conditional_t<eta_has_vars, stan::math::var, double> eta_v = eta_val;
                  for (long i = 0; i < rows_of_the_diagonal; i++) {
                        new (d + i) stan::math::var(L_val_at(s + 1 + i, s + 1 + i));
                        if constexpr (L_has_vars) {
                              if (!L_is_held) L_o.nodes[s + i] = L.coeff(s + 1 + i, s + 1 + i).vi_;
                        }
                  }
                  stan::math::var lp_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        stan::math::var lp_v = 0.0;
                        if constexpr (include_summand<propto, T_shape>::value) {
                              if (first_chunk) lp_v += stan::math::do_lkj_constant(eta_v, static_cast<unsigned int>(K));
                        }
                        const bool eta_const_one = (eta_val == 1.0) && stan::is_constant_all<stan::scalar_type_t<T_shape>>::value;
                        const auto c = 2.0 * eta_v - 2.0;
                        for (long i = 0; i < rows_of_the_diagonal; i++) {
                              const long k = s + i;
                              const stan::math::var log_diagonal = stan::math::log(d[i]);
                              stan::math::var value = (Km1 - k - 1) * log_diagonal;
                              if (!eta_const_one) value += c * log_diagonal;
                              lp_v += value;
                        }
                        return lp_v;
                  });
                  lp += lp_chunk.val();
                  lp_chunk.grad();
                  if constexpr (eta_has_vars) d_eta += eta_v.adj();
                  if constexpr (L_has_vars) {
                        for (long i = 0; i < rows_of_the_diagonal; i++) L_o.partials[s + i] = d[i].adj();
                        for (long i = rows_of_the_diagonal; i < m; i++) L_o.partials[s + i] = 0.0;
                  }
            }
#endif
            if (L_is_held) {
                  stan::math::vari* eta_vi = nullptr;
                  if constexpr (eta_has_vars) eta_vi = eta.vi_;
                  return stan::math::var(new node_of_lkj_corr_cholesky_held_diagonal(lp, L_held.adjoints, L_o.partials, K,
                                                                                     Km1, eta_vi, d_eta));
            }
            if constexpr (L_has_vars) {
                  //// (K = 1: no diagonal row; the one place of the operand holds L(0, 0) with no adjoint)
                  if (Km1 == 0) L_o.nodes[0] = L.coeff(0, 0).vi_;
            }
            if constexpr (eta_has_vars) {
                  eta_o.take_the_partial(0, d_eta);
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(lp, o, R, rows_of_a_chunk));
      }

}

/* (the version of 21:5x, the chain rule written by hand; kept as a comment, agent 097, 22:0x)
template <bool propto, typename T_covar, typename T_shape>
stan::return_type_t<T_covar, T_shape> lkj_corr_cholesky_lpdf_by_chunks_with_its_derived_partials(const T_covar& L,
                                                                       const T_shape& eta) {

      using stan::math::include_summand;
      using T_return = stan::return_type_t<T_covar, T_shape>;
      static constexpr const char* function = "lkj_corr_cholesky_lpdf";
      stan::math::check_positive(function, "Shape parameter", eta);
      //// (Stan's check_cholesky_factor on the values in place: columns <= rows, columns > 0, zero above the diagonal,
      ////  a positive diagonal)
      const long K = static_cast<long>(L.rows());
      bool every_row_checks = L.cols() <= L.rows() && L.cols() > 0;
      for (long j = 1; every_row_checks && j < static_cast<long>(L.cols()); j++) {
            for (long i = 0; i < j && i < K; i++) {
                  if (stan::math::value_of(L.coeff(i, j)) != 0.0) {
                        every_row_checks = false;
                        break;
                  }
            }
      }
      if (every_row_checks) {
            for (long k = 0; k < K; k++) {
                  if (!(stan::math::value_of(L.coeff(k, k)) > 0.0)) {
                        every_row_checks = false;
                        break;
                  }
            }
      }
      if (!every_row_checks) {
            //// (Stan's own check on the whole operand throws Stan's message)
            stan::math::check_cholesky_factor(function, "Random variable", L);
      }
      if (K == 0) {
            return 0.0;
      }
      T_return lp(0.0);
      if constexpr (include_summand<propto, T_shape>::value) {
            lp += stan::math::do_lkj_constant(eta, static_cast<unsigned int>(K));
      }
      if constexpr (!include_summand<propto, T_covar, T_shape>::value) {
            return lp;
      }
      const long Km1 = K - 1;
      const long R = Km1;
      if (R == 0) {
            return lp;
      }
      constexpr bool L_has_vars = !stan::is_constant_all<T_covar>::value;
      constexpr bool eta_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_covar>() + bytes_of_a_row_of<T_shape>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operand 0: the K - 1 diagonal vars of L, their nodes and partials in the store of the evaluation (the one
      ////  operand of a multivariate density, multi_normal_cholesky_lpdf.hpp); operand 1: eta)
      operand_run_by_chunks o[2] = {L_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    operand_of(eta, R)};
      operand_run_by_chunks& L_o = o[0];
      operand_run_by_chunks& eta_o = o[1];
      const double eta_val = stan::math::value_of(eta);
      //// (Stan: if (eta == 1.0 && is_constant_all<scalar_type<T_shape>>) lp += sum(values) and return, no multiply)
      const bool eta_const_one = (eta_val == 1.0) && stan::is_constant_all<stan::scalar_type_t<T_shape>>::value;
      //// (Stan's c = 2.0 * eta - 2.0, the scalar of its multiply)
      const double c = 2.0 * eta_val - 2.0;
      //// (the chunk's diagonal values L(k + 1, k + 1), a view of L, no copy)
      const auto diagonal_of_the_chunk = [&](const long s, const long m) {
            if constexpr (L_has_vars) {
                  return L.diagonal().segment(s + 1, m).val().array();
            } else {
                  return L.diagonal().segment(s + 1, m).array();
            }
      };
      double sum_of_the_values = 0.0;
      double adjoint_of_c = 0.0;
      workspace_of_a_chunk w_log_diagonals, w_values, w_adjoint_of_the_log_diagonals;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(eta_o, eta, s, m);
            if constexpr (L_has_vars) {
                  for (long i = 0; i < m; i++) L_o.nodes[s + i] = L.coeff(s + 1 + i, s + 1 + i).vi_;
            }
            const auto diagonals = diagonal_of_the_chunk(s, m);
            //// (forward, stock's order: log_diagonals = log(...) (Stan's prim log of numbers, Eigen's own array log);
            ////  values(k) = (Km1 - k - 1) * log_diagonals(k), k = s + i)
            const auto log_diagonals = w_log_diagonals.hold(log_of(diagonals), m);
            w_values.hold(log_diagonals, m);
            for (long i = 0; i < m; i++) {
                  w_values.place[i] = static_cast<double>(Km1 - (s + i) - 1) * w_log_diagonals.place[i];
            }
            //// (values += multiply(c, log_diagonals), then sum(values))
            if (!eta_const_one) {
                  for (long i = 0; i < m; i++) w_values.place[i] += c * w_log_diagonals.place[i];
            }
            for (long i = 0; i < m; i++) sum_of_the_values += w_values.place[i];
            //// (reverse, Stan's order, each call's own stock partial; the node's adjoint is multiplied in by the node)
            ////  sum's partial (rev/fun/sum.hpp:33): values.adj = 1; the add's: multiply's res.adj = values.adj = 1
            const double adjoint_of_the_values = 1.0;
            const double adjoint_of_the_product = eta_const_one ? 0.0 : adjoint_of_the_values;
            w_adjoint_of_the_log_diagonals.hold(log_diagonals, m);
            for (long i = 0; i < m; i++) {
                  //// (multiply's partials (rev/fun/multiply.hpp:151-152): log_diagonals.adj += res.adj * c;
                  ////  c.adj += res.adj * log_diagonals)
                  w_adjoint_of_the_log_diagonals.place[i] = adjoint_of_the_product * c;
                  adjoint_of_c += adjoint_of_the_product * w_log_diagonals.place[i];
                  //// (operator*'s partial of values(k) = (Km1 - k - 1) * log_diagonals(k))
                  w_adjoint_of_the_log_diagonals.place[i]
                      += adjoint_of_the_values * static_cast<double>(Km1 - (s + i) - 1);
            }
            //// (log's partial (rev/fun/log.hpp:53-54): L(k + 1, k + 1).adj += log_diagonals.adj / L(k + 1, k + 1))
            if constexpr (L_has_vars) {
                  const array_of_a_chunk adjoint_of_the_log_diagonals(w_adjoint_of_the_log_diagonals.place, m);
                  take_the_partials_of_the_chunk(L_o, s, m, adjoint_of_the_log_diagonals / diagonals);
            }
      }
      //// (c = 2.0 * eta - 2.0: operator*'s partial, eta.adj += 2 c.adj; eta's operand is a scalar, one partial)
      if constexpr (eta_has_vars) {
            take_the_partials_of_the_chunk(eta_o, 0, 1, 2.0 * adjoint_of_c);
      }
      return lp + stan::math::var(new node_of_a_function_run_by_chunks<2>(sum_of_the_values, o, R, rows_of_a_chunk));

}
*/

}  // namespace chunked_functions
}  // namespace nico
