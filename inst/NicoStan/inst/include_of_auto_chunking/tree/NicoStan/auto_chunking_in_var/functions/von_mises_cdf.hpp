#pragma once
//// von_mises_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_cdf.hpp, row by row and in its order (x == -pi gives 0, x == pi
//// gives 1; else x2 = x - mu moved to (-pi, pi), mu2 = mu moved to (-pi, pi), the cut and the bound from mu2,
//// cdf_n = F(x2, k) - F(bound, k), plus 1 above the cut, made 0 when below 0; the result the product of the rows),
//// with F and its two derivatives from Stan's own internal::von_mises_cdf_centered_deriv (the same file, its series
//// below k = 49, its blend from 49 to 50, its normal approximation above). A cdf is a product, so each row's partial
//// needs the product of the other rows: the first pass, chunk by chunk, fills the rows, makes Stan's checks and forms
//// the product (and the product of the rows that are not 0, with their count); the second pass, chunk by chunk, takes
//// each row's partial times the product of the other rows (the reverse of Stan's res *= cdf_n: a row Stan made a
//// constant, x == -pi, x == pi or cdf_n below 0, has no partial). Written into the store of the evaluation made once;
//// the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made. Copied from functions/bernoulli_cdf.hpp (the product of a cdf over the rows, two passes).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_cdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <algorithm>
#include <cmath>
#include <new>
//// A1 (#2's ruling 21:44, #3's scan 21:4x; the text above is of before it, kept below never compiled). Stock's
//// von_mises_cdf has no partials of its own: its value is res = 1, then res *= cdf_n row by row, and its gradient is
//// Stan's own autodiff through that product, von_mises_cdf_centered, floor and the shifts. Here, with the one
//// checkpoint per chunk of #2's 21:5x design (the same as poisson_binomial_log_probs):
//// - forward, chunk by chunk: stock's own von_mises_cdf on each row's numbers (Stan's own body on doubles; on one row
////   it is 1.0 * cdf_n, exactly cdf_n), and stock's res *= cdf_n in stock's order; only res at the start of each chunk
////   is kept, one number a chunk, in the store of the evaluation made once;
//// - reverse, chunk by chunk from the last: under one nested_rev_autodiff, res at the start of the chunk as a var of
////   its kept number, each row's own vars, stock's own von_mises_cdf on them and Stan's own res = res * cdf_n
////   (operator*(var, var)), as stock runs it; the chunk's last res seeded with the adjoint from the chunk after it (the
////   node's adjoint for the last chunk), Stan's grad on the nested tape, each row var's adjoint added into its operand,
////   and the adjoint of the chunk's first res passed to the chunk before it. Stan's own tape makes every derivative.
//// The chunk's vars sit in the store of the evaluation (one chunk of each operand, taken once in the forward); the
//// varis of a chunk live on the nested tape and are given back at the end of each chunk. Nothing bigger than
//// min(50, chunk_size) is made outside the store.

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_mu, typename T_k>
class node_of_von_mises_cdf_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks* o_[3];
      const double* res_at_the_start_of_each_chunk_;
      stan::math::var* vars_of_a_chunk_[3];
      const long R_;
      const long rows_of_a_chunk_;
      //// (cut NT4: the forward calculator call's site, reopened in chain() so the reverse nested scopes charge it)
      const std::uintptr_t forward_nt1_site_;

      node_of_von_mises_cdf_run_by_chunks(const double value,
                                          const operand_run_by_chunks (&o)[3],
                                          const double* res_at_the_start_of_each_chunk,
                                          stan::math::var* const (&vars_of_a_chunk)[3],
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const std::uintptr_t forward_nt1_site)
          : stan::math::vari(value),
            res_at_the_start_of_each_chunk_(res_at_the_start_of_each_chunk),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            forward_nt1_site_(forward_nt1_site) {

            for (int k = 0; k < 3; k++) {
                  o_[k] = &a_record_in_the_store_of_the_evaluation(o[k]);
                  vars_of_a_chunk_[k] = vars_of_a_chunk[k];
            }

      }

      void chain() final {

            constexpr bool x_has_vars = !stan::is_constant_all<T_x>::value;
            constexpr bool mu_has_vars = !stan::is_constant_all<T_mu>::value;
            constexpr bool k_has_vars = !stan::is_constant_all<T_k>::value;
            double adjoint_of_the_chunks_last_res = adj_;
            const long chunks = (R_ + rows_of_a_chunk_ - 1) / rows_of_a_chunk_;
            //// (cut NT4: reopen the forward calculator slot for the reverse nested chunks, putting the caller's back on exit)
            const the_callers_open_calculator_slot_kept nt4_slot(forward_nt1_site_, rows_of_a_chunk_);
            for (long c = chunks - 1; c >= 0; c--) {
                  const long s = c * rows_of_a_chunk_;
                  const long m = std::min(R_ - s, rows_of_a_chunk_);
                  //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  stan::math::var res_at_the_start = res_at_the_start_of_each_chunk_[c];
                  stan::math::var res = res_at_the_start;
                  for (long r = 0; r < m; r++) {
                        const long i = s + r;
                        std::conditional_t<x_has_vars, stan::math::var, double> x_v = o_[0]->value(i);
                        std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = o_[1]->value(i);
                        std::conditional_t<k_has_vars, stan::math::var, double> k_v = o_[2]->value(i);
                        if constexpr (x_has_vars) new (&vars_of_a_chunk_[0][r]) stan::math::var(x_v);
                        if constexpr (mu_has_vars) new (&vars_of_a_chunk_[1][r]) stan::math::var(mu_v);
                        if constexpr (k_has_vars) new (&vars_of_a_chunk_[2][r]) stan::math::var(k_v);
                        const stan::math::var cdf_n = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              return stan::math::von_mises_cdf(x_v, mu_v, k_v);
                        });
                        res = res * cdf_n;
                  }
                  res.vi_->adj_ = adjoint_of_the_chunks_last_res;
                  stan::math::grad();
                  for (long r = 0; r < m; r++) {
                        const long i = s + r;
                        if constexpr (x_has_vars) {
                              if (o_[0]->is_a_column) {
                                    o_[0]->add_to_the_adjoint(i, vars_of_a_chunk_[0][r].adj());
                              } else {
                                    o_[0]->node->adj_ += vars_of_a_chunk_[0][r].adj();
                              }
                        }
                        if constexpr (mu_has_vars) {
                              if (o_[1]->is_a_column) {
                                    o_[1]->add_to_the_adjoint(i, vars_of_a_chunk_[1][r].adj());
                              } else {
                                    o_[1]->node->adj_ += vars_of_a_chunk_[1][r].adj();
                              }
                        }
                        if constexpr (k_has_vars) {
                              if (o_[2]->is_a_column) {
                                    o_[2]->add_to_the_adjoint(i, vars_of_a_chunk_[2][r].adj());
                              } else {
                                    o_[2]->node->adj_ += vars_of_a_chunk_[2][r].adj();
                              }
                        }
                  }
                  adjoint_of_the_chunks_last_res = res_at_the_start.adj();
            }

      }

};

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_cdf_by_chunks(const T_x& x,
                                                           const T_mu& mu,
                                                           const T_k& k) {

      static constexpr const char* function = "von_mises_cdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter",
                                         k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut NT4: keep this forward calculator site so chain()'s nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      //// (operands 0, 1, 2: x, mu, k)
      operand_run_by_chunks o[3] = {operand_of(x, R), operand_of(mu, R), operand_of(k, R)};
      //// (pass 1, chunk by chunk: the rows filled and Stan's checks (x in [-pi, pi], mu finite, k positive) over every
      ////  row first, as stock checks the whole operands first; a row out of its domain: Stan's own checks throw)
      bool all_rows_check = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(o[0], x, s, c);
            fill_the_rows_of(o[1], mu, s, c);
            fill_the_rows_of(o[2], k, s, c);
            for (long i = s; i < s + c; i++) {
                  const double x_n = o[0].value(i);
                  all_rows_check = all_rows_check && x_n >= -pi && x_n <= pi && std::isfinite(o[1].value(i))
                                   && o[2].value(i) > 0;
            }
      }
      if (!all_rows_check) {
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", o[1], R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", o[2], R, stans_check_of_a_row::positive);
      }
      //// (pass 2, chunk by chunk: stock's own von_mises_cdf on each row's numbers and stock's res *= cdf_n, res at the
      ////  start of each chunk kept, one number a chunk)
      const long chunks = (R + rows_of_a_chunk - 1) / rows_of_a_chunk;
      double* const res_at_the_start_of_each_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(chunks);
      double res = 1.0;
      for (long c = 0; c < chunks; c++) {
            res_at_the_start_of_each_chunk[c] = res;
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const long s = c * rows_of_a_chunk;
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  res *= stan::math::von_mises_cdf(o[0].value(i), o[1].value(i), o[2].value(i));
            }
      }
      //// (one chunk of vars of each operand with vars, in the store of the evaluation, for the reverse)
      stan::math::var* vars_of_a_chunk[3] = {nullptr, nullptr, nullptr};
      for (int k_o = 0; k_o < 3; k_o++) {
            if (o[k_o].has_vars) {
                  vars_of_a_chunk[k_o]
                      = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            }
      }
      // return stan::math::var(new node_of_von_mises_cdf_run_by_chunks<T_x, T_mu, T_k>(
      //     res, o, res_at_the_start_of_each_chunk, vars_of_a_chunk, R, rows_of_a_chunk));
      return stan::math::var(new node_of_von_mises_cdf_run_by_chunks<T_x, T_mu, T_k>(res, o, res_at_the_start_of_each_chunk,
                                                                                     vars_of_a_chunk, R, rows_of_a_chunk,
                                                                                     forward_nt1_site));

}

#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)

//// (one row of Stan's von_mises_cdf on numbers: cdf_n and its three partials, d/dx, d/dmu, d/dk; is_a_constant is true
////  when Stan's row is a constant (x == -pi, x == pi, or cdf_n below 0 made 0), whose partials are 0)
inline void one_row_of_von_mises_cdf(const double x_n,
                                     const double mu_n,
                                     const double k_n,
                                     double& cdf_n,
                                     double& d_x,
                                     double& d_mu,
                                     double& d_k,
                                     bool& is_a_constant) {

      const double pi = stan::math::pi();
      const double TWO_PI = stan::math::TWO_PI;
      d_x = 0.0;
      d_mu = 0.0;
      d_k = 0.0;
      is_a_constant = true;
      if (x_n == -pi) {
            cdf_n = 0.0;
            return;
      }
      if (x_n == pi) {
            cdf_n = 1.0;
            return;
      }
      //// (Stan: x2 = x_n - mu_n; x2 += pi; x2 = x2 - floor(x2 / TWO_PI) * TWO_PI - pi)
      double x2 = x_n - mu_n;
      x2 += pi;
      const double x_floor = std::floor(x2 / TWO_PI);
      x2 = x2 - x_floor * TWO_PI - pi;
      //// (Stan: mu2 = mu_n + pi; mu2 = mu2 - floor(mu2 / TWO_PI) * TWO_PI - pi)
      double mu2 = mu_n + pi;
      const double mu_floor = std::floor(mu2 / TWO_PI);
      mu2 = mu2 - mu_floor * TWO_PI - pi;
      //// (Stan's cut and bound)
      double cut = 0.0;
      double bound_val = 0.0;
      if (mu2 < 0) {
            cut = mu2 + pi;
            bound_val = -pi - mu2;
      }
      if (mu2 >= 0) {
            cut = mu2 - pi;
            bound_val = pi - mu2;
      }
      double f_bound_val = 0.0;
      double dfb_dx = 0.0;
      double dfb_dk = 0.0;
      stan::math::internal::von_mises_cdf_centered_deriv(bound_val, k_n, f_bound_val, dfb_dx, dfb_dk);
      double f_x2 = 0.0;
      double dfx_dx = 0.0;
      double dfx_dk = 0.0;
      stan::math::internal::von_mises_cdf_centered_deriv(x2, k_n, f_x2, dfx_dx, dfx_dk);
      if (x_n <= cut) {
            cdf_n = f_x2 - f_bound_val;
      } else {
            cdf_n = f_x2 + 1 - f_bound_val;
      }
      if (cdf_n < 0.0) {
            cdf_n = 0.0;
            return;
      }
      is_a_constant = false;
      //// (the reverse of Stan's row: x2 = x - mu + ..., bound_val = +-pi - mu2, the floors constant)
      d_x = dfx_dx;
      d_mu = -dfx_dx + dfb_dx;
      d_k = dfx_dk - dfb_dk;

}

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_cdf_by_chunks(const T_x& x,
                                                           const T_mu& mu,
                                                           const T_k& k) {

      static constexpr const char* function = "von_mises_cdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter",
                                         k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut NT4: keep this forward calculator site so chain()'s nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      //// (operands 0, 1, 2: x, mu, k)
      operand_run_by_chunks o[3] = {operand_of(x, R), operand_of(mu, R), operand_of(k, R)};
      operand_run_by_chunks& x_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& k_o = o[2];
      constexpr bool x_has_vars = !stan::is_constant_all<T_x>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_mu>::value;
      constexpr bool k_has_vars = !stan::is_constant_all<T_k>::value;
      //// (pass 1, chunk by chunk: the rows filled; Stan's checks (x in [-pi, pi], mu finite, k positive); the product
      ////  of the rows, and the product and count of the rows that are 0)
      bool every_row_checks = true;
      double product_of_every_row = 1.0;
      double product_of_the_rows_not_0 = 1.0;
      long rows_that_are_0 = 0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, c);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(k_o, k, s, c);
            for (long i = s; i < s + c; i++) {
                  const double x_n = x_o.value(i);
                  const double mu_n = mu_o.value(i);
                  const double k_n = k_o.value(i);
                  const bool row_checks = x_n >= -pi && x_n <= pi && std::isfinite(mu_n) && k_n > 0;
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  double cdf_n = 0.0;
                  double d_x = 0.0;
                  double d_mu = 0.0;
                  double d_k = 0.0;
                  bool is_a_constant = true;
                  one_row_of_von_mises_cdf(x_n, mu_n, k_n, cdf_n, d_x, d_mu, d_k, is_a_constant);
                  product_of_every_row *= cdf_n;
                  if (cdf_n == 0.0) {
                        rows_that_are_0++;
                  } else {
                        product_of_the_rows_not_0 *= cdf_n;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", k_o, R, stans_check_of_a_row::positive);
      }
      //// (pass 2, chunk by chunk: each row's partial times the product of the other rows; with two rows or more at 0
      ////  every partial is 0; with one, only that row's partial, times the product of the rest)
      if constexpr (x_has_vars || mu_has_vars || k_has_vars) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) {
                        double cdf_n = 0.0;
                        double d_x = 0.0;
                        double d_mu = 0.0;
                        double d_k = 0.0;
                        bool is_a_constant = true;
                        double product_of_the_other_rows = 0.0;
                        if (rows_that_are_0 <= 1) {
                              one_row_of_von_mises_cdf(x_o.value(i), mu_o.value(i), k_o.value(i), cdf_n, d_x, d_mu,
                                                       d_k, is_a_constant);
                              if (!is_a_constant) {
                                    if (rows_that_are_0 == 0) {
                                          product_of_the_other_rows = product_of_every_row / cdf_n;
                                    } else if (cdf_n == 0.0) {
                                          product_of_the_other_rows = product_of_the_rows_not_0;
                                    }
                              }
                        }
                        if constexpr (x_has_vars) x_o.take_the_partial(i, d_x * product_of_the_other_rows);
                        if constexpr (mu_has_vars) mu_o.take_the_partial(i, d_mu * product_of_the_other_rows);
                        if constexpr (k_has_vars) k_o.take_the_partial(i, d_k * product_of_the_other_rows);
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(product_of_every_row, o, R, rows_of_a_chunk));

}
#endif

}  // namespace chunked_functions
}  // namespace nico
