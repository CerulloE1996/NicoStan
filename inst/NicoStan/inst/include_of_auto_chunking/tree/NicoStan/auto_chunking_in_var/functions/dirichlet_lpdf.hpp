#pragma once
//// dirichlet_lpdf of one simplex theta of K rows with prior sizes alpha of K rows, chunk by chunk (the one density
//// design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/prob/dirichlet_lpdf.hpp (its stock body), in its order, written into the store of the evaluation made
//// once. The forward runs two passes of the chunks: sum(alpha) (Stan needs it before the alpha partials), then the
//// value and each row's partials; the one node's reverse adds the adjoint times the partials chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD23: streaming vari node for dirichlet_lpdf(theta_const, alpha_held) over a pure-numbers held alpha DAG,
////  Task 20b: 5 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_dirichlet_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const theta_ptr_;
      const double digamma_sum_alpha_;

      node_of_streamed_dirichlet_lpdf_alpha(const double value,
                                            const long alpha_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const theta_ptr,
                                            const double digamma_sum_alpha)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            theta_ptr_(theta_ptr),
            digamma_sum_alpha_(digamma_sum_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double dg_sum = digamma_sum_alpha_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * (dg_sum - stan::math::digamma(vals[k]) + std::log(theta_ptr_[b + k]));
                                                   }
                                             });

      }

};

//// (cut SD23: streaming vari node for dirichlet_lpdf(theta_held, alpha_const) over a pure-numbers held theta DAG,
////  Task 20b: 4 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_dirichlet_lpdf_theta final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const alpha_ptr_;

      node_of_streamed_dirichlet_lpdf_theta(const double value,
                                            const long theta_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const alpha_ptr)
          : stan::math::vari(value),
            theta_place_(theta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            alpha_ptr_(alpha_ptr) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * ((alpha_ptr_[b + k] - 1.0) / vals[k]);
                                                   }
                                             });

      }

};

template <bool propto, typename T_prob, typename T_prior_size>
stan::return_type_t<T_prob, T_prior_size> dirichlet_lpdf_by_chunks(const T_prob& theta,
                                                                   const T_prior_size& alpha) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      static constexpr const char* function = "dirichlet_lpdf";
      stan::math::check_consistent_sizes(function, "probabilities", theta, "prior sample sizes", alpha);
      const long R = static_cast<long>(theta.size());
      //// (cut SD23: Task 20b O(chunk_size) 1-pass zero-scratch streaming for dirichlet_lpdf(theta_const, alpha_held)
      ////  and dirichlet_lpdf(theta_held, alpha_const); falls through to exact Stock checks on any domain failure)
      constexpr bool sd23_theta_is_contig_double
          = std::is_same<std::decay_t<T_prob>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_prob>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool sd23_alpha_is_contig_double
          = std::is_same<std::decay_t<T_prior_size>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_prior_size>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr (sd23_theta_is_contig_double
                    && !stan::is_constant_all<T_prior_size>::value && !stan::is_stan_scalar<std::decay_t<T_prior_size>>::value) {
            const bool theta_persists = static_cast<long>(theta.size()) == R
                                        && !::nico::auto_chunking::is_on_the_stack(&theta)
                                        && !::nico::auto_chunking::is_on_the_stack(theta.data());
            long held_place = -1;
            if (R > 0 && theta_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const theta_ptr = theta.data();
                  constexpr bool sd23_alpha_summand = include_summand<propto, T_prior_size>::value;
                  constexpr bool sd23_both_summand = include_summand<propto, T_prob, T_prior_size>::value;
                  double sum_alpha = 0.0;
                  double sum_theta = 0.0;
                  double sum_lgamma_alpha = 0.0;
                  double sum_log_theta_alpha_m_1 = 0.0;
                  bool every_ok = true;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   if (!(vals[k] > 0.0) || !(theta_ptr[b + k] >= 0.0)) {
                                                                         chunk_ok = false;
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_ok = false;
                                                                   return;
                                                             }
                                                             double chunk_a = 0.0;
                                                             double chunk_th = 0.0;
                                                             double chunk_lg = 0.0;
                                                             double chunk_lt = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double a_k = vals[k];
                                                                   const double th_k = theta_ptr[b + k];
                                                                   chunk_a += a_k;
                                                                   chunk_th += th_k;
                                                                   if constexpr (sd23_alpha_summand) chunk_lg += lgamma(a_k);
                                                                   if constexpr (sd23_both_summand) chunk_lt += std::log(th_k) * (a_k - 1.0);
                                                             }
                                                             sum_alpha += chunk_a;
                                                             sum_theta += chunk_th;
                                                             if constexpr (sd23_alpha_summand) sum_lgamma_alpha += chunk_lg;
                                                             if constexpr (sd23_both_summand) sum_log_theta_alpha_m_1 += chunk_lt;
                                                       })) {
                        if (every_ok && std::isfinite(sum_theta) && std::fabs(1.0 - sum_theta) <= stan::math::CONSTRAINT_TOLERANCE) {
                              if constexpr (!sd23_both_summand) {
                                    return 0.0;
                              }
                              double lp = 0.0;
                              if constexpr (sd23_alpha_summand) {
                                    lp += lgamma(sum_alpha) - sum_lgamma_alpha;
                              }
                              lp += sum_log_theta_alpha_m_1;
                              return stan::math::var(new node_of_streamed_dirichlet_lpdf_alpha(lp,
                                                                                               held_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               theta_ptr,
                                                                                               digamma(sum_alpha)));
                        }
                  }
            }
      } else if constexpr (sd23_alpha_is_contig_double
                           && !stan::is_constant_all<T_prob>::value && !stan::is_stan_scalar<std::decay_t<T_prob>>::value) {
            const bool alpha_persists = static_cast<long>(alpha.size()) == R
                                        && !::nico::auto_chunking::is_on_the_stack(&alpha)
                                        && !::nico::auto_chunking::is_on_the_stack(alpha.data());
            long held_place = -1;
            if (R > 0 && alpha_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const alpha_ptr = alpha.data();
                  constexpr bool sd23_alpha_summand = include_summand<propto, T_prior_size>::value;
                  constexpr bool sd23_both_summand = include_summand<propto, T_prob, T_prior_size>::value;
                  double sum_alpha = 0.0;
                  double sum_theta = 0.0;
                  double sum_lgamma_alpha = 0.0;
                  double sum_log_theta_alpha_m_1 = 0.0;
                  bool every_ok = true;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   if (!(alpha_ptr[b + k] > 0.0) || !(vals[k] >= 0.0)) {
                                                                         chunk_ok = false;
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_ok = false;
                                                                   return;
                                                             }
                                                             double chunk_a = 0.0;
                                                             double chunk_th = 0.0;
                                                             double chunk_lg = 0.0;
                                                             double chunk_lt = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double th_k = vals[k];
                                                                   const double a_k = alpha_ptr[b + k];
                                                                   chunk_a += a_k;
                                                                   chunk_th += th_k;
                                                                   if constexpr (sd23_alpha_summand) chunk_lg += lgamma(a_k);
                                                                   if constexpr (sd23_both_summand) chunk_lt += std::log(th_k) * (a_k - 1.0);
                                                             }
                                                             sum_alpha += chunk_a;
                                                             sum_theta += chunk_th;
                                                             if constexpr (sd23_alpha_summand) sum_lgamma_alpha += chunk_lg;
                                                             if constexpr (sd23_both_summand) sum_log_theta_alpha_m_1 += chunk_lt;
                                                       })) {
                        if (every_ok && std::isfinite(sum_theta) && std::fabs(1.0 - sum_theta) <= stan::math::CONSTRAINT_TOLERANCE) {
                              if constexpr (!sd23_both_summand) {
                                    return 0.0;
                              }
                              double lp = 0.0;
                              if constexpr (sd23_alpha_summand) {
                                    lp += lgamma(sum_alpha) - sum_lgamma_alpha;
                              }
                              lp += sum_log_theta_alpha_m_1;
                              return stan::math::var(new node_of_streamed_dirichlet_lpdf_theta(lp,
                                                                                               held_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               alpha_ptr));
                        }
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_prob>() + bytes_of_a_row_of<T_prior_size>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && !stan::is_constant_all<T_prob>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prior_size>>::value && !stan::is_constant_all<T_prior_size>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_prob>() + number_column_copied_under_kind_3<T_prior_size>();
      const int kind_of_the_partials = 0;
      //// (operands 0, 1: theta, alpha)
      operand_run_by_chunks o[2] = {operand_of(theta, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& theta_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_prior_size>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk)
      const bool theta_takes_it_here = theta_has_vars && !(theta_o.is_a_column && theta_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      //// (cut DL1, normal_lpdf.hpp's FWP1-FW form: one column of vars that can take its partials in the forward (the
      ////  operand's own test) has them put into the block's gradient in pass 2, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing. Stan's checks
      ////  throw after pass 1, before pass 2 writes a row)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(theta_has_vars) + static_cast<int>(alpha_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = theta_has_vars ? theta_o : alpha_o;
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr bool alpha_summand = include_summand<propto, T_prior_size>::value;
      constexpr bool both_summand = include_summand<propto, T_prob, T_prior_size>::value;
      //// (pass 1, chunk by chunk: Stan's checks, check_positive(alpha) and check_simplex(theta), and sum(alpha))
      double sum_alpha = 0.0;
      double sum_theta = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of dirichlet_lpdf on each chunk: the chunk's theta and alpha as arrays (theta_dbl,
      ////  alpha_dbl), the checks and alpha_dbl.sum(); then, in pass 2, alpha_m_1 = alpha_dbl - 1, theta_log =
      ////  theta_dbl.log(), the sums of lgamma(alpha_dbl) and theta_log alpha_m_1, the partials alpha_m_1 / theta_dbl
      ////  and digamma(sum alpha) - digamma(alpha_dbl) + theta_log; its to_ref intermediates held in the one workspace
      ////  of the chunks, taken once and reused for every chunk)
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto theta_dbl = values_of_the_chunk(theta_o, theta, s, n);
            const auto alpha_dbl = values_of_the_chunk(alpha_o, alpha, s, n);
            every_row_checks = every_row_checks && every_one_of(alpha_dbl > 0.0) && every_one_of(theta_dbl >= 0.0);
            sum_alpha += sum_of_the_chunk(alpha_dbl, n);
            sum_theta += sum_of_the_chunk(theta_dbl, n);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double theta_i = theta_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  every_row_checks = every_row_checks && alpha_i > 0 && theta_i >= 0;
                  sum_alpha += alpha_i;
                  sum_theta += theta_i;
            }
      }
      if (!every_row_checks || !(std::fabs(1.0 - sum_theta) <= stan::math::CONSTRAINT_TOLERANCE)) {
            //// (a row or the sum out of bounds: Stan's own checks on the whole operands, in Stan's order, throw
            ////  Stan's message)
            stan::math::check_positive(function, "prior sample sizes", stan::math::value_of(alpha));
            stan::math::check_simplex(function, "probabilities", stan::math::value_of(theta));
      }
      //// (pass 2, chunk by chunk: Stan's value, lgamma(sum alpha) - sum lgamma(alpha) + sum log(theta) (alpha - 1),
      ////  and its partials, d/dtheta = (alpha - 1) / theta, d/dalpha = digamma(sum alpha) - digamma(alpha) + log(theta))
      const double digamma_of_the_sum = alpha_has_vars ? digamma(sum_alpha) : 0.0;
      double sum_lgamma_alpha = 0.0;
      double sum_log_theta_alpha_m_1 = 0.0;
      //// (pass 2 on the chunk view: the rows' nodes were put in the store in pass 1, so each chunk is read again
      ////  without filling them again)
      workspace_of_a_chunk w_alpha_m_1, w_theta_log;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            const auto theta_dbl = values_of_the_chunk(theta_o, theta, s, n);
            const auto alpha_dbl = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto alpha_m_1 = w_alpha_m_1.hold(alpha_dbl - 1.0, n);
            const auto theta_log = w_theta_log.hold(log_of(theta_dbl), n);
            if constexpr (alpha_summand) {
                  //// (cut SQ1: stock's lgamma(alpha).colwise().sum() has no packets, one sequential redux through every
                  ////  chunk; before, sum_of_the_chunk, kept)
                  // sum_lgamma_alpha += sum_of_the_chunk(lgamma_of_dirichlet_lpdf(alpha_dbl), n);
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_prior_size>>::value) {
                        add_the_sum_of_the_chunk(sum_lgamma_alpha, stan::math::lgamma(alpha_dbl), n);
                  } else {
                        add_the_sum_of_the_chunk(sum_lgamma_alpha, alpha_dbl.unaryExpr([](const double v) { return stan::math::lgamma(v); }), n);
                  }
            }
            if constexpr (both_summand) {
                  sum_log_theta_alpha_m_1 += sum_of_the_chunk(theta_log * alpha_m_1, n);
            }
            if (theta_takes_it_here) {
                  take_the_partials_of_the_chunk(theta_o, s, n, alpha_m_1 / theta_dbl);
            }
            if (alpha_takes_it_here) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_prior_size>>::value) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, digamma_of_the_sum - stan::math::digamma(alpha_dbl) + theta_log);
                  } else {
                        take_the_partials_of_the_chunk(alpha_o, s, n, digamma_of_the_sum - alpha_dbl.unaryExpr([](const double v) { return stan::math::digamma(v); }) + theta_log);
                  }
            }
            //// (cut DL1: the one column's own partials of the chunk into the block's gradient, Stan's (alpha - 1) / theta
            ////  for theta and digamma(sum alpha) - digamma(alpha) + log(theta) for alpha, as the two lines above)
            if (column_added_in_the_forward == &theta_o) {
                  theta_o.add_the_partials_of_the_rows(s, n, alpha_m_1 / theta_dbl);
            } else if (column_added_in_the_forward == &alpha_o) {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_prior_size>>::value) {
                        alpha_o.add_the_partials_of_the_rows(s, n, digamma_of_the_sum - stan::math::digamma(alpha_dbl) + theta_log);
                  } else {
                        alpha_o.add_the_partials_of_the_rows(s, n, digamma_of_the_sum - alpha_dbl.unaryExpr([](const double v) { return stan::math::digamma(v); }) + theta_log);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double theta_i = theta_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double log_theta_i = std::log(theta_i);
                  const double alpha_m_1 = alpha_i - 1.0;
                  if constexpr (alpha_summand) sum_lgamma_alpha += lgamma(alpha_i);
                  if constexpr (both_summand) sum_log_theta_alpha_m_1 += log_theta_i * alpha_m_1;
                  if constexpr (theta_has_vars) theta_o.take_the_partial(i, alpha_m_1 / theta_i);
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, digamma_of_the_sum - digamma(alpha_i) + log_theta_i);
                  }
            }
      }
      double lp = 0.0;
      if constexpr (alpha_summand) lp += lgamma(sum_alpha) - sum_lgamma_alpha;
      if constexpr (both_summand) lp += sum_log_theta_alpha_m_1;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of dirichlet_lpdf (prim/prob/dirichlet_lpdf.hpp), as pass 2 above takes them: (alpha - 1)
            ////  / theta for theta, digamma(sum alpha) - digamma(alpha) + log(theta) for alpha; digamma(sum alpha), the
            ////  one number of pass 1, taken by value; the operands' values from their own records)
            const auto lines = [digamma_of_the_sum, piece_of_theta_log = w_theta_log](const operand_run_by_chunks* operands,
                                                                                       const long s,
                                                                                       const long m,
                                                                                       double* const* rooms) {

                  const operand_run_by_chunks& theta_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  double* const theta_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  //// (cut KL1dl: alpha's line as stock's (prim/prob/dirichlet_lpdf.hpp :101-103, :117-121): theta_log =
                  ////  theta_dbl.log() (Eigen's packet log) into the forward's piece, digamma(alpha) on each element
                  ////  (apply_scalar_unary), then digamma(sum alpha) - digamma(alpha) + theta_log into alpha's room. The rows are
                  ////  read once: theta's line into its room, theta into the piece, alpha into alpha's room)
                  if (alpha_room != nullptr && m > 0) {
                        if (piece_of_theta_log.place == nullptr || piece_of_theta_log.room < m) {
                              ::nico::auto_chunking::never_run_unchunked("dirichlet_lpdf's lines with no piece of the forward for theta_log", m);
                        }
                        double* const place_of_theta_log = piece_of_theta_log.place;
                        for (long i = s; i < s + m; i++) {
                              const double theta_val = theta_r.value(i);
                              const double alpha_val = alpha_r.value(i);
                              if (theta_room != nullptr) theta_room[i - s] = (alpha_val - 1.0) / theta_val;
                              place_of_theta_log[i - s] = theta_val;
                              alpha_room[i - s] = alpha_val;
                        }
                        partials_of_a_chunk theta_log(place_of_theta_log, m);
                        theta_log = theta_log.log();
                        partials_of_a_chunk alpha_line(alpha_room, m);
                        alpha_line = digamma_of_the_sum - alpha_line.unaryExpr([](const double x) { return stan::math::digamma(x); }) + theta_log;
                        return;
                  }
                  for (long i = s; i < s + m; i++) {
                        const double theta_val = theta_r.value(i);
                        const double alpha_val = alpha_r.value(i);
                        if (theta_room != nullptr) theta_room[i - s] = (alpha_val - 1.0) / theta_val;
                        if (alpha_room != nullptr) {
                              alpha_room[i - s] = digamma_of_the_sum - stan::math::digamma(alpha_val) + std::log(theta_val);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(lp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
