#pragma once
//// gumbel_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gumbel_lccdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gumbel_lccdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX3 b: Task 20b streaming node of gumbel_lccdf over a pure-numbers held mu, the WB1 form (weibull_lccdf.hpp):
////  8 scalar and pointer fields on Stan's arena, nothing of R. Beta's partial, stock's partials<2> = rep_deriv *
////  scaled_diff, summed in the forward; mu's, stock's partials<1> = rep_deriv, rep_deriv = exp(-scaled_diff -
////  exp_m_scaled_diff) / (beta_val * ccdf_n) (prim/prob/gumbel_lccdf.hpp), worked out again in the reverse chunk by
////  chunk, scaled_diff and exp_m_scaled_diff in the chain's scratch of the forward (tag 2811281656L, the same size, so
////  the same block), ccdf_n in the helper's adjs room)
class node_of_streamed_gumbel_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const beta_vi_;
      const double beta_value_;
      const double d_beta_;

      node_of_streamed_gumbel_lccdf(const double value,
                                    const long mu_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar,
                                    stan::math::vari* const beta_vi,
                                    const double beta_value,
                                    const double d_beta)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            beta_vi_(beta_vi),
            beta_value_(beta_value),
            d_beta_(d_beta) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: beta's add before the seeded pass returns, so that pass sees it)
            if (beta_vi_ != nullptr) beta_vi_->adj_ += adj_ * d_beta_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double beta_dbl = beta_value_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex3_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281656L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex3_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_scaled_diff(ex3_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> ccdf_then_adjs(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         scaled_diff = (y_val - mu_val) / beta_dbl;
                                                   } else {
                                                         scaled_diff = (y_scalar_ - mu_val) / beta_dbl;
                                                   }
                                                   exp_m_scaled_diff = (-scaled_diff).exp();
                                                   ccdf_then_adjs = 1.0 - (-exp_m_scaled_diff).exp();
                                                   ccdf_then_adjs = seed * ((-scaled_diff - exp_m_scaled_diff).exp() / (beta_dbl * ccdf_then_adjs));
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> gumbel_lccdf_by_chunks(const T_y& y,
                                                                const T_loc& mu,
                                                                const T_scale& beta) {

      static constexpr const char* function = "gumbel_lccdf";
      //// (Stan reads the rows of every operand as one array; consistent sizes, so no row is read past an operand's
      ////  end)
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, mu, beta));
      //// (cut EX3 b: Task 20b streaming when mu is a pure-numbers held DAG, y numbers that persist (guard 1), beta a
      ////  scalar with an adjoint or a number; any other operands, a beta out of bounds, or a stream the helper does not
      ////  take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_scale>>::value || stan::is_var<std::decay_t<T_scale>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex3_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex3_beta_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double beta_dbl = stan::math::value_of(beta);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex3_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(beta_dbl) && beta_dbl > 0.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles: scaled_diff, exp_m_scaled_diff, ccdf_n, each held apart as stock's to_ref)
                  double* const ex3_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281656L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex3_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex3_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: beta's node noted when a chunk is open)
                  if constexpr (ex3_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta.vi_);
                        }
                  }
                  double ccdf_log = 0.0;
                  double d_beta = 0.0;
                  bool a_y_of_nan = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_mu && !mu_val.isFinite().all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex3_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_scaled_diff(ex3_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> ccdf_n(ex3_buf + 2 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (y_val.isNaN().any()) a_y_of_nan = true;
                                                                   if (a_y_of_nan || has_bad_mu) return;
                                                                   scaled_diff = (y_val - mu_val) / beta_dbl;
                                                             } else {
                                                                   if (std::isnan(y_sc)) a_y_of_nan = true;
                                                                   if (a_y_of_nan || has_bad_mu) return;
                                                                   scaled_diff = (y_sc - mu_val) / beta_dbl;
                                                             }
                                                             //// (stock's exp_m_scaled_diff = exp(-scaled_diff), ccdf_n = 1.0 - exp(-exp_m_scaled_diff),
                                                             ////  the value sum(log(ccdf_n)))
                                                             exp_m_scaled_diff = (-scaled_diff).exp();
                                                             ccdf_n = 1.0 - (-exp_m_scaled_diff).exp();
                                                             add_the_sum_of_the_chunk(ccdf_log, ccdf_n.log(), c);
                                                             if constexpr (ex3_beta_has_vars) {
                                                                   //// (stock's rep_deriv * scaled_diff, rep_deriv = exp(-scaled_diff - exp_m_scaled_diff) / (beta_val * ccdf_n))
                                                                   add_the_sum_of_the_chunk(d_beta, ((-scaled_diff - exp_m_scaled_diff).exp() / (beta_dbl * ccdf_n)) * scaled_diff, c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then beta (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex3_beta_has_vars) {
                                    return beta.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_gumbel_lccdf(ccdf_log, held_place, R, stream_chunk, y_ptr, y_sc, beta_vi,
                                                                                beta_dbl, d_beta));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's value, sum(log(ccdf_n)), ccdf_n = 1 - exp(-exp(-scaled_diff)), scaled_diff = (y - mu) / beta, and
      ////  partials with rep_deriv = exp(-scaled_diff - exp(-scaled_diff)) / (beta ccdf_n): d/dy = -rep_deriv, d/dmu =
      ////  rep_deriv, d/dbeta = rep_deriv scaled_diff)
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of gumbel_lccdf on each chunk, term for term: scaled_diff = (y - mu) / beta,
      ////  exp_m_scaled_diff = exp(-scaled_diff), ccdf_n = 1 - exp(-exp_m_scaled_diff), the sum of log(ccdf_n),
      ////  rep_deriv = exp(-scaled_diff - exp_m_scaled_diff) / (beta ccdf_n) and the partials; its to_ref intermediates
      ////  held in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_scaled_diff, w_exp_m_scaled_diff, w_ccdf_n, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not nan, mu finite, beta positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(beta_val > 0.0);
            const auto scaled_diff = w_scaled_diff.hold((y_val - mu_val) / beta_val, n);
            const auto exp_m_scaled_diff = w_exp_m_scaled_diff.hold(exp_of(-scaled_diff), n);
            const auto ccdf_n = w_ccdf_n.hold(1.0 - exp_of(-exp_m_scaled_diff), n);
            ccdf_log += sum_of_the_chunk(log_of(ccdf_n), n);
            if (y_takes_it_here || mu_takes_it_here || beta_takes_it_here) {
                  const auto rep_deriv
                      = w_rep_deriv.hold(exp_of(-scaled_diff - exp_m_scaled_diff) / (beta_val * ccdf_n), n);
                  if constexpr (y_has_vars) {
                        take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                  }
                  if constexpr (mu_has_vars) {
                        take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  }
                  if constexpr (beta_has_vars) {
                        take_the_partials_of_the_chunk(beta_o, s, n, rep_deriv * scaled_diff);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y not nan, mu finite, beta positive)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && beta_i > 0;
                  const double scaled_diff = (y_i - mu_i) / beta_i;
                  const double exp_m_scaled_diff = stan::math::exp(-scaled_diff);
                  const double cdf_log_n_tmp = stan::math::exp(-exp_m_scaled_diff);
                  const double ccdf_n = 1.0 - cdf_log_n_tmp;
                  ccdf_log += stan::math::log(ccdf_n);
                  const double rep_deriv_tmp = stan::math::exp(-scaled_diff - exp_m_scaled_diff);
                  const double rep_deriv = rep_deriv_tmp / (beta_i * ccdf_n);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -rep_deriv);
                  }
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, rep_deriv);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, rep_deriv * scaled_diff);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of gumbel_lccdf, as the chunk loop above takes them: -rep_deriv for y, rep_deriv for mu,
            ////  rep_deriv scaled_diff for beta, with scaled_diff = (y - mu) / beta, exp_m_scaled_diff = exp(-scaled_diff),
            ////  ccdf_n = 1 - exp(-exp_m_scaled_diff) and rep_deriv = exp(-scaled_diff - exp_m_scaled_diff) / (beta
            ////  ccdf_n) shared (prim/prob/gumbel_lccdf.hpp :65-89); the operands' values from their own records, nothing
            ////  captured)
            //// (cut KL1glc: the lines run stock's to_ref sequence into the forward's own pieces, as CF1emn: scaled_diff,
            ////  exp_m_scaled_diff and ccdf_n (Eigen's exp); rep_deriv into ccdf_n's piece (its last read); then y, mu
            ////  and beta, each into its own room, every operand read before any room is written. The row loop of std::exp
            ////  before, kept below, no longer reached)
            const auto lines = [piece_of_scaled_diff = w_scaled_diff, piece_of_exp_m_scaled_diff = w_exp_m_scaled_diff, piece_of_ccdf_n = w_ccdf_n](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const beta_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || beta_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("gumbel_lccdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("gumbel_lccdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((y_val - mu_val) / beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("gumbel_lccdf's lines with every operand a number", m);
                              } else {
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, (y_val - mu_val) / beta_val);
                                    const auto exp_m_scaled_diff = into_its_piece(piece_of_exp_m_scaled_diff, exp_of(-scaled_diff));
                                    const auto ccdf_n = into_its_piece(piece_of_ccdf_n, 1.0 - exp_of(-exp_m_scaled_diff));
                                    const auto rep_deriv = into_its_piece(piece_of_ccdf_n, exp_of(-scaled_diff - exp_m_scaled_diff) / (beta_val * ccdf_n));
                                    if (y_room != nullptr) partials_of_a_chunk(y_room, m) = -rep_deriv;
                                    if (mu_room != nullptr) partials_of_a_chunk(mu_room, m) = rep_deriv;
                                    if (beta_room != nullptr) partials_of_a_chunk(beta_room, m) = rep_deriv * scaled_diff;
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& mu_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, array_of_a_chunk(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, beta_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_beta(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_beta(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double beta_dbl = beta_r.value(n);
                        const double scaled_diff = (y_r.value(n) - mu_r.value(n)) / beta_dbl;
                        const double exp_m_scaled_diff = std::exp(-scaled_diff);
                        const double ccdf_n = 1.0 - std::exp(-exp_m_scaled_diff);
                        const double rep_deriv = std::exp(-scaled_diff - exp_m_scaled_diff) / (beta_dbl * ccdf_n);
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (beta_room != nullptr) beta_room[n - s] = rep_deriv * scaled_diff;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
