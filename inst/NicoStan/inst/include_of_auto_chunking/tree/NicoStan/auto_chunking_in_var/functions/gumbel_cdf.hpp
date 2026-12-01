#pragma once
//// gumbel_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gumbel_cdf.hpp, in its order, written into the store of the evaluation made
//// once instead of the containers Stan makes. A cdf is a product over the rows, so the forward runs two passes of the
//// chunks, as dirichlet_lpdf: pass 1 Stan's checks, the product cdf and each row's rep_deriv_tmp / (beta cdf_n); pass 2
//// each row's partial times cdf, as Stan's rep_deriv = cdf rep_deriv_tmp / (beta cdf_n). The one node's reverse adds
//// the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gumbel_cdf_declared.hpp>
#include <stan/math/prim/fun/exp.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX4 b: Task 20b streaming node of gumbel_cdf over a pure-numbers held mu, beta a number, the WB1 form
////  (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Mu's partial, stock's partials<1> =
////  -rep_deriv, rep_deriv = cdf * exp(-scaled_diff - exp_m_scaled_diff) / (beta_val * cdf_n)
////  (prim/prob/gumbel_cdf.hpp), the product cdf kept from the forward, worked out again in the reverse chunk by chunk,
////  scaled_diff and exp_m_scaled_diff in the chain's scratch of the forward (tag 2811281659L, the same size, so the
////  same block), cdf_n in the helper's adjs room)
class node_of_streamed_gumbel_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_value_;
      const double cdf_;

      node_of_streamed_gumbel_cdf(const double value,
                                  const long mu_place,
                                  const long R,
                                  const long rows_of_a_chunk,
                                  const double* const y_ptr,
                                  const double y_scalar,
                                  const double beta_value)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            beta_value_(beta_value),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double beta_dbl = beta_value_;
            const double cdf = cdf_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex4_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281659L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex4_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_scaled_diff(ex4_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n_then_adjs(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         scaled_diff = (y_val - mu_val) / beta_dbl;
                                                   } else {
                                                         scaled_diff = (y_scalar_ - mu_val) / beta_dbl;
                                                   }
                                                   exp_m_scaled_diff = (-scaled_diff).exp();
                                                   cdf_n_then_adjs = (-exp_m_scaled_diff).exp();
                                                   cdf_n_then_adjs = seed * (-(cdf * (-scaled_diff - exp_m_scaled_diff).exp() / (beta_dbl * cdf_n_then_adjs)));
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> gumbel_cdf_by_chunks(const T_y& y,
                                                              const T_loc& mu,
                                                              const T_scale& beta) {

      static constexpr const char* function = "gumbel_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, mu, beta));
      //// (cut EX4 b: Task 20b streaming when mu is a pure-numbers held DAG, beta a number and y numbers that persist
      ////  (guard 1): a scalar partial would need cdf before its sum, so beta with an adjoint takes the path below, as do
      ////  any other operands, a beta out of bounds, or a stream the helper does not take)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex4_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double beta_dbl = static_cast<double>(beta);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex4_y_is_a_number) {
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
                  //// (three chunks of doubles: scaled_diff, exp_m_scaled_diff, cdf_n, each held apart as stock's to_ref)
                  double* const ex4_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281659L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex4_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex4_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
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
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex4_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_scaled_diff(ex4_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n(ex4_buf + 2 * chunk_cap, c);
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
                                                             //// (stock's exp_m_scaled_diff = exp(-scaled_diff), cdf_n = exp(-exp_m_scaled_diff), cdf the
                                                             ////  product of cdf_n, chunk by chunk as exponential_cdf.hpp :73)
                                                             exp_m_scaled_diff = (-scaled_diff).exp();
                                                             cdf_n = (-exp_m_scaled_diff).exp();
                                                             cdf *= cdf_n.prod();
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then beta (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        return stan::math::var(new node_of_streamed_gumbel_cdf(cdf, held_place, R, stream_chunk, y_ptr, y_sc, beta_dbl));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      //// (cut CF1g, as CF1w: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) > rows_of_a_chunk
      ////  bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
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
      //// (pass 1, chunk by chunk: Stan's checks, y not nan, mu finite, beta positive; scaled_diff = (y - mu) / beta,
      ////  cdf_n = exp(-exp(-scaled_diff)), cdf = prod(cdf_n); each row's q = exp(-scaled_diff - exp(-scaled_diff)) /
      ////  (beta cdf_n): d/dy = q, d/dmu = -q, d/dbeta = -q scaled_diff, before the product)
      double cdf = 1.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of gumbel_cdf on each chunk, term for term: scaled_diff = (y_val - mu_val) / beta_val,
      ////  exp_m_scaled_diff = exp(-scaled_diff), cdf_n = exp(-exp_m_scaled_diff), the chunk's prod(cdf_n) into cdf
      ////  (Stan's cdf_n itself when every operand is a scalar), rep_deriv_tmp = exp(-scaled_diff - exp_m_scaled_diff)
      ////  and each row's q = rep_deriv_tmp / (beta_val cdf_n): d/dy = q, d/dmu = -q, d/dbeta = -q scaled_diff, before
      ////  the factor cdf; its to_ref intermediates held in the one workspace of the chunks, taken once and reused for
      ////  every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_scaled_diff, w_exp_m_scaled_diff, w_cdf_n, w_q;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not NaN; mu finite; beta positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(beta_val > 0.0);
            const auto scaled_diff = w_scaled_diff.hold((y_val - mu_val) / beta_val, n);
            const auto exp_m_scaled_diff = w_exp_m_scaled_diff.hold(exp_of(-scaled_diff), n);
            const auto cdf_n = w_cdf_n.hold(exp_of(-exp_m_scaled_diff), n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_n)>>::value) {
                  cdf *= cdf_n;
            } else {
                  cdf *= cdf_n.prod();
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            //// (cut CF1g: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
            (void)y_takes_it_here;
            (void)mu_takes_it_here;
            (void)beta_takes_it_here;
#if 0
            if (y_takes_it_here || mu_takes_it_here || beta_takes_it_here) {
                  const auto q = w_q.hold(exp_of(-scaled_diff - exp_m_scaled_diff) / (beta_val * cdf_n), n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, q);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, -q);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n, -q * scaled_diff);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1g)
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double beta_i = beta_o.value(i);
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && beta_i > 0;
                  const double scaled_diff = (y_i - mu_i) / beta_i;
                  const double exp_m_scaled_diff = stan::math::exp(-scaled_diff);
                  const double cdf_n = stan::math::exp(-exp_m_scaled_diff);
                  cdf *= cdf_n;
                  const double rep_deriv_tmp = stan::math::exp(-scaled_diff - exp_m_scaled_diff);
                  const double q = rep_deriv_tmp / (beta_i * cdf_n);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, q);
                  }
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, -q);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -q * scaled_diff);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(beta));
      }
      //// (pass 2, chunk by chunk: each row's partial times cdf; a scalar var's sum times cdf)
      //// (cut CF1g, as CF1w: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside, rep_deriv = cdf rep_deriv_tmp / (beta cdf_n), summed as stock's broadcast does, in a second pass of the
      ////  chunks on the forward's own pieces; every column of vars is of kind 3, its line in the reverse below. The
      ////  factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool beta_is_one_number = beta_has_vars && !beta_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || beta_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, n);
                  fill_the_rows_of(mu_o, mu, s, n);
                  fill_the_rows_of(beta_o, beta, s, n);
                  const auto y_val = values_of_the_chunk(y_o, y, s, n);
                  const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
                  const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
                  const auto scaled_diff = w_scaled_diff.hold((y_val - mu_val) / beta_val, n);
                  const auto exp_m_scaled_diff = w_exp_m_scaled_diff.hold(exp_of(-scaled_diff), n);
                  const auto cdf_n = w_cdf_n.hold(exp_of(-exp_m_scaled_diff), n);
                  const auto rep_deriv = w_q.hold(cdf * exp_of(-scaled_diff - exp_m_scaled_diff) / (beta_val * cdf_n), n);
                  if (y_is_one_number) y_o.partial_of_the_scalar += sum_of_the_chunk(rep_deriv, n);
                  if (mu_is_one_number) mu_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv, n);
                  if (beta_is_one_number) beta_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv * scaled_diff, n);
            }
      }
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& o_k = o[k];
      //             if (!o_k.has_vars || !o_k.is_a_column) continue;
      //             for (long i = s; i < e; i++) o_k.partials[i] *= cdf;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= cdf;
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of gumbel_cdf before the product (prim/prob/gumbel_cdf.hpp :70-98), as the chunk loop above
            ////  takes them: scaled_diff = (y - mu) / beta, exp_m_scaled_diff = exp(-scaled_diff), cdf_n =
            ////  exp(-exp_m_scaled_diff), q = exp(-scaled_diff - exp_m_scaled_diff) / (beta cdf_n): q for y, -q for mu, -q
            ////  scaled_diff for beta; the product cdf is each column's factor_of_the_partials (above), applied by the
            ////  reverse; the operands' values from their own records, nothing captured)
            //// (cut CF1g: the lines keep cdf, one number, and take stock's rep_deriv = cdf rep_deriv_tmp / (beta cdf_n), cdf
            ////  first (:89-90); the line without cdf, kept as a comment)
            const auto lines = [cdf, room_of_scaled_diff = w_scaled_diff.place, room_of_exp_m_scaled_diff = w_exp_m_scaled_diff.place,
                                room_of_cdf_n = w_cdf_n.place](const operand_run_by_chunks* operands,
                                                              const long s,
                                                              const long m,
                                                              double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const beta_room = rooms[2];
                  //// (cut KL1g: stock's to_ref sequence (prim/prob/gumbel_cdf.hpp :70-98), each one assignment of its own:
                  ////  scaled_diff, exp_m_scaled_diff and cdf_n (Eigen's packet exp) into the forward's own pieces, rep_deriv =
                  ////  cdf exp(-scaled_diff - exp_m_scaled_diff) / (beta cdf_n) into y's partial room (else mu's, else beta's),
                  ////  then mu's -rep_deriv and beta's -rep_deriv scaled_diff. A held column is copied first into a room read
                  ////  before it is written: y into scaled_diff's piece, mu into exp_m_scaled_diff's, beta into beta's room
                  ////  (else mu's, else y's). The row loop of std::exp before, gone)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  double* const room_of_rep_deriv = (y_room != nullptr) ? y_room : ((mu_room != nullptr) ? mu_room : beta_room);
                  double* const room_of_a_held_beta = (beta_room != nullptr) ? beta_room : ((mu_room != nullptr) ? mu_room : y_room);
                  const bool the_rooms_are_there = room_of_scaled_diff != nullptr && room_of_exp_m_scaled_diff != nullptr
                                                   && room_of_cdf_n != nullptr
                                                   && (!beta_is_held_here || room_of_a_held_beta != nullptr);
                  if (m > 0 && the_rooms_are_there && room_of_rep_deriv != nullptr) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_scaled_diff[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_exp_m_scaled_diff[i] = mu_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_beta[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_scaled_diff : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu
                            = mu_is_held_here ? room_of_exp_m_scaled_diff : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_beta
                            = beta_is_held_here ? room_of_a_held_beta : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype((y_val - mu_val) / beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("gumbel_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(room_of_scaled_diff, m);
                                    scaled_diff = (y_val - mu_val) / beta_val;
                                    Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_scaled_diff(room_of_exp_m_scaled_diff, m);
                                    exp_m_scaled_diff = (-scaled_diff).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n(room_of_cdf_n, m);
                                    cdf_n = (-exp_m_scaled_diff).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>> rep_deriv(room_of_rep_deriv, m);
                                    rep_deriv = cdf * (-scaled_diff - exp_m_scaled_diff).exp() / (beta_val * cdf_n);
                                    if (room_of_rep_deriv == y_room) {
                                          if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -rep_deriv;
                                          if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -rep_deriv * scaled_diff;
                                    } else if (room_of_rep_deriv == mu_room) {
                                          if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -rep_deriv * scaled_diff;
                                          rep_deriv = -rep_deriv;
                                    } else {
                                          rep_deriv = -rep_deriv * scaled_diff;
                                    }
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& mu_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, beta_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_beta(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_mu, m));
                              } else {
                                    with_beta(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && room_of_rep_deriv != nullptr) {
                        ::nico::auto_chunking::never_run_unchunked("gumbel_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
