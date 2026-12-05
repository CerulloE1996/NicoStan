#pragma once
//// bernoulli_logit_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/bernoulli_logit_lpmf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen
//// expressions (signs = 2 n - 1, ntheta = signs theta, exp_m_ntheta = exp(-ntheta), the selects of the value and of the
//// partial) on the chunk's view of theta (values_of_the_chunk), its to_ref intermediates held in the one workspace of
//// the chunks, taken once and reused for every chunk. The forward runs the value and each row's partials chunk by chunk;
//// the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data n is read in place, never
//// stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD1: streaming vari node for bernoulli_logit_lpmf over a pure-numbers held theta DAG, Task 20b:
////  5 scalar/pointer fields on Stan's arena, O(chunk_size) chain scratch 2811281627L, zero O(R) stores)
class node_of_streamed_bernoulli_logit_lpmf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_bernoulli_logit_lpmf(const double value,
                                            const long theta_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const int* const n_ptr,
                                            const int n_scalar)
          : stan::math::vari(value),
            theta_place_(theta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            if (adj_ == 0.0) return;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const exp_m_ntheta_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281627L>>(chunk_cap).data();
            const double seed = adj_;
            static constexpr double cutoff = 20.0;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_ntheta(exp_m_ntheta_buf, m);
                                                   if (n_ptr_ != nullptr) {
                                                         const auto signs = 2.0 * Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>() - 1.0;
                                                         const auto ntheta = signs * theta_val;
                                                         exp_m_ntheta = (-ntheta).exp();
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (ntheta > cutoff).select(-exp_m_ntheta,
                                                                                               (ntheta >= -cutoff).select(signs * exp_m_ntheta / (exp_m_ntheta + 1.0), signs));
                                                   } else {
                                                         const double sign_sc = 2.0 * static_cast<double>(n_scalar_) - 1.0;
                                                         const auto ntheta = sign_sc * theta_val;
                                                         exp_m_ntheta = (-ntheta).exp();
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (ntheta > cutoff).select(-exp_m_ntheta,
                                                                                               (ntheta >= -cutoff).select(sign_sc * exp_m_ntheta / (exp_m_ntheta + 1.0), sign_sc));
                                                   }
                                             });

      }

};

template <bool propto, typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_logit_lpmf_by_chunks(const T_n& n,
                                                           const T_prob& theta) {

      using stan::math::exp;
      using stan::math::include_summand;
      using stan::math::log1p;
      static constexpr const char* function = "bernoulli_logit_lpmf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      //// (cut SD1: Task 20b O(chunk_size) streaming path when theta is a pure-numbers held DAG and n is persistent)
      if constexpr (!stan::is_constant_all<T_prob>::value && !stan::is_stan_scalar<std::decay_t<T_prob>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd1_n_is_scalar = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd1_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const exp_m_ntheta_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281627L>>(chunk_cap).data();
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd1_n_is_scalar) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd1_n_is_scalar) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  static constexpr double cutoff = 20.0;
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(vals, m);
                                                             const bool theta_ok = (theta_val == theta_val).all();
                                                             if ((theta_ok == false) && (has_bad_theta == false)) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         if (std::isnan(vals[k])) {
                                                                               has_bad_theta = true;
                                                                               first_bad_theta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             if constexpr (sd1_n_is_scalar) {
                                                                   const bool n_ok = (n_sc >= 0 && n_sc <= 1);
                                                                   every_row_checks = every_row_checks && n_ok && theta_ok;
                                                                   if ((n_ok == false) || (theta_ok == false)) return;
                                                                   const double sign_sc = 2.0 * static_cast<double>(n_sc) - 1.0;
                                                                   const auto ntheta = sign_sc * theta_val;
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_ntheta(exp_m_ntheta_buf, m);
                                                                   exp_m_ntheta = (-ntheta).exp();
                                                                   add_the_sum_of_the_chunk(logp,
                                                                                            (ntheta > cutoff).select(-exp_m_ntheta,
                                                                                                                     (ntheta < -cutoff).select(ntheta, -log1p_of(exp_m_ntheta))),
                                                                                            m);
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<int, -1, 1>> n_c(n_ptr + b, m);
                                                                   const bool n_ok = ((n_c >= 0) && (n_c <= 1)).all();
                                                                   every_row_checks = every_row_checks && n_ok && theta_ok;
                                                                   if ((n_ok == false) || (theta_ok == false)) return;
                                                                   const auto signs = 2.0 * n_c.template cast<double>() - 1.0;
                                                                   const auto ntheta = signs * theta_val;
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_ntheta(exp_m_ntheta_buf, m);
                                                                   exp_m_ntheta = (-ntheta).exp();
                                                                   add_the_sum_of_the_chunk(logp,
                                                                                            (ntheta > cutoff).select(-exp_m_ntheta,
                                                                                                                     (ntheta < -cutoff).select(ntheta, -log1p_of(exp_m_ntheta))),
                                                                                            m);
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              stan::math::check_bounded(function, "n", n, 0, 1);
                              if (has_bad_theta) {
                                    stan::math::check_not_nan(function, "Logit transformed probability parameter", first_bad_theta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_prob>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_bernoulli_logit_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial line below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && !stan::is_constant_all<T_prob>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prob>>::value && stan::is_constant_all<T_prob>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operand 0: theta; n is integer data, read in place)
      operand_run_by_chunks o[1] = {operand_of(theta, R, kind_of_the_partials)};
      operand_run_by_chunks& theta_o = o[0];
      constexpr bool theta_has_vars = !stan::is_constant_all<T_prob>::value;
      constexpr bool n_is_a_scalar = std::is_integral<std::decay_t<T_n>>::value;
      // auto n_at = [&](const long i) -> int {
      //       if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
      //             return n;
      //       } else {
      //             return n.data()[i];
      //       }
      // };
      static constexpr double cutoff = 20.0;
      //// (Stan's logp = sum(select(...)) over the rows)
      double logp = 0.0;
      bool every_row_checks = true;
      workspace_of_a_chunk w_signs, w_ntheta, w_exp_m_ntheta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            //// (the counts of the chunk, as Stan's as_value_column_array_or_scalar(n) reads them: a scalar count its
            ////  number, a column of counts an Eigen array of the chunk's counts, mapped where they are)
            const auto n_c = [&]() {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<int>(n);
                  } else {
                        return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, m);
                  }
            }();
            //// (Stan's n_double, the counts as numbers)
            const auto n_double = [&]() {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<double>(n_c);
                  } else {
                        return n_c.template cast<double>();
                  }
            }();
            const auto theta_val = values_of_the_chunk(theta_o, theta, s, m);
            //// (Stan's checks: n in [0, 1]; theta not nan (a nan is the one number not equal to itself))
            every_row_checks = every_row_checks && every_one_of((n_c >= 0) && (n_c <= 1))
                               && every_one_of(theta_val == theta_val);
            //// (Stan's signs = 2 * n - 1 of n as a double, ntheta = signs * theta, exp_m_ntheta = exp(-ntheta))
            const auto signs = w_signs.hold(2.0 * n_double - 1.0, m);
            const auto ntheta = w_ntheta.hold(signs * theta_val, m);
            const auto exp_m_ntheta = w_exp_m_ntheta.hold(exp_of(-ntheta), m);
            //// (cut IL1e: stock's sum of Eigen's member select (:70-73) has no packets, one sequential redux through every
            ////  chunk into logp, that sum's own total. Before, sum_of_the_chunk, kept)
            if constexpr (std::is_arithmetic<std::decay_t<decltype(ntheta)>>::value) {
                  add_the_sum_of_the_chunk(logp,
                                           (ntheta > cutoff) ? (-exp_m_ntheta)
                                                             : ((ntheta < -cutoff) ? ntheta : (-log1p_of(exp_m_ntheta))),
                                           m);
            } else {
                  add_the_sum_of_the_chunk(logp,
                                           (ntheta > cutoff).select(-exp_m_ntheta,
                                                                    (ntheta < -cutoff).select(ntheta, -log1p_of(exp_m_ntheta))),
                                           m);
            }
            //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
            if (theta_has_vars && !(theta_o.is_a_column && kind_of_the_partials == 3)) {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(ntheta)>>::value) {
                        take_the_partials_of_the_chunk(theta_o, s, m,
                                                       (ntheta > cutoff) ? (-exp_m_ntheta)
                                                                         : ((ntheta >= -cutoff) ? (signs * exp_m_ntheta / (exp_m_ntheta + 1.0)) : signs));
                  } else {
                        take_the_partials_of_the_chunk(theta_o, s, m,
                                                       (ntheta > cutoff).select(-exp_m_ntheta,
                                                                                (ntheta >= -cutoff).select(signs * exp_m_ntheta / (exp_m_ntheta + 1.0), signs)));
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long m = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(theta_o, theta, s, m);
      //       for (long i = s; i < s + m; i++) {
      //             const int n_i = n_at(i);
      //             const double theta_i = theta_o.value(i);
      //             //// (Stan's checks: n in [0, 1]; theta not nan; a row out of bounds takes no maths)
      //             if (!(n_i >= 0 && n_i <= 1 && !std::isnan(theta_i))) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             //// (Stan's signs = 2 * n - 1 of n as a double, ntheta = signs * theta, exp_m_ntheta = exp(-ntheta))
      //             const double sign = 2 * static_cast<double>(n_i) - 1;
      //             const double ntheta = sign * theta_i;
      //             const double exp_m_ntheta = exp(-ntheta);
      //             logp += (ntheta > cutoff) ? -exp_m_ntheta : ((ntheta < -cutoff) ? ntheta : -log1p(exp_m_ntheta));
      //             if constexpr (theta_has_vars) {
      //                   theta_o.take_the_partial(i,
      //                                            (ntheta > cutoff)
      //                                                ? -exp_m_ntheta
      //                                                : ((ntheta >= -cutoff)
      //                                                       ? sign * exp_m_ntheta / (exp_m_ntheta + 1)
      //                                                       : sign));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "n", n, 0, 1);
            stan::math::check_not_nan(function, "Logit transformed probability parameter", stan::math::value_of(theta));
      }
      if constexpr (!include_summand<propto, T_prob>::value) {
            return 0.0;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of bernoulli_logit_lpmf, as the chunk loop above takes it, element by element: with
            ////  sign = 2 n - 1, ntheta = sign theta, e = exp(-ntheta): -e above the cutoff, sign e / (e + 1) from -cutoff,
            ////  sign below it; n read where it is, one pointer and one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_scalar) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_scalar) {
                        return static_cast<int>(n);
                  } else {
                        return 0;
                  }
            }();
            const auto partials_of_a_chunk = [n_data, n_one](const operand_run_by_chunks* operands,
                                                              const int k,
                                                              const long s,
                                                              const long m,
                                                              double* partials) {

                  (void)k;
                  const operand_run_by_chunks& theta_r = operands[0];
                  if (m > 0 && theta_r.is_a_column) {
                        (void)theta_r.value(s);
                        if (theta_r.plain_values != nullptr) {
                              double* const exp_m_ntheta_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281627L>>(m).data();
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_val(theta_r.plain_values + s, m);
                              Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_ntheta(exp_m_ntheta_buf, m);
                              if (n_data != nullptr) {
                                    const auto signs = 2.0 * Eigen::Map<const Eigen::Array<int, -1, 1>>(n_data + s, m).template cast<double>() - 1.0;
                                    const auto ntheta = signs * theta_val;
                                    exp_m_ntheta = (-ntheta).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m)
                                        = (ntheta > cutoff).select(-exp_m_ntheta,
                                                                   (ntheta >= -cutoff).select(signs * exp_m_ntheta / (exp_m_ntheta + 1.0), signs));
                              } else {
                                    const double sign_sc = 2.0 * static_cast<double>(n_one) - 1.0;
                                    const auto ntheta = sign_sc * theta_val;
                                    exp_m_ntheta = (-ntheta).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m)
                                        = (ntheta > cutoff).select(-exp_m_ntheta,
                                                                   (ntheta >= -cutoff).select(sign_sc * exp_m_ntheta / (exp_m_ntheta + 1.0), sign_sc));
                              }
                              return;
                        }
                  }
                  for (long i = s; i < s + m; i++) {
                        const double sign = 2.0 * static_cast<double>(n_data != nullptr ? n_data[i] : n_one) - 1.0;
                        const double ntheta = sign * theta_r.value(i);
                        const double exp_m_ntheta = std::exp(-ntheta);
                        partials[i - s] = ntheta > cutoff ? -exp_m_ntheta
                                          : (ntheta >= -cutoff ? sign * exp_m_ntheta / (exp_m_ntheta + 1.0) : sign);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
