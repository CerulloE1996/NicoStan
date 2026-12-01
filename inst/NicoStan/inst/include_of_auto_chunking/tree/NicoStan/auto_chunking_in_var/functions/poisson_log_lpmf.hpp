#pragma once
//// poisson_log_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/poisson_log_lpmf.hpp, term for term and in its order (its three
//// sums: sum(n alpha), then - sum(exp(alpha)) N / size(alpha), then - sum(lgamma(n + 1)) N / size(n); its partials
//// n - exp(alpha)), written into the store of the evaluation made once instead of the containers Stan makes. The counts
//// are read in place (a number or a std::vector<int>); alpha is the one operand of the helper. A scalar alpha's exp is
//// taken once, as Stan takes it once. A row out of Stan's bounds is not computed; Stan's own checks throw Stan's message
//// after the rows. Stan's LOG_ZERO returns (an alpha of +infinity, or of -infinity with a count not 0) give a constant,
//// as Stan's do. The one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD1: streaming vari node for poisson_log_lpmf over a pure-numbers held alpha DAG, Task 20b:
////  5 scalar/pointer fields on Stan's arena, zero O(R) stores)
class node_of_streamed_poisson_log_lpmf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_poisson_log_lpmf(const double value,
                                        const long alpha_place,
                                        const long R,
                                        const long rows_of_a_chunk,
                                        const int* const n_ptr,
                                        const int n_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            if (adj_ == 0.0) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, m);
                                                   if (n_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>() - alpha_val.exp());
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (static_cast<double>(n_scalar_) - alpha_val.exp());
                                                   }
                                             });

      }

};

template <bool propto, typename T_n, typename T_log_rate>
stan::return_type_t<T_log_rate> poisson_log_lpmf_by_chunks(const T_n& n,
                                                           const T_log_rate& alpha) {

      using stan::math::include_summand;
      static constexpr const char* function = "poisson_log_lpmf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", n, "Log rate parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(n, alpha));
      //// (cut SD1: Task 20b O(chunk_size) streaming path when alpha is a pure-numbers held DAG and n is persistent)
      if constexpr (!stan::is_constant_all<T_log_rate>::value && !stan::is_stan_scalar<std::decay_t<T_log_rate>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd1_n_is_column = !std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (!sd1_n_is_column) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const exp_alpha_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281628L>>(chunk_cap).data();
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (!sd1_n_is_column) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (!sd1_n_is_column) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double sum_of_n_alpha = 0.0;
                  double sum_of_exp_alpha = 0.0;
                  double sum_of_lgamma = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool an_alpha_of_infinity = false;
                  bool an_alpha_of_minus_infinity_with_a_count = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, c);
                                                             const auto n_val = [&]() {
                                                                   if constexpr (sd1_n_is_column) {
                                                                         return Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr + b, c).template cast<double>();
                                                                   } else {
                                                                         return static_cast<double>(n_sc);
                                                                   }
                                                             }();
                                                             const bool alpha_ok = (alpha_val == alpha_val).all();
                                                             if (!alpha_ok && !has_bad_alpha) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (std::isnan(vals[k])) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && every_one_of(n_val >= 0.0) && alpha_ok;
                                                             an_alpha_of_infinity = an_alpha_of_infinity || (alpha_val == stan::math::INFTY).any();
                                                             if constexpr (sd1_n_is_column) {
                                                                   an_alpha_of_minus_infinity_with_a_count
                                                                       = an_alpha_of_minus_infinity_with_a_count
                                                                         || ((alpha_val == stan::math::NEGATIVE_INFTY) && (n_val != 0.0)).any();
                                                             } else {
                                                                   an_alpha_of_minus_infinity_with_a_count
                                                                       = an_alpha_of_minus_infinity_with_a_count
                                                                         || ((alpha_val == stan::math::NEGATIVE_INFTY).any() && (n_sc != 0));
                                                             }
                                                             if (!every_row_checks || an_alpha_of_infinity || an_alpha_of_minus_infinity_with_a_count) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_alpha(exp_alpha_buf, c);
                                                             exp_alpha = alpha_val.exp();
                                                             const auto the_n_alpha_terms = n_val * alpha_val;
                                                             for (long i = 0; i < c; i++) sum_of_n_alpha += the_n_alpha_terms.coeff(i);
                                                             sum_of_exp_alpha += sum_of_the_chunk(exp_alpha, c);
                                                             if constexpr (include_summand<propto>::value && sd1_n_is_column) {
                                                                   add_the_sum_of_the_chunk(sum_of_lgamma, (n_val + 1.0).unaryExpr([](const double x) { return stan::math::lgamma(x); }), c);
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              stan::math::check_nonnegative(function, "Random variable", n);
                              if (has_bad_alpha) {
                                    stan::math::check_not_nan(function, "Log rate parameter", first_bad_alpha);
                              }
                        }
                        if constexpr (!include_summand<propto, T_log_rate>::value) {
                              return 0.0;
                        }
                        if (an_alpha_of_infinity || an_alpha_of_minus_infinity_with_a_count) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        const double N = static_cast<double>(R);
                        if constexpr (include_summand<propto>::value && !sd1_n_is_column) {
                              sum_of_lgamma = stan::math::lgamma(static_cast<double>(n_sc) + 1.0);
                        }
                        double logp = sum_of_n_alpha;
                        if constexpr (include_summand<propto, T_log_rate>::value) {
                              logp -= sum_of_exp_alpha * N / static_cast<double>(stan::math::size(alpha));
                        }
                        if constexpr (include_summand<propto>::value) {
                              logp -= sum_of_lgamma * N / static_cast<double>(stan::math::size(n));
                        }
                        return stan::math::var(new node_of_streamed_poisson_log_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc));
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_rate>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial line below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_rate>();
      constexpr int columns_of_vars = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_rate>>::value
                                                        && !stan::is_constant_all<T_log_rate>::value);
      constexpr int columns_of_numbers = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_rate>>::value
                                                           && stan::is_constant_all<T_log_rate>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (the counts, read in place; operand 0: alpha)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[1] = {operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& alpha_o = o[0];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_log_rate>::value;
      constexpr bool n_is_a_column = !stan::is_stan_scalar<std::decay_t<T_n>>::value;
      //// (a scalar alpha's exp, taken once)
      const double exp_alpha_of_a_scalar = alpha_o.is_a_column ? 0.0 : std::exp(alpha_o.number);
      //// (Stan's three sums, kept apart as Stan keeps them)
      double sum_of_n_alpha = 0.0;
      double sum_of_exp_alpha = 0.0;
      double sum_of_lgamma = 0.0;
      bool every_row_checks = true;
      bool an_alpha_of_infinity = false;
      bool an_alpha_of_minus_infinity_with_a_count = false;
      //// (Stan's own Eigen body of poisson_log_lpmf on each chunk, term for term: exp_alpha = exp(alpha_val), the sums
      ////  of n_val alpha_val, exp_alpha (a column alpha) and lgamma(n_val + 1) (a column n), the partials n_val -
      ////  exp_alpha; exp_alpha held in the one workspace of the chunks, taken once and reused for every chunk, a scalar
      ////  alpha's exp the one taken above. The chunk's counts are mapped where they are (integer data, nothing stored),
      ////  a single count is its number. Once a row fails Stan's checks or gives Stan's LOG_ZERO, the result is Stan's
      ////  throw or Stan's constant, so the maths of that chunk and of the chunks after it is not made; the checks still
      ////  read every chunk)
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_log_rate>>::value;
      const auto n_val_of_the_chunk = [&n](const long s, const long c) {
            if constexpr (!stan::is_stan_scalar<std::decay_t<T_n>>::value) {
                  return Eigen::Map<const Eigen::Array<int, -1, 1>>(n.data() + s, c).template cast<double>();
            } else {
                  (void)s;
                  (void)c;
                  return static_cast<double>(n);
            }
      };
      workspace_of_a_chunk w_exp_alpha;
      const auto exp_alpha_of_the_chunk = [&w_exp_alpha, exp_alpha_of_a_scalar](const auto& alpha_val, const long c) {
            if constexpr (!stan::is_stan_scalar<std::decay_t<T_log_rate>>::value) {
                  return w_exp_alpha.hold(exp_of(alpha_val), c);
            } else {
                  (void)alpha_val;
                  (void)c;
                  return exp_alpha_of_a_scalar;
            }
      };
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, c);
            const auto n_val = n_val_of_the_chunk(s, c);
            //// (Stan's checks: n nonnegative, alpha not NaN; Stan's LOG_ZERO for an alpha of +infinity, or of
            ////  -infinity with a count not 0 in its row)
            every_row_checks = every_row_checks && every_one_of(n_val >= 0.0) && every_one_of(alpha_val == alpha_val);
            an_alpha_of_infinity = an_alpha_of_infinity || any_one_of(alpha_val == stan::math::INFTY);
            if constexpr (alpha_is_a_column && n_is_a_column) {
                  an_alpha_of_minus_infinity_with_a_count
                      = an_alpha_of_minus_infinity_with_a_count
                        || ((alpha_val == stan::math::NEGATIVE_INFTY) && (n_val != 0.0)).any();
            } else {
                  an_alpha_of_minus_infinity_with_a_count
                      = an_alpha_of_minus_infinity_with_a_count
                        || (any_one_of(alpha_val == stan::math::NEGATIVE_INFTY) && any_one_of(n_val != 0.0));
            }
            if (!every_row_checks || an_alpha_of_infinity || an_alpha_of_minus_infinity_with_a_count) continue;
            const auto exp_alpha = exp_alpha_of_the_chunk(alpha_val, c);
            //// (cut SQ1e: stock's sum(n_val * alpha_val) (:73) is int n times double, Stan's ScalarBinaryOpTraits<int,
            ////  double>, which has no packets, so one sequential redux through every chunk: each term in turn into the total)
            // sum_of_n_alpha += sum_of_the_chunk(n_val * alpha_val, c);
            const auto the_n_alpha_terms = n_val * alpha_val;
            if constexpr (std::is_arithmetic<std::decay_t<decltype(the_n_alpha_terms)>>::value) {
                  sum_of_n_alpha += the_n_alpha_terms * static_cast<double>(c);
            } else {
                  for (long i = 0; i < c; i++) sum_of_n_alpha += the_n_alpha_terms.coeff(i);
            }
            if constexpr (alpha_is_a_column) {
                  sum_of_exp_alpha += sum_of_the_chunk(exp_alpha, c);
            }
            if constexpr (include_summand<propto>::value && n_is_a_column) {
                  //// (cut SQ1: stock's sum(lgamma(n + 1)) has no packets, one sequential redux through every chunk; before,
                  ////  sum_of_the_chunk, kept)
                  // sum_of_lgamma += sum_of_the_chunk(
                  //     (n_val + 1.0).unaryExpr([](const double x) { return stan::math::lgamma(x); }), c);
                  add_the_sum_of_the_chunk(sum_of_lgamma, (n_val + 1.0).unaryExpr([](const double x) { return stan::math::lgamma(x); }), c);
            }
            //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
            if constexpr (alpha_has_vars) {
                  if (!(alpha_o.is_a_column && kind_of_the_partials == 3)) {
                        take_the_partials_of_the_chunk(alpha_o, s, c, n_val - exp_alpha);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: n nonnegative, alpha not NaN)
                  const bool row_checks = n_i >= 0 && !std::isnan(alpha_i);
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  if (alpha_i == stan::math::INFTY) {
                        an_alpha_of_infinity = true;
                        continue;
                  }
                  if (alpha_i == stan::math::NEGATIVE_INFTY && n_i != 0) {
                        an_alpha_of_minus_infinity_with_a_count = true;
                        continue;
                  }
                  const double n_dbl = static_cast<double>(n_i);
                  const double exp_alpha_i = alpha_o.is_a_column ? std::exp(alpha_i) : exp_alpha_of_a_scalar;
                  sum_of_n_alpha += n_dbl * alpha_i;
                  //// (a column's own elements; a scalar's exp is added once below, as Stan's sum over size(alpha) is)
                  if (alpha_o.is_a_column) sum_of_exp_alpha += exp_alpha_i;
                  if constexpr (include_summand<propto>::value && n_is_a_column) {
                        sum_of_lgamma += stan::math::lgamma(n_dbl + 1.0);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, n_dbl - exp_alpha_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", n);
            stan::math::check_not_nan(function, "Log rate parameter", stan::math::value_of(alpha));
      }
      if (an_alpha_of_infinity || an_alpha_of_minus_infinity_with_a_count) {
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      if (!alpha_o.is_a_column) sum_of_exp_alpha = exp_alpha_of_a_scalar;
      if constexpr (include_summand<propto>::value && !n_is_a_column) {
            sum_of_lgamma = stan::math::lgamma(static_cast<double>(n_vec[0]) + 1.0);
      }
      //// (Stan's log density, its sums in its order)
      double logp = sum_of_n_alpha;
      if constexpr (include_summand<propto, T_log_rate>::value) {
            logp -= sum_of_exp_alpha * N / static_cast<double>(stan::math::size(alpha));
      }
      if constexpr (include_summand<propto>::value) {
            logp -= sum_of_lgamma * N / static_cast<double>(stan::math::size(n));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of poisson_log_lpmf, as the chunk loop above takes it: n - exp(alpha); the counts read
            ////  where they are, one pointer and one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_column) {
                        return n.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(n);
                  }
            }();
            const auto partials_of_a_chunk = [n_data, n_one](const operand_run_by_chunks* operands,
                                                              const int k,
                                                              const long s,
                                                              const long m,
                                                              double* partials) {

                  (void)k;
                  const operand_run_by_chunks& alpha_r = operands[0];
                  if (m > 0 && alpha_r.is_a_column) {
                        (void)alpha_r.value(s);
                        if (alpha_r.plain_values != nullptr) {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(alpha_r.plain_values + s, m);
                              if (n_data != nullptr) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m)
                                        = Eigen::Map<const Eigen::Array<int, -1, 1>>(n_data + s, m).template cast<double>() - alpha_val.exp();
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m)
                                        = static_cast<double>(n_one) - alpha_val.exp();
                              }
                              return;
                        }
                  }
                  for (long i = s; i < s + m; i++) {
                        const double n_dbl = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        partials[i - s] = n_dbl - std::exp(alpha_r.value(i));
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
