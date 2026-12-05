#pragma once
//// bernoulli_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/bernoulli_lpmf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer
//// data n is read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD5: streaming vari node for bernoulli_lpmf(n, theta_held) over a pure-numbers held theta DAG,
////  Task 20b: 5 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_bernoulli_lpmf final : public stan::math::vari {

public:
      const long theta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_bernoulli_lpmf(const double value,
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
            const double seed = adj_;
            stream_pure_numbers_held_reverse(theta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_v(vals, m);
                                                   if (n_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<int, -1, 1>> n_v(n_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * ((n_v == 1).select(theta_v, theta_v - 1.0)).inverse();
                                                   } else if (n_scalar_ == 1) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * theta_v.inverse();
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (theta_v - 1.0).inverse();
                                                   }
                                             });

      }

};

template <bool propto, typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_lpmf_by_chunks(const T_n& n,
                                                     const T_prob& theta) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::log;
      using stan::math::log1m;
      static constexpr const char* function = "bernoulli_lpmf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      //// (cut SD5: Task 20b O(chunk_size) streaming path for bernoulli_lpmf(n, theta_held))
      if constexpr (!stan::is_constant_all<T_prob>::value && !stan::is_stan_scalar<std::decay_t<T_prob>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd5_n_is_scalar = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd5_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(theta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd5_n_is_scalar) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd5_n_is_scalar) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_theta = false;
                  double first_bad_theta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_v(vals, m);
                                                             const bool theta_ok = ((theta_v >= 0.0) && (theta_v <= 1.0)).all();
                                                             if ((theta_ok == false) && (has_bad_theta == false)) {
                                                                   for (long k = 0L; k < m; k += 1L) {
                                                                         if ((vals[k] >= 0.0 && vals[k] <= 1.0) == false) {
                                                                               has_bad_theta = true;
                                                                               first_bad_theta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool n_ok = true;
                                                             if constexpr (sd5_n_is_scalar) {
                                                                   n_ok = (n_sc >= 0) && (n_sc <= 1);
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<int, -1, 1>> n_v(n_ptr + b, m);
                                                                   n_ok = ((n_v >= 0) && (n_v <= 1)).all();
                                                             }
                                                             if ((theta_ok == false) || (n_ok == false)) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (every_row_checks == false) return;
                                                             if constexpr (sd5_n_is_scalar) {
                                                                   if (n_sc == 1) {
                                                                         logp += theta_v.log().sum();
                                                                   } else {
                                                                         logp += log1p_of(-theta_v).sum();
                                                                   }
                                                             } else {
                                                                   for (long k = 0L; k < m; k += 1L) {
                                                                         logp += (n_ptr[b + k] == 1) ? std::log(vals[k]) : stan::math::log1m(vals[k]);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              stan::math::check_bounded(function, "n", n, 0, 1);
                              if (has_bad_theta) {
                                    stan::math::check_bounded(function, "Probability parameter", first_bad_theta, 0.0, 1.0);
                              }
                        }
                        if constexpr (!include_summand<propto, T_prob>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_bernoulli_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc));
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
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      //// (Stan's two ways: a theta of size 1 sums n over the rows; a column of theta takes each row's own term)
      //// (stock's body is a loop of one element at a time (scalar_seq_view, its branch on n_int): the element loop is
      ////  kept, as stock runs it; a theta of size 1 is told apart once, at compile time, and its log and log1m worked
      ////  out once after the chunks, as stock does)
      constexpr bool theta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      double logp = 0.0;
      size_t sum = 0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_int = n_at(i);
                  const double theta_dbl = theta_o.value(i);
                  //// (Stan's checks: n in [0, 1]; theta in [0, 1]; a row out of bounds takes no maths)
                  if (!(n_int >= 0 && n_int <= 1 && theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                        every_row_checks = false;
                        continue;
                  }
                  // if (!theta_o.is_a_column) {
                  if constexpr (theta_is_a_scalar) {
                        sum += n_int;
                  } else {
                        if (n_int == 1) {
                              logp += log(theta_dbl);
                        } else {
                              logp += log1m(theta_dbl);
                        }
                        //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
                        if (theta_has_vars && kind_of_the_partials != 3) {
                              if (n_int == 1) {
                                    theta_o.take_the_partial(i, inv(theta_dbl));
                              } else {
                                    theta_o.take_the_partial(i, inv(theta_dbl - 1));
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "n", n, 0, 1);
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if constexpr (!include_summand<propto, T_prob>::value) {
            return 0.0;
      }
      if (!theta_o.is_a_column) {
            //// (Stan's theta of size 1: avoid nans when sum == N or sum == 0)
            const size_t N = static_cast<size_t>(R);
            const double theta_dbl = theta_o.number;
            if (sum == N) {
                  logp += N * log(theta_dbl);
                  if constexpr (theta_has_vars) theta_o.take_the_partial(0, N / theta_dbl);
            } else if (sum == 0) {
                  logp += N * log1m(theta_dbl);
                  if constexpr (theta_has_vars) theta_o.take_the_partial(0, N / (theta_dbl - 1));
            } else {
                  const double log_theta = log(theta_dbl);
                  const double log1m_theta = log1m(theta_dbl);
                  logp += sum * log_theta;
                  logp += (N - sum) * log1m_theta;
                  if constexpr (theta_has_vars) {
                        theta_o.take_the_partial(0, sum * inv(theta_dbl));
                        theta_o.take_the_partial(0, (N - sum) * inv(theta_dbl - 1));
                  }
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partial of bernoulli_lpmf, as the element loop above takes it: inv(theta) for n = 1, inv(theta -
            ////  1) for n = 0; n read where it is, one pointer and one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                        return n;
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
                  if (m > 0L && theta_r.is_a_column) {
                        (void)theta_r.value(s);
                        if (theta_r.plain_values != nullptr) {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> theta_v(theta_r.plain_values + s, m);
                              if (n_data != nullptr) {
                                    const Eigen::Map<const Eigen::Array<int, -1, 1>> n_v(n_data + s, m);
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m)
                                        = ((n_v == 1).select(theta_v, theta_v - 1.0)).inverse();
                              } else if (n_one == 1) {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m) = theta_v.inverse();
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>>(partials, m) = (theta_v - 1.0).inverse();
                              }
                              return;
                        }
                  }
                  for (long i = s; i < s + m; i += 1L) {
                        const int n_int = n_data != nullptr ? n_data[i] : n_one;
                        const double theta_dbl = theta_r.value(i);
                        partials[i - s] = n_int == 1 ? stan::math::inv(theta_dbl) : stan::math::inv(theta_dbl - 1);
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
