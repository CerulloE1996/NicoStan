#pragma once
//// bernoulli_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/bernoulli_lcdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once. A sum over the rows: the forward runs the value and each row's partial chunk by chunk;
//// the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data n is read in place,
//// never stored. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_lcdf_by_chunks(const T_n& n,
                                                     const T_prob& theta) {

      using stan::math::exp;
      using stan::math::log1m;
      static constexpr const char* function = "bernoulli_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_prob>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below (kind 3),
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
      //// (chunk by chunk: Stan's check, theta in [0, 1]; Stan's any(n < 0); the value, the sum of
      ////  select(n == 0, log1m_theta, 0) with log1m_theta = select(theta == 1, 0, log1m(theta)); and the partials,
      ////  select(n == 0, -exp(-log1m_theta), 0))
      double value = 0.0;
      bool every_row_checks = true;
      bool an_n_below_0 = false;
      //// (Stan's own Eigen body of bernoulli_lcdf on each chunk, term for term: log1m_theta = select(theta == 1, 0,
      ////  log1m(theta)) (its value log1p(-theta), not throwing before Stan's check does), held in the one workspace of
      ////  the chunks, taken once and reused for every chunk; the partials select(n == 0, -exp(-log1m_theta), 0); the
      ////  value the sum of select(n == 0, log1m_theta, 0). The chunk's n is mapped where it is (integer data, nothing
      ////  stored); a theta of size 1 has its log1m_theta worked out once, before the chunks, as stock works it out
      ////  once, and its select(n == 0, x, 0) summed over a chunk is x times the count of the chunk's n of 0)
      constexpr bool theta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prob>>::value;
      constexpr bool n_is_an_int = std::is_integral<std::decay_t<T_n>>::value;
      const double log1m_theta_of_a_scalar
          = theta_is_a_scalar ? ((theta_o.number == 1.0) ? 0.0 : std::log1p(-theta_o.number)) : 0.0;
      workspace_of_a_chunk w_log1m_theta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(theta_o, theta, s, m);
            const auto theta_val = values_of_the_chunk(theta_o, theta, s, m);
            //// (Stan's check: theta in [0, 1] (not NaN))
            every_row_checks = every_row_checks && every_one_of((theta_val >= 0.0) && (theta_val <= 1.0));
            if constexpr (n_is_an_int) {
                  //// (Stan's any(n < 0) of one count)
                  an_n_below_0 = an_n_below_0 || n < 0;
                  if constexpr (theta_is_a_scalar) {
                        const double rows_with_n_of_0 = (n == 0) ? static_cast<double>(m) : 0.0;
                        if constexpr (theta_has_vars) {
                              theta_o.take_the_partial(0, -std::exp(-log1m_theta_of_a_scalar) * rows_with_n_of_0);
                        }
                        value += log1m_theta_of_a_scalar * rows_with_n_of_0;
                  } else {
                        const auto log1m_theta
                            = w_log1m_theta.hold((theta_val == 1.0).select(0.0, log1p_of(-theta_val)), m);
                        if (n == 0) {
                              if constexpr (theta_has_vars) {
                                    take_the_partials_of_the_chunk(theta_o, s, m, -exp_of(-log1m_theta));
                              }
                              value += log1m_theta.sum();
                        } else {
                              if constexpr (theta_has_vars) {
                                    take_the_partials_of_the_chunk(theta_o, s, m, 0.0);
                              }
                        }
                  }
            } else {
                  //// (the chunk's n, mapped where it is; Stan's any(n < 0))
                  const Eigen::Map<const Eigen::Array<int, -1, 1>> n_arr(n.data() + s, m);
                  an_n_below_0 = an_n_below_0 || (n_arr < 0).any();
                  if constexpr (theta_is_a_scalar) {
                        const double rows_with_n_of_0 = static_cast<double>((n_arr == 0).count());
                        if constexpr (theta_has_vars) {
                              theta_o.take_the_partial(0, -std::exp(-log1m_theta_of_a_scalar) * rows_with_n_of_0);
                        }
                        value += log1m_theta_of_a_scalar * rows_with_n_of_0;
                  } else {
                        const auto log1m_theta
                            = w_log1m_theta.hold((theta_val == 1.0).select(0.0, log1p_of(-theta_val)), m);
                        if constexpr (theta_has_vars) {
                              take_the_partials_of_the_chunk(theta_o, s, m,
                                                             (n_arr == 0).select(-exp_of(-log1m_theta), 0.0));
                        }
                        //// (cut SQ1c: Stan's select(n_arr == 0, log1m_theta, 0.0) is evaluated, a plain array (prim/fun/select.hpp),
                        ////  so its sum is Eigen's packet sum: the select into log1m_theta's own piece, in place, then .sum())
                        // value += (n_arr == 0).select(log1m_theta, 0.0).sum();
                        value += w_log1m_theta.hold((n_arr == 0).select(log1m_theta, 0.0), m).sum();
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + m; i++) {
                  const int n_int = n_at(i);
                  const double theta_dbl = theta_o.value(i);
                  if (!(theta_dbl >= 0.0 && theta_dbl <= 1.0)) {
                        every_row_checks = false;
                        continue;
                  }
                  if (n_int < 0) an_n_below_0 = true;
                  if (n_int == 0) {
                        const double log1m_theta = (theta_dbl == 1) ? 0.0 : log1m(theta_dbl);
                        value += log1m_theta;
                        if constexpr (theta_has_vars) theta_o.take_the_partial(i, -exp(-log1m_theta));
                  } else {
                        if constexpr (theta_has_vars) theta_o.take_the_partial(i, 0.0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's message)
            stan::math::check_bounded(function, "Probability parameter", stan::math::value_of(theta), 0.0, 1.0);
      }
      if (an_n_below_0) {
            //// (Stan's explicit return for extreme values: negative infinity, its gradients treated as zero)
            return stan::math::var(stan::math::NEGATIVE_INFTY);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of bernoulli_lcdf, its own Eigen lines as the chunk body above runs them:
            ////  log1m_theta = select(theta == 1, 0, log1m(theta)), then select(n == 0, -exp(-log1m_theta), 0); theta's
            ////  values read into the room of the chunk and the two lines run there in place; n read where it is, one
            ////  pointer and one number captured, nothing else)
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
                  for (long i = s; i < s + m; i++) partials[i - s] = theta_r.value(i);
                  Eigen::Map<Eigen::Array<double, -1, 1>> q(partials, m);
                  q = (q == 1.0).select(0.0, log1p_of(-q));
                  if (n_data != nullptr) {
                        const Eigen::Map<const Eigen::Array<int, -1, 1>> n_arr(n_data + s, m);
                        q = (n_arr == 0).select(-exp_of(-q), 0.0);
                  } else if (n_one == 0) {
                        q = -exp_of(-q);
                  } else {
                        q.setZero();
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<1, decltype(partials_of_a_chunk)>(value,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<1>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
