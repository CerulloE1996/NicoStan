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

template <bool propto, typename T_n, typename T_prob>
stan::return_type_t<T_prob> bernoulli_logit_lpmf_by_chunks(const T_n& n,
                                                           const T_prob& theta) {

      using stan::math::exp;
      using stan::math::include_summand;
      using stan::math::log1p;
      static constexpr const char* function = "bernoulli_logit_lpmf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Probability parameter", theta);
      const long R = static_cast<long>(stan::math::max_size(n, theta));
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
      //// (Stan's select(c, a, b) on a chunk: an Eigen select of the chunk's test; when every operand is a number (a
      ////  case the gate compiles but never runs, its one row being no more than min(50, chunk_size)) the test is one
      ////  bool and the select of two numbers)
      const auto select_of = [](const auto& c, const auto& a, const auto& b) {
            if constexpr (std::is_same<std::decay_t<decltype(c)>, bool>::value) {
                  return c ? static_cast<double>(a) : static_cast<double>(b);
            } else {
                  return c.select(a, b);
            }
      };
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
            // logp += sum_of_the_chunk(
            //     select_of(ntheta > cutoff, -exp_m_ntheta,
            //               select_of(ntheta < -cutoff, ntheta, -log1p_of(exp_m_ntheta))), m);
            add_the_sum_of_the_chunk(logp,
                                     select_of(ntheta > cutoff, -exp_m_ntheta,
                                               select_of(ntheta < -cutoff, ntheta, -log1p_of(exp_m_ntheta))), m);
            //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
            if (theta_has_vars && !(theta_o.is_a_column && kind_of_the_partials == 3)) {
                  take_the_partials_of_the_chunk(
                      theta_o, s, m,
                      select_of(ntheta > cutoff, -exp_m_ntheta,
                                select_of(ntheta >= -cutoff, signs * exp_m_ntheta / (exp_m_ntheta + 1.0), signs)));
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
