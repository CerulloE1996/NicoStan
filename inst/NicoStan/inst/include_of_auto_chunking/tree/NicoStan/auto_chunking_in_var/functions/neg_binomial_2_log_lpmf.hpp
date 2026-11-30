#pragma once
//// neg_binomial_2_log_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_log_lpmf.hpp, term for term and in its order
//// (log_phi, exp(eta), 1 / (phi / exp(eta) + 1), log1p_exp(eta - log_phi), n + phi; binomial_coefficient_log(n + phi
//// - 1, n), n eta, -phi log1p_exp(eta - log_phi) - n (log_phi + log1p_exp(eta - log_phi)); the partials of eta and
//// phi), written into the store of the evaluation made once instead of the VectorBuilders Stan makes. The counts n
//// are read in place as data. The forward runs the value and each row's partials chunk by chunk (the calculator's
//// chunk length); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_n, typename T_log_location, typename T_precision>
stan::return_type_t<T_log_location, T_precision> neg_binomial_2_log_lpmf_by_chunks(const T_n& n,
                                                                                   const T_log_location& eta,
                                                                                   const T_precision& phi) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_2_log_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Log location parameter", eta,
                                         "Precision parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, eta, phi));
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_location>() + bytes_of_a_row_of<T_precision>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
      constexpr long bytes_of_a_row
          = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_location>() + bytes_of_a_row_of<T_precision>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                             && !stan::is_constant_all<T_log_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value
                               && !stan::is_constant_all<T_precision>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                             && stan::is_constant_all<T_log_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value
                               && stan::is_constant_all<T_precision>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (the counts, read in place; operands 0, 1: eta, phi)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(eta, R, kind_of_the_partials), operand_of(phi, R, kind_of_the_partials)};
      operand_run_by_chunks& eta_o = o[0];
      operand_run_by_chunks& phi_o = o[1];
      constexpr bool eta_has_vars = !stan::is_constant_all<T_log_location>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      double logp = 0.0;
      bool every_row_checks = true;
      //// (Stan's VectorBuilders log_phi (as long as phi), exp_eta (as long as eta), exp_eta_over_exp_eta_phi and
      ////  log1p_exp_eta_m_logphi (as long as the longer of eta and phi): a scalar operand's terms are worked out once,
      ////  here, before the chunks, as stock does; a column's stay one a row. n_plus_phi and digamma(phi) stay one a row,
      ////  as stock works them out for every row)
      constexpr bool eta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_log_location>>::value;
      constexpr bool phi_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_precision>>::value;
      const double log_phi_of_a_scalar = phi_is_a_scalar ? std::log(phi_o.number) : 0.0;
      const double exp_eta_of_a_scalar = eta_is_a_scalar ? std::exp(eta_o.number) : 0.0;
      const double exp_eta_over_exp_eta_phi_of_two_scalars
          = (eta_is_a_scalar && phi_is_a_scalar) ? stan::math::inv(phi_o.number / exp_eta_of_a_scalar + 1) : 0.0;
      const double log1p_exp_eta_m_logphi_of_two_scalars
          = (eta_is_a_scalar && phi_is_a_scalar) ? stan::math::log1p_exp(eta_o.number - log_phi_of_a_scalar) : 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(eta_o, eta, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double eta_val = eta_o.value(i);
                  const double phi_val = phi_o.value(i);
                  //// (Stan's checks: n nonnegative, eta finite, phi positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(eta_val) && std::isfinite(phi_val)
                      && phi_val > 0;
                  // const double log_phi = std::log(phi_val);
                  // const double exp_eta = std::exp(eta_val);
                  // const double exp_eta_over_exp_eta_phi = stan::math::inv(phi_val / exp_eta + 1);
                  // const double log1p_exp_eta_m_logphi = stan::math::log1p_exp(eta_val - log_phi);
                  const double log_phi = phi_is_a_scalar ? log_phi_of_a_scalar : std::log(phi_val);
                  const double exp_eta = eta_is_a_scalar ? exp_eta_of_a_scalar : std::exp(eta_val);
                  const double exp_eta_over_exp_eta_phi = (eta_is_a_scalar && phi_is_a_scalar)
                                                              ? exp_eta_over_exp_eta_phi_of_two_scalars
                                                              : stan::math::inv(phi_val / exp_eta + 1);
                  const double log1p_exp_eta_m_logphi = (eta_is_a_scalar && phi_is_a_scalar)
                                                            ? log1p_exp_eta_m_logphi_of_two_scalars
                                                            : stan::math::log1p_exp(eta_val - log_phi);
                  const double n_plus_phi = n_i + phi_val;
                  if constexpr (include_summand<propto, T_precision>::value) {
                        logp += stan::math::binomial_coefficient_log(n_plus_phi - 1, n_i);
                  }
                  if constexpr (include_summand<propto, T_log_location>::value) {
                        logp += n_i * eta_val;
                  }
                  logp += -phi_val * log1p_exp_eta_m_logphi - n_i * (log_phi + log1p_exp_eta_m_logphi);
                  //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
                  if (eta_has_vars && !(eta_o.is_a_column && kind_of_the_partials == 3)) {
                        eta_o.take_the_partial(i, n_i - n_plus_phi * exp_eta_over_exp_eta_phi);
                  }
                  if (phi_has_vars && !(phi_o.is_a_column && kind_of_the_partials == 3)) {
                        phi_o.take_the_partial(i, exp_eta_over_exp_eta_phi - n_i / (exp_eta + phi_val)
                                                      - log1p_exp_eta_m_logphi
                                                      - (stan::math::digamma(phi_val)
                                                         - stan::math::digamma(n_plus_phi)));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_finite(function, "Log location parameter", stan::math::value_of(eta));
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(phi));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_2_log_lpmf, as the element loop above takes them: d/deta = n - (n +
            ////  phi) exp_eta_over_exp_eta_phi, d/dphi = exp_eta_over_exp_eta_phi - n / (exp_eta + phi) -
            ////  log1p_exp_eta_m_logphi - (digamma(phi) - digamma(n + phi)); the counts read where they are, one pointer and
            ////  one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_n>>::value) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_n>>::value) {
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

                  const operand_run_by_chunks& eta_r = operands[0];
                  const operand_run_by_chunks& phi_r = operands[1];
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double eta_val = eta_r.value(i);
                        const double phi_val = phi_r.value(i);
                        const double exp_eta = std::exp(eta_val);
                        const double exp_eta_over_exp_eta_phi = stan::math::inv(phi_val / exp_eta + 1);
                        const double n_plus_phi = n_i + phi_val;
                        if (k == 0) {
                              partials[i - s] = n_i - n_plus_phi * exp_eta_over_exp_eta_phi;
                        } else {
                              const double log1p_exp_eta_m_logphi = stan::math::log1p_exp(eta_val - std::log(phi_val));
                              partials[i - s] = exp_eta_over_exp_eta_phi - n_i / (exp_eta + phi_val) - log1p_exp_eta_m_logphi
                                                - (stan::math::digamma(phi_val) - stan::math::digamma(n_plus_phi));
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
