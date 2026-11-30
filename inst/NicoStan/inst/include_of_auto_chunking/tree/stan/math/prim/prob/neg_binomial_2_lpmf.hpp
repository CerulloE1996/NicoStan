#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_LPMF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

// NegBinomial(n|mu, phi)  [mu >= 0; phi > 0;  n >= 0]
template <bool propto, typename T_n, typename T_location, typename T_precision,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_location, T_precision>* = nullptr>
return_type_t<T_location, T_precision> neg_binomial_2_lpmf(
    const T_n& n, const T_location& mu, const T_precision& phi) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_2_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_location, T_precision>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, mu, phi)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(phi)) {
      return ::nico::chunked_functions::neg_binomial_2_lpmf_by_chunks<propto>(n, mu, phi);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_location, T_precision> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_location, T_precision>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("neg_binomial_2_lpmf", std::max(std::max(ncf::elements_of_an_operand(n),
                                                                                      ncf::elements_of_an_operand(mu)),
                                                                             ncf::elements_of_an_operand(phi)));
  }
#endif

  using T_partials_return = partials_return_t<T_n, T_location, T_precision>;
  using std::log;
  using T_n_ref = ref_type_t<T_n>;
  using T_mu_ref = ref_type_t<T_location>;
  using T_phi_ref = ref_type_t<T_precision>;
  static constexpr const char* function = "neg_binomial_2_lpmf";
  check_consistent_sizes(function, "Failures variable", n, "Location parameter",
                         mu, "Precision parameter", phi);

  T_n_ref n_ref = n;
  T_mu_ref mu_ref = mu;
  T_phi_ref phi_ref = phi;

  check_nonnegative(function, "Failures variable", n_ref);
  check_positive_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Precision parameter", phi_ref);

  if (size_zero(n, mu, phi)) {
    return 0.0;
  }
  if (!include_summand<propto, T_location, T_precision>::value) {
    return 0.0;
  }

  T_partials_return logp(0.0);
  auto ops_partials = make_partials_propagator(mu_ref, phi_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_phi_ref> phi_vec(phi_ref);
  size_t size_mu = stan::math::size(mu);
  size_t size_phi = stan::math::size(phi);
  size_t size_mu_phi = max_size(mu, phi);
  size_t size_n_phi = max_size(n, phi);
  size_t size_all = max_size(n, mu, phi);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    const T_partials_return mu_s = mu_vec.val(0);
    const T_partials_return phi_s = phi_vec.val(0);
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool mu_is_vec = is_vector<T_location>::value;
    constexpr bool phi_is_vec = is_vector<T_precision>::value;
    constexpr bool mp_scalar = !mu_is_vec && !phi_is_vec;
    constexpr bool np_scalar = !n_is_vec && !phi_is_vec;
    const auto n_s = !n_is_vec ? n_vec[0] : decltype(n_vec[0])(0);
    const T_partials_return N_d = static_cast<T_partials_return>(size_all);
    const T_partials_return inv_mu_s
        = (!mu_is_vec && !is_constant_all<T_location>::value)
              ? inv(mu_s)
              : T_partials_return(0.0);
    const T_partials_return inv_phi_s
        = !phi_is_vec ? inv(phi_s) : T_partials_return(0.0);
    const T_partials_return log_phi_s
        = !phi_is_vec ? log(phi_s) : T_partials_return(0.0);
    const T_partials_return dig_phi_s
        = (!phi_is_vec && !is_constant_all<T_precision>::value)
              ? digamma(phi_s)
              : T_partials_return(0.0);
    const T_partials_return mp_s = mu_s + phi_s;
    const T_partials_return inv_mp_s
        = mp_scalar ? inv(mp_s) : T_partials_return(0.0);
    const T_partials_return log_mp_s
        = mp_scalar ? log(mp_s) : T_partials_return(0.0);
    const T_partials_return l1p_mp_s
        = mp_scalar ? log1p(mu_s * inv_phi_s) : T_partials_return(0.0);
    const T_partials_return bcl_s
        = (np_scalar && include_summand<propto, T_precision>::value)
              ? binomial_coefficient_log(n_s + phi_s - 1, n_s)
              : T_partials_return(0.0);
    const T_partials_return dig_np_s
        = (np_scalar && !is_constant_all<T_precision>::value)
              ? digamma(n_s + phi_s)
              : T_partials_return(0.0);
    if constexpr (np_scalar && include_summand<propto, T_precision>::value) {
      logp += bcl_s * N_d;
    }
    if constexpr (mp_scalar) {
      logp -= phi_s * l1p_mp_s * N_d;
    }
    T_partials_return sum_n(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dphi(0.0);
    for (size_t i = 0; i < size_all; i++) {
      const auto n_i = n_is_vec ? n_vec[i] : n_s;
      const T_partials_return mu_i = mu_is_vec ? mu_vec.val(i) : mu_s;
      const T_partials_return phi_i = phi_is_vec ? phi_vec.val(i) : phi_s;
      const T_partials_return mp_i = mp_scalar ? mp_s : (mu_i + phi_i);
      T_partials_return inv_mu_mp_i(0.0);
      T_partials_return inv_mp_i;
      if constexpr (mu_is_vec && !is_constant_all<T_location>::value) {
        inv_mu_mp_i = inv(mu_i * mp_i);
        inv_mp_i = mu_i * inv_mu_mp_i;
      } else {
        inv_mp_i = mp_scalar ? inv_mp_s : inv(mp_i);
      }
      const T_partials_return log_mp_i = mp_scalar ? log_mp_s : log(mp_i);
      const T_partials_return l1p_mp_i
          = mp_scalar ? l1p_mp_s
                      : log1p(!phi_is_vec ? (mu_i * inv_phi_s)
                                          : (mu_i / phi_i));
      const T_partials_return n_plus_phi_i = n_i + phi_i;
      if constexpr (include_summand<propto, T_precision>::value && !np_scalar) {
        logp += binomial_coefficient_log(n_plus_phi_i - 1, n_i);
      }
      if constexpr (mp_scalar) {
        sum_n += n_i;
      } else {
        if constexpr (include_summand<propto, T_location>::value) {
          logp += multiply_log(n_i, mu_i);
        }
        logp += -phi_i * l1p_mp_i - n_i * log_mp_i;
      }
      if constexpr (!is_constant_all<T_location>::value) {
        if constexpr (mu_is_vec) {
          partials<0>(ops_partials)[i] += phi_i * (n_i - mu_i) * inv_mu_mp_i;
        } else if constexpr (!mp_scalar) {
          sum_dmu += n_i * inv_mu_s - n_plus_phi_i * inv_mp_i;
        }
      }
      if constexpr (!is_constant_all<T_precision>::value) {
        const T_partials_return log_phi_i
            = phi_is_vec ? log(phi_i) : log_phi_s;
        T_partials_return log_term;
        if (mu_i < phi_i) {
          log_term = log1p(-mu_i * inv_mp_i);
        } else {
          log_term = log_phi_i - log_mp_i;
        }
        const T_partials_return dig_np_i
            = np_scalar ? dig_np_s : digamma(n_plus_phi_i);
        const T_partials_return dphi_i
            = (mu_i - n_i) * inv_mp_i + log_term + dig_np_i;
        if constexpr (phi_is_vec) {
          partials<1>(ops_partials)[i] += dphi_i - digamma(phi_i);
        } else {
          sum_dphi += dphi_i;
        }
      }
    }
    if constexpr (mp_scalar) {
      if constexpr (include_summand<propto, T_location>::value) {
        logp += multiply_log(sum_n, mu_s);
      }
      logp -= sum_n * log_mp_s;
      if constexpr (!is_constant_all<T_location>::value) {
        partials<0>(ops_partials)[0]
            += sum_n * inv_mu_s - (sum_n + N_d * phi_s) * inv_mp_s;
      }
    } else if constexpr (!is_constant_all<T_location>::value && !mu_is_vec) {
      partials<0>(ops_partials)[0] += sum_dmu;
    }
    if constexpr (!is_constant_all<T_precision>::value && !phi_is_vec) {
      partials<1>(ops_partials)[0] += sum_dphi - N_d * dig_phi_s;
    }
    return ops_partials.build(logp);
  }
#endif

  VectorBuilder<true, T_partials_return, T_location> mu_val(size_mu);
  for (size_t i = 0; i < size_mu; ++i) {
    mu_val[i] = mu_vec.val(i);
  }

  VectorBuilder<true, T_partials_return, T_precision> phi_val(size_phi);
  VectorBuilder<true, T_partials_return, T_precision> log_phi(size_phi);
  for (size_t i = 0; i < size_phi; ++i) {
    phi_val[i] = phi_vec.val(i);
    log_phi[i] = log(phi_val[i]);
  }

  VectorBuilder<true, T_partials_return, T_location, T_precision> mu_plus_phi(
      size_mu_phi);
  VectorBuilder<true, T_partials_return, T_location, T_precision>
      log_mu_plus_phi(size_mu_phi);
  for (size_t i = 0; i < size_mu_phi; ++i) {
    mu_plus_phi[i] = mu_val[i] + phi_val[i];
    log_mu_plus_phi[i] = log(mu_plus_phi[i]);
  }

  VectorBuilder<true, T_partials_return, T_n, T_precision> n_plus_phi(
      size_n_phi);
  for (size_t i = 0; i < size_n_phi; ++i) {
    n_plus_phi[i] = n_vec[i] + phi_val[i];
  }

  for (size_t i = 0; i < size_all; i++) {
    if (include_summand<propto, T_precision>::value) {
      logp += binomial_coefficient_log(n_plus_phi[i] - 1, n_vec[i]);
    }
    if (include_summand<propto, T_location>::value) {
      logp += multiply_log(n_vec[i], mu_val[i]);
    }
    logp += -phi_val[i] * (log1p(mu_val[i] / phi_val[i]))
            - n_vec[i] * log_mu_plus_phi[i];

    if (!is_constant_all<T_location>::value) {
      partials<0>(ops_partials)[i]
          += n_vec[i] / mu_val[i] - (n_vec[i] + phi_val[i]) / mu_plus_phi[i];
    }
    if (!is_constant_all<T_precision>::value) {
      T_partials_return log_term;
      if (mu_val[i] < phi_val[i]) {
        log_term = log1p(-mu_val[i] / mu_plus_phi[i]);
      } else {
        log_term = log_phi[i] - log_mu_plus_phi[i];
      }
      partials<1>(ops_partials)[i] += (mu_val[i] - n_vec[i]) / mu_plus_phi[i]
                                      + log_term - digamma(phi_val[i])
                                      + digamma(n_plus_phi[i]);
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(mu), decltype(phi)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_lpmf>(n, mu, phi)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_lpmf, propto>(
          [](const auto&... nico_a) { return neg_binomial_2_lpmf<propto>(nico_a...); }, n, mu, phi);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(mu), decltype(phi)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_2_lpmf<propto>(nico_a...); }(n, mu, phi));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_location, typename T_precision>
inline return_type_t<T_location, T_precision> neg_binomial_2_lpmf(
    const T_n& n, const T_location& mu, const T_precision& phi) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_location, T_precision>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, mu, phi)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(phi)) {
      return ::nico::chunked_functions::neg_binomial_2_lpmf_by_chunks<false>(n, mu, phi);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_location, T_precision> {
#endif

  return neg_binomial_2_lpmf<false>(n, mu, phi);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(mu), decltype(phi)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_lpmf>(n, mu, phi)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_lpmf, false>(
          [](const auto&... nico_a) { return neg_binomial_2_lpmf(nico_a...); }, n, mu, phi);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(mu), decltype(phi)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_2_lpmf(nico_a...); }(n, mu, phi));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
