#ifndef STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_CDF_HPP
#define STAN_MATH_PRIM_PROB_NEG_BINOMIAL_2_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_dda.hpp>
#include <stan/math/prim/fun/inc_beta_ddz.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <limits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_n, typename T_location, typename T_precision>
return_type_t<T_location, T_precision> neg_binomial_2_cdf(
    const T_n& n, const T_location& mu, const T_precision& phi) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/neg_binomial_2_cdf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_location, T_precision>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, mu, phi)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(phi)) {
      return ::nico::chunked_functions::neg_binomial_2_cdf_by_chunks(n, mu, phi);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_location, T_precision> {
#endif

  using T_partials_return = partials_return_t<T_n, T_location, T_precision>;
  using T_n_ref = ref_type_t<T_n>;
  using T_mu_ref = ref_type_t<T_location>;
  using T_phi_ref = ref_type_t<T_precision>;
  static constexpr const char* function = "neg_binomial_2_cdf";
  check_consistent_sizes(function, "Random variable", n, "Location parameter",
                         mu, "Precision Parameter", phi);

  T_n_ref n_ref = n;
  T_mu_ref mu_ref = mu;
  T_phi_ref phi_ref = phi;

  check_positive_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Precision parameter", phi_ref);
  check_not_nan(function, "Random variable", n_ref);

  if (size_zero(n, mu, phi)) {
    return 1.0;
  }

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(mu_ref, phi_ref);

  scalar_seq_view<T_n_ref> n_vec(n_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_phi_ref> phi_vec(phi_ref);
  size_t size_phi = stan::math::size(phi);
  size_t size_n_phi = max_size(n, phi);
  size_t max_size_seq_view = max_size(n, mu, phi);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(n); i++) {
    if (n_vec.val(i) < 0) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool mu_is_vec = is_vector<T_location>::value;
    constexpr bool phi_is_vec = is_vector<T_precision>::value;
    constexpr bool mp_scalar = !mu_is_vec && !phi_is_vec;
    constexpr bool np_scalar = !n_is_vec && !phi_is_vec;
    const T_partials_return mu_s = !mu_is_vec ? mu_vec.val(0) : 0.0;
    const T_partials_return phi_s = !phi_is_vec ? phi_vec.val(0) : 0.0;
    const T_partials_return inv_mp_s = mp_scalar ? inv(mu_s + phi_s) : 0.0;
    const T_partials_return p_s = mp_scalar ? (phi_s * inv_mp_s) : 0.0;
    const T_partials_return d_s = mp_scalar ? square(inv_mp_s) : 0.0;
    const T_partials_return digamma_phi_s
        = (!is_constant_all<T_precision>::value && !phi_is_vec) ? digamma(phi_s)
                                                                : 0.0;
    const T_partials_return digamma_sum_s
        = (!is_constant_all<T_precision>::value && np_scalar)
              ? digamma(n_vec.val(0) + phi_s + 1)
              : 0.0;
    T_partials_return sum_dmu(0.0), sum_dphi(0.0);
    for (size_t i = 0; i < max_size_seq_view; i++) {
      if (n_vec.val(i) == std::numeric_limits<int>::max()) {
        if constexpr (!is_constant_all<T_location>::value && !mu_is_vec) {
          partials<0>(ops_partials)[0] += sum_dmu;
        }
        if constexpr (!is_constant_all<T_precision>::value && !phi_is_vec) {
          partials<1>(ops_partials)[0] += sum_dphi;
        }
        return ops_partials.build(1.0);
      }
      const T_partials_return n_dbl_p1 = n_vec.val(i) + 1;
      const T_partials_return mu_dbl = mu_is_vec ? mu_vec.val(i) : mu_s;
      const T_partials_return phi_dbl = phi_is_vec ? phi_vec.val(i) : phi_s;
      const T_partials_return inv_mu_plus_phi
          = mp_scalar ? inv_mp_s : inv(mu_dbl + phi_dbl);
      const T_partials_return p_dbl
          = mp_scalar ? p_s : (phi_dbl * inv_mu_plus_phi);
      const T_partials_return d_dbl
          = mp_scalar ? d_s : square(inv_mu_plus_phi);
      const T_partials_return P_i = inc_beta(phi_dbl, n_dbl_p1, p_dbl);
      P *= P_i;
      if constexpr (!is_constant_all<T_location, T_precision>::value) {
        const T_partials_return inv_Pi = inv(P_i);
        const T_partials_return inc_beta_ddz_i
            = inc_beta_ddz(phi_dbl, n_dbl_p1, p_dbl) * d_dbl * inv_Pi;
        if constexpr (!is_constant_all<T_location>::value) {
          const T_partials_return dmu = -inc_beta_ddz_i * phi_dbl;
          if constexpr (mu_is_vec) partials<0>(ops_partials)[i] += dmu;
          else sum_dmu += dmu;
        }
        if constexpr (!is_constant_all<T_precision>::value) {
          const T_partials_return digamma_phi_i
              = phi_is_vec ? digamma(phi_dbl) : digamma_phi_s;
          const T_partials_return digamma_sum_i
              = !np_scalar ? digamma(n_dbl_p1 + phi_dbl) : digamma_sum_s;
          const T_partials_return dphi
              = inc_beta_dda(phi_dbl, n_dbl_p1, p_dbl, digamma_phi_i,
                             digamma_sum_i)
                    * inv_Pi
                + inc_beta_ddz_i * mu_dbl;
          if constexpr (phi_is_vec) partials<1>(ops_partials)[i] += dphi;
          else sum_dphi += dphi;
        }
      }
    }
    if constexpr (!is_constant_all<T_location>::value) {
      if constexpr (mu_is_vec) {
        for (size_t i = 0; i < stan::math::size(mu); i++)
          partials<0>(ops_partials)[i] *= P;
      } else {
        partials<0>(ops_partials)[0] += sum_dmu * P;
      }
    }
    if constexpr (!is_constant_all<T_precision>::value) {
      if constexpr (phi_is_vec) {
        for (size_t i = 0; i < size_phi; i++)
          partials<1>(ops_partials)[i] *= P;
      } else {
        partials<1>(ops_partials)[0] += sum_dphi * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_precision>::value, T_partials_return,
                T_precision>
      digamma_phi_vec(size_phi);
  VectorBuilder<!is_constant_all<T_precision>::value, T_partials_return, T_n,
                T_precision>
      digamma_sum_vec(size_n_phi);

  if (!is_constant_all<T_precision>::value) {
    for (size_t i = 0; i < size_phi; i++) {
      digamma_phi_vec[i] = digamma(phi_vec.val(i));
    }
    for (size_t i = 0; i < size_n_phi; i++) {
      const T_partials_return n_dbl = n_vec.val(i);
      const T_partials_return phi_dbl = phi_vec.val(i);
      digamma_sum_vec[i] = digamma(n_dbl + phi_dbl + 1);
    }
  }

  for (size_t i = 0; i < max_size_seq_view; i++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (n_vec.val(i) == std::numeric_limits<int>::max()) {
      return ops_partials.build(1.0);
    }

    const T_partials_return n_dbl_p1 = n_vec.val(i) + 1;
    const T_partials_return mu_dbl = mu_vec.val(i);
    const T_partials_return phi_dbl = phi_vec.val(i);
    const T_partials_return inv_mu_plus_phi = inv(mu_dbl + phi_dbl);
    const T_partials_return p_dbl = phi_dbl * inv_mu_plus_phi;
    const T_partials_return d_dbl = square(inv_mu_plus_phi);
    const T_partials_return P_i = inc_beta(phi_dbl, n_dbl_p1, p_dbl);
    const T_partials_return inc_beta_ddz_i
        = is_constant_all<T_location, T_precision>::value
              ? 0
              : inc_beta_ddz(phi_dbl, n_dbl_p1, p_dbl) * d_dbl / P_i;

    P *= P_i;

    if (!is_constant_all<T_location>::value) {
      partials<0>(ops_partials)[i] -= inc_beta_ddz_i * phi_dbl;
    }

    if (!is_constant_all<T_precision>::value) {
      partials<1>(ops_partials)[i]
          += inc_beta_dda(phi_dbl, n_dbl_p1, p_dbl, digamma_phi_vec[i],
                          digamma_sum_vec[i])
                 / P_i
             + inc_beta_ddz_i * mu_dbl;
    }
  }

  if (!is_constant_all<T_location>::value) {
    for (size_t i = 0; i < stan::math::size(mu); ++i) {
      partials<0>(ops_partials)[i] *= P;
    }
  }

  if (!is_constant_all<T_precision>::value) {
    for (size_t i = 0; i < size_phi; ++i) {
      partials<1>(ops_partials)[i] *= P;
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(mu), decltype(phi)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_cdf>(n, mu, phi)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_neg_binomial_2_cdf, false>(
          [](const auto&... nico_a) { return neg_binomial_2_cdf(nico_a...); }, n, mu, phi);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(mu), decltype(phi)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return neg_binomial_2_cdf(nico_a...); }(n, mu, phi));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_n, T_location, T_precision>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("neg_binomial_2_cdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(n), ::nico::chunked_functions::elements_of_an_operand(mu)), ::nico::chunked_functions::elements_of_an_operand(phi)));
      }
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
