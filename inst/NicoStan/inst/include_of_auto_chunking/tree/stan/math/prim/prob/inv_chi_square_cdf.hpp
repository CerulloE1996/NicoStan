#ifndef STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_CDF_HPP
#define STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_chi_square_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the inverse chi square cumulative distribution function for the
 * given variate and degrees of freedom. If given containers of matching
 * sizes, returns the product of probabilities.
 *
 * @tparam T_y type of scalar parameter
 * @tparam T_dof type of degrees of freedom parameter
 * @param y scalar parameter
 * @param nu degrees of freedom parameter
 * @return probability or product of probabilities
 * @throw std::domain_error if y is negative or nu is nonpositive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_y, typename T_dof>
return_type_t<T_y, T_dof> inv_chi_square_cdf(const T_y& y, const T_dof& nu) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/inv_chi_square_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)) {
      return ::nico::chunked_functions::inv_chi_square_cdf_by_chunks(y, nu);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_chi_square_cdf", static_cast<long>(max_size(y, nu)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof> {
#endif

  using T_partials_return = partials_return_t<T_y, T_dof>;
  using std::exp;
  using std::pow;
  using T_y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  static constexpr const char* function = "inv_chi_square_cdf";
  check_consistent_sizes(function, "Random variable", y,
                         "Degrees of freedom parameter", nu);

  T_y_ref y_ref = y;
  T_nu_ref nu_ref = nu;
  check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
  check_nonnegative(function, "Random variable", y_ref);

  if (size_zero(y, nu)) {
    return 1.0;
  }

  T_partials_return P(1.0);
  auto ops_partials = make_partials_propagator(y_ref, nu_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_nu_ref> nu_vec(nu_ref);
  size_t N = max_size(y, nu);

  // Explicit return for extreme values
  // The gradients are technically ill-defined, but treated as zero
  for (size_t i = 0; i < stan::math::size(y); i++) {
    if (y_vec.val(i) == 0) {
      return ops_partials.build(0.0);
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    const T_partials_return y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    if constexpr (!y_is_vec) {
      if (y_s == INFTY) {
        return ops_partials.build(1.0);
      }
    }
    const T_partials_return y_inv_s = !y_is_vec ? (1.0 / y_s) : 0.0;
    const T_partials_return half_nu_s
        = !nu_is_vec ? (0.5 * nu_vec.val(0)) : 0.0;
    const T_partials_return gamma_s
        = (!is_constant_all<T_y, T_dof>::value && !nu_is_vec)
              ? tgamma(half_nu_s)
              : 0.0;
    const T_partials_return inv_gamma_s
        = (!is_constant_all<T_y>::value && !nu_is_vec) ? (1.0 / gamma_s) : 0.0;
    const T_partials_return digamma_s
        = (!is_constant_all<T_dof>::value && !nu_is_vec) ? digamma(half_nu_s)
                                                         : 0.0;
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dnu(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      if (y_dbl == INFTY) {
        continue;
      }
      const T_partials_return y_inv_dbl = y_is_vec ? (1.0 / y_dbl) : y_inv_s;
      const T_partials_return half_y_inv = 0.5 * y_inv_dbl;
      const T_partials_return half_nu_dbl
          = nu_is_vec ? (0.5 * nu_vec.val(n)) : half_nu_s;
      const T_partials_return Pn = gamma_q(half_nu_dbl, half_y_inv);
      P *= Pn;
      if constexpr (!is_constant_all<T_y, T_dof>::value) {
        const T_partials_return inv_Pn = 1.0 / Pn;
        const T_partials_return gamma_n
            = nu_is_vec ? tgamma(half_nu_dbl) : gamma_s;
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return inv_gamma_n
              = nu_is_vec ? (1.0 / gamma_n) : inv_gamma_s;
          const T_partials_return dy = half_y_inv * y_inv_dbl * exp(-half_y_inv)
                                       * pow(half_y_inv, half_nu_dbl - 1)
                                       * inv_gamma_n * inv_Pn;
          if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
          else sum_dy += dy;
        }
        if constexpr (!is_constant_all<T_dof>::value) {
          const T_partials_return digamma_n
              = nu_is_vec ? digamma(half_nu_dbl) : digamma_s;
          const T_partials_return dnu
              = 0.5
                * grad_reg_inc_gamma(half_nu_dbl, half_y_inv, gamma_n,
                                     digamma_n)
                * inv_Pn;
          if constexpr (nu_is_vec) partials<1>(ops_partials)[n] += dnu;
          else sum_dnu += dnu;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        for (size_t n = 0; n < stan::math::size(y); n++) {
          partials<0>(ops_partials)[n] *= P;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * P;
      }
    }
    if constexpr (!is_constant_all<T_dof>::value) {
      if constexpr (nu_is_vec) {
        for (size_t n = 0; n < stan::math::size(nu); n++) {
          partials<1>(ops_partials)[n] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_dnu * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      gamma_vec(math::size(nu));
  VectorBuilder<!is_constant_all<T_dof>::value, T_partials_return, T_dof>
      digamma_vec(math::size(nu));

  if (!is_constant_all<T_dof>::value) {
    for (size_t i = 0; i < stan::math::size(nu); i++) {
      const T_partials_return nu_dbl = nu_vec.val(i);
      gamma_vec[i] = tgamma(0.5 * nu_dbl);
      digamma_vec[i] = digamma(0.5 * nu_dbl);
    }
  }

  for (size_t n = 0; n < N; n++) {
    // Explicit results for extreme values
    // The gradients are technically ill-defined, but treated as zero
    if (y_vec.val(n) == INFTY) {
      continue;
    }

    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return y_inv_dbl = 1.0 / y_dbl;
    const T_partials_return nu_dbl = nu_vec.val(n);

    const T_partials_return Pn = gamma_q(0.5 * nu_dbl, 0.5 * y_inv_dbl);

    P *= Pn;

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] += 0.5 * y_inv_dbl * y_inv_dbl
                                      * exp(-0.5 * y_inv_dbl)
                                      * pow(0.5 * y_inv_dbl, 0.5 * nu_dbl - 1)
                                      / tgamma(0.5 * nu_dbl) / Pn;
    }
    if (!is_constant_all<T_dof>::value) {
      partials<1>(ops_partials)[n]
          += 0.5
             * grad_reg_inc_gamma(0.5 * nu_dbl, 0.5 * y_inv_dbl, gamma_vec[n],
                                  digamma_vec[n])
             / Pn;
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= P;
    }
  }
  if (!is_constant_all<T_dof>::value) {
    for (size_t n = 0; n < stan::math::size(nu); ++n) {
      partials<1>(ops_partials)[n] *= P;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_cdf>(y, nu)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_cdf, false>(
          [](const auto&... nico_a) { return inv_chi_square_cdf(nico_a...); }, y, nu);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_chi_square_cdf(nico_a...); }(y, nu));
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
