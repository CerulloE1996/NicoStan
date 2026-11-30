#ifndef STAN_MATH_PRIM_PROB_NORMAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_NORMAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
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

/** \ingroup prob_dists
 * Calculates the normal cumulative distribution function for the given
 * variate, location, and scale.
 *
 * \f$\Phi(x) = \frac{1}{\sqrt{2 \pi}} \int_{-\inf}^x e^{-t^2/2} dt\f$.
 *
 * @tparam T_y type of y
 * @tparam T_loc type of mean parameter
 * @tparam T_scale type of standard deviation parameter
 * @param y A scalar variate.
 * @param mu The location of the normal distribution.
 * @param sigma The scale of the normal distribution
 * @return The unit normal cdf evaluated at the specified arguments.
 */
template <typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
inline return_type_t<T_y, T_loc, T_scale> normal_cdf(const T_y& y,
                                                     const T_loc& mu,
                                                     const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/normal_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::normal_cdf_by_chunks(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using std::exp;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_sigma_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "normal_cdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  check_not_nan(function, "Random variable", y_ref);
  check_finite(function, "Location parameter", mu_ref);
  check_positive(function, "Scale parameter", sigma_ref);

  if (size_zero(y, mu, sigma)) {
    return 1.0;
  }

  T_partials_return cdf(1.0);
  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
  size_t N = max_size(y, mu, sigma);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool s_scalar = !is_vector<T_scale>::value;
    constexpr bool need_any = !is_constant_all<T_y, T_loc, T_scale>::value;
    constexpr bool need_y = !is_constant_all<T_y>::value;
    constexpr bool need_mu = !is_constant_all<T_loc>::value;
    constexpr bool need_sig = !is_constant_all<T_scale>::value;
    const double y_s = !y_is_vec ? y_vec.val(0) : 0.0;
    const double mu_s = !mu_is_vec ? mu_vec.val(0) : 0.0;
    const double inv_sig_0 = s_scalar ? (1.0 / sigma_vec.val(0)) : 0.0;
    const double inv_sig_s2_0 = inv_sig_0 * INV_SQRT_TWO;

    double cdf_val = 1.0;
    double sum_rep_y_mu = 0.0;
    double sum_rep_sig = 0.0;
    for (size_t n = 0; n < N; n++) {
      const double y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const double mu_dbl = mu_is_vec ? mu_vec.val(n) : mu_s;
      const double inv_sig = s_scalar ? inv_sig_0 : (1.0 / sigma_vec.val(n));
      const double inv_sig_s2 = s_scalar ? inv_sig_s2_0 : (inv_sig * INV_SQRT_TWO);
      const double scaled_diff = (y_dbl - mu_dbl) * inv_sig_s2;

      double cdf_n;
      if (scaled_diff < -37.5 * INV_SQRT_TWO) {
        cdf_n = 0.0;
      } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
        cdf_n = 0.5 * erfc(-scaled_diff);
      } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
        cdf_n = 1.0;
      } else {
        cdf_n = 0.5 * (1.0 + erf(scaled_diff));
      }
      cdf_val *= cdf_n;

      if constexpr (need_any) {
        const double rep_deriv
            = (scaled_diff < -37.5 * INV_SQRT_TWO)
                  ? 0.0
                  : INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff)
                        * inv_sig / cdf_n;
        if constexpr (need_y) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[n] += rep_deriv;
          } else {
            sum_rep_y_mu += rep_deriv;
          }
        }
        if constexpr (need_mu) {
          if constexpr (mu_is_vec) {
            partials<1>(ops_partials)[n] -= rep_deriv;
          } else if constexpr (!need_y || y_is_vec) {
            sum_rep_y_mu += rep_deriv;
          }
        }
        if constexpr (need_sig) {
          if constexpr (!s_scalar) {
            partials<2>(ops_partials)[n] -= rep_deriv * scaled_diff * SQRT_TWO;
          } else {
            sum_rep_sig += rep_deriv * scaled_diff;
          }
        }
      }
    }
    if constexpr (need_y) {
      if constexpr (y_is_vec) {
        for (size_t n = 0; n < stan::math::size(y); n++) {
          partials<0>(ops_partials)[n] *= cdf_val;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_rep_y_mu * cdf_val;
      }
    }
    if constexpr (need_mu) {
      if constexpr (mu_is_vec) {
        for (size_t n = 0; n < stan::math::size(mu); n++) {
          partials<1>(ops_partials)[n] *= cdf_val;
        }
      } else {
        partials<1>(ops_partials)[0] -= sum_rep_y_mu * cdf_val;
      }
    }
    if constexpr (need_sig) {
      if constexpr (!s_scalar) {
        for (size_t n = 0; n < stan::math::size(sigma); n++) {
          partials<2>(ops_partials)[n] *= cdf_val;
        }
      } else {
        partials<2>(ops_partials)[0] -= sum_rep_sig * SQRT_TWO * cdf_val;
      }
    }
    return ops_partials.build(cdf_val);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return mu_dbl = mu_vec.val(n);
    const T_partials_return sigma_dbl = sigma_vec.val(n);
    const T_partials_return scaled_diff
        = (y_dbl - mu_dbl) / (sigma_dbl * SQRT_TWO);
    T_partials_return cdf_n;
    if (scaled_diff < -37.5 * INV_SQRT_TWO) {
      cdf_n = 0.0;
    } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
      cdf_n = 0.5 * erfc(-scaled_diff);
    } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
      cdf_n = 1;
    } else {
      cdf_n = 0.5 * (1.0 + erf(scaled_diff));
    }

    cdf *= cdf_n;

    if (!is_constant_all<T_y, T_loc, T_scale>::value) {
      const T_partials_return rep_deriv
          = (scaled_diff < -37.5 * INV_SQRT_TWO)
                ? 0.0
                : INV_SQRT_TWO_PI * exp(-scaled_diff * scaled_diff)
                      / (cdf_n * sigma_dbl);
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[n] += rep_deriv;
      }
      if (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials)[n] -= rep_deriv;
      }
      if (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials)[n] -= rep_deriv * scaled_diff * SQRT_TWO;
      }
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= cdf;
    }
  }
  if (!is_constant_all<T_loc>::value) {
    for (size_t n = 0; n < stan::math::size(mu); ++n) {
      partials<1>(ops_partials)[n] *= cdf;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    for (size_t n = 0; n < stan::math::size(sigma); ++n) {
      partials<2>(ops_partials)[n] *= cdf;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_cdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_cdf, false>(
          [](const auto&... nico_a) { return normal_cdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_cdf(nico_a...); }(y, mu, sigma));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_loc, T_scale>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("normal_cdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(mu)), ::nico::chunked_functions::elements_of_an_operand(sigma)));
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
