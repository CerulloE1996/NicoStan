#ifndef STAN_MATH_PRIM_PROB_CAUCHY_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_CAUCHY_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/atan.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/cauchy_lccdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the cauchy log complementary cumulative distribution function
 * for the given location, and scale. If given containers of matching sizes
 * returns the log sum of probabilities.
 *
 * @tparam T_y type of real parameter
 * @tparam T_loc type of location parameter
 * @tparam T_scale type of scale parameter
 * @param y real parameter
 * @param mu location parameter
 * @param sigma scale parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if sigma is nonpositive or y, mu are nan
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale> cauchy_lccdf(const T_y& y, const T_loc& mu,
                                                const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/cauchy_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::cauchy_lccdf_by_chunks(y, mu, sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cauchy_lccdf", static_cast<long>(max_size(y, mu, sigma)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_sigma_ref = ref_type_t<T_scale>;
  static constexpr const char* function = "cauchy_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale Parameter", sigma);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  check_not_nan(function, "Random variable", y_ref);
  check_finite(function, "Location parameter", mu_ref);
  check_positive_finite(function, "Scale parameter", sigma_ref);

  if (size_zero(y, mu, sigma)) {
    return 0;
  }

  T_partials_return ccdf_log(0.0);
  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  scalar_seq_view<T_y_ref> y_vec(y_ref);
  scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
  scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
  size_t N = max_size(y, mu, sigma);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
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
    const double inv_pi = 1.0 / pi();

    double ccdf_log_val = 0.0;
    double sum_rep_ym = 0.0;
    double sum_rep_sig = 0.0;
    for (size_t n = 0; n < N; n++) {
      const double y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const double mu_dbl = mu_is_vec ? mu_vec.val(n) : mu_s;
      const double sigma_inv = s_scalar ? inv_sig_0 : (1.0 / sigma_vec.val(n));
      const double z = (y_dbl - mu_dbl) * sigma_inv;
      const double Pn = 0.5 - std::atan(z) * inv_pi;
      ccdf_log_val += std::log(Pn);

      if constexpr (need_any) {
        const double rep_deriv = (sigma_inv * inv_pi) / (Pn * (z * z + 1.0));
        if constexpr (need_y) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[n] -= rep_deriv;
          } else {
            sum_rep_ym += rep_deriv;
          }
        }
        if constexpr (need_mu) {
          if constexpr (mu_is_vec) {
            partials<1>(ops_partials)[n] += rep_deriv;
          } else if constexpr (!need_y || y_is_vec) {
            sum_rep_ym += rep_deriv;
          }
        }
        if constexpr (need_sig) {
          if constexpr (!s_scalar) {
            partials<2>(ops_partials)[n] += rep_deriv * z;
          } else {
            sum_rep_sig += rep_deriv * z;
          }
        }
      }
    }
    if constexpr (need_y && !y_is_vec) {
      partials<0>(ops_partials)[0] -= sum_rep_ym;
    }
    if constexpr (need_mu && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_rep_ym;
    }
    if constexpr (need_sig && s_scalar) {
      partials<2>(ops_partials)[0] += sum_rep_sig;
    }
    return ops_partials.build(ccdf_log_val);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return mu_dbl = mu_vec.val(n);
    const T_partials_return sigma_inv_dbl = 1.0 / sigma_vec.val(n);
    const T_partials_return sigma_dbl = sigma_vec.val(n);
    const T_partials_return z = (y_dbl - mu_dbl) * sigma_inv_dbl;

    const T_partials_return Pn = 0.5 - atan(z) / pi();
    ccdf_log += log(Pn);

    const T_partials_return rep_deriv
        = 1.0 / (Pn * pi() * (z * z * sigma_dbl + sigma_dbl));
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] -= rep_deriv;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials)[n] += rep_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n] += rep_deriv * z;
    }
  }
  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cauchy_lccdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cauchy_lccdf, false>(
          [](const auto&... nico_a) { return cauchy_lccdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cauchy_lccdf(nico_a...); }(y, mu, sigma));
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
