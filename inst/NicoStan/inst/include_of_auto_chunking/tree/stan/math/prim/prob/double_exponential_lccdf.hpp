#ifndef STAN_MATH_PRIM_PROB_DOUBLE_EXPONENTIAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_DOUBLE_EXPONENTIAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/double_exponential_lccdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the double exponential log complementary cumulative density
 * function. Given containers of matching sizes, returns the log sum of
 * probabilities.
 *
 * @tparam T_y type of real parameter.
 * @tparam T_loc type of location parameter.
 * @tparam T_scale type of scale parameter.
 * @param y real parameter
 * @param mu location parameter
 * @param sigma scale parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if y is nan, mu is infinite, or sigma is nonpositive
 * @throw std::invalid_argument if container sizes mismatch
 */
template <typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale> double_exponential_lccdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/double_exponential_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::double_exponential_lccdf_by_chunks(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("double_exponential_lccdf", static_cast<long>(max_size(y, mu, sigma)));
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using std::exp;
  using std::log;
  static constexpr const char* function = "double_exponential_lccdf";
  using T_y_ref = ref_type_t<T_y>;
  using T_mu_ref = ref_type_t<T_loc>;
  using T_sigma_ref = ref_type_t<T_scale>;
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
  size_t size_sigma = stan::math::size(sigma);
  size_t N = max_size(y, mu, sigma);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    const T_partials_return mu_s = !mu_is_vec ? mu_vec.val(0) : 0.0;
    const T_partials_return inv_sigma_s
        = !sig_is_vec ? inv(sigma_vec.val(0)) : 0.0;
    T_partials_return sum_rep(0.0);
    T_partials_return sum_dsig(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_vec.val(n);
      const T_partials_return mu_dbl = mu_is_vec ? mu_vec.val(n) : mu_s;
      const T_partials_return inv_sigma_n
          = sig_is_vec ? inv(sigma_vec.val(n)) : inv_sigma_s;
      const T_partials_return scaled_diff = (y_dbl - mu_dbl) * inv_sigma_n;
      T_partials_return rep_deriv(0.0);
      if (y_dbl < mu_dbl) {
        const T_partials_return e_pos = exp(scaled_diff);
        ccdf_log += log1m(0.5 * e_pos);
        if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
          rep_deriv = inv_sigma_n * e_pos / (2.0 - e_pos);
        }
      } else {
        ccdf_log += LOG_HALF - scaled_diff;
        if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
          rep_deriv = inv_sigma_n;
        }
      }
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        if constexpr (!is_constant_all<T_y>::value && y_is_vec) {
          partials<0>(ops_partials)[n] -= rep_deriv;
        }
        if constexpr (!is_constant_all<T_loc>::value && mu_is_vec) {
          partials<1>(ops_partials)[n] += rep_deriv;
        }
        if constexpr ((!is_constant_all<T_y>::value && !y_is_vec)
                      || (!is_constant_all<T_loc>::value && !mu_is_vec)) {
          sum_rep += rep_deriv;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return ds = rep_deriv * scaled_diff;
          if constexpr (sig_is_vec) partials<2>(ops_partials)[n] += ds;
          else sum_dsig += ds;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] -= sum_rep;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_rep;
    }
    if constexpr (!is_constant_all<T_scale>::value && !sig_is_vec) {
      partials<2>(ops_partials)[0] += sum_dsig;
    }
    return ops_partials.build(ccdf_log);
  }
#endif

  VectorBuilder<true, T_partials_return, T_scale> inv_sigma(size_sigma);
  for (size_t i = 0; i < size_sigma; i++) {
    inv_sigma[i] = inv(sigma_vec.val(i));
  }

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return mu_dbl = mu_vec.val(n);
    const T_partials_return scaled_diff = (y_dbl - mu_dbl) * inv_sigma[n];

    const T_partials_return rep_deriv
        = y_dbl < mu_dbl ? inv_sigma[n] * inv(2 * exp(-scaled_diff) - 1)
                         : inv_sigma[n];

    if (y_dbl < mu_dbl) {
      ccdf_log += log1m(0.5 * exp(scaled_diff));
    } else {
      ccdf_log += LOG_HALF - scaled_diff;
    }

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] -= rep_deriv;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials)[n] += rep_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n] += rep_deriv * scaled_diff;
    }
  }
  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_double_exponential_lccdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_double_exponential_lccdf, false>(
          [](const auto&... nico_a) { return double_exponential_lccdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return double_exponential_lccdf(nico_a...); }(y, mu, sigma));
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
