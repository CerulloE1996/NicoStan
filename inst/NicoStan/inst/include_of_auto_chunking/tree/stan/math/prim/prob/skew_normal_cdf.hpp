#ifndef STAN_MATH_PRIM_PROB_SKEW_NORMAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_SKEW_NORMAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/owens_t.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_cdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/skew_normal_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::skew_normal_cdf_by_chunks(y, mu, sigma, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  static constexpr const char* function = "skew_normal_cdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma, "Shape paramter", alpha);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  T_alpha_ref alpha_ref = alpha;

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive(function, "Scale parameter", sigma_ref);
    check_finite(function, "Shape parameter", alpha_ref);
    if (size_zero(y, mu, sigma, alpha)) {
      return 1.0;
    }
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, sigma_ref, alpha_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    const size_t N = max_size(y, mu, sigma, alpha);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return mu_s
        = !mu_is_vec ? value_of(mu_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_sigma_s
        = !sig_is_vec ? T_partials_return(1.0) / value_of(sigma_vec[0])
                      : T_partials_return(0.0);
    const T_partials_return alpha_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    const T_partials_return one_p_a2_s
        = !a_is_vec ? (T_partials_return(1.0) + square(alpha_s))
                    : T_partials_return(0.0);
    const T_partials_return inv_two_pi_one_p_a2_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? (T_partials_return(1.0) / (one_p_a2_s * TWO_PI))
              : T_partials_return(0.0);
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0), sum_dmu(0.0), sum_dsig(0.0), sum_da(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return mu_i = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return inv_sigma
          = sig_is_vec ? T_partials_return(1.0) / value_of(sigma_vec[i])
                       : inv_sigma_s;
      const T_partials_return alpha_i
          = a_is_vec ? value_of(alpha_vec[i]) : alpha_s;
      const T_partials_return diff = (y_i - mu_i) * inv_sigma;
      const T_partials_return scaled_diff = diff * INV_SQRT_TWO;
      const T_partials_return cdf_i
          = 0.5 * erfc(-scaled_diff) - 2.0 * owens_t(diff, alpha_i);
      cdf *= cdf_i;
      if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
        const T_partials_return inv_cdf_i = T_partials_return(1.0) / cdf_i;
        const T_partials_return diff_square = square(diff);
        if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
          const T_partials_return rep_deriv
              = (erf(alpha_i * scaled_diff) + 1.0) * INV_SQRT_TWO_PI * inv_cdf_i
                * inv_sigma * exp(-0.5 * diff_square);
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += rep_deriv;
            else sum_dy += rep_deriv;
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) partials<1>(ops_partials)[i] += -rep_deriv;
            else sum_dmu += -rep_deriv;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return dsig = -rep_deriv * diff;
            if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += dsig;
            else sum_dsig += dsig;
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return one_p_a2
              = a_is_vec ? (T_partials_return(1.0) + square(alpha_i))
                         : one_p_a2_s;
          const T_partials_return inv_denom
              = a_is_vec ? (T_partials_return(1.0) / (one_p_a2 * TWO_PI))
                         : inv_two_pi_one_p_a2_s;
          const T_partials_return da
              = -2.0 * exp(-0.5 * diff_square * one_p_a2) * inv_denom
                * inv_cdf_i;
          if constexpr (a_is_vec) partials<3>(ops_partials)[i] += da;
          else sum_da += da;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        const size_t ny = math::size(y);
        for (size_t i = 0; i < ny; i++) partials<0>(ops_partials)[i] *= cdf;
      } else {
        partials<0>(ops_partials)[0] += sum_dy * cdf;
      }
    }
    if constexpr (!is_constant_all<T_loc>::value) {
      if constexpr (mu_is_vec) {
        const size_t nm = math::size(mu);
        for (size_t i = 0; i < nm; i++) partials<1>(ops_partials)[i] *= cdf;
      } else {
        partials<1>(ops_partials)[0] += sum_dmu * cdf;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (sig_is_vec) {
        const size_t ns = math::size(sigma);
        for (size_t i = 0; i < ns; i++) partials<2>(ops_partials)[i] *= cdf;
      } else {
        partials<2>(ops_partials)[0] += sum_dsig * cdf;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (a_is_vec) {
        const size_t na = math::size(alpha);
        for (size_t i = 0; i < na; i++) partials<3>(ops_partials)[i] *= cdf;
      } else {
        partials<3>(ops_partials)[0] += sum_da * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive(function, "Scale parameter", sigma_val);
  check_finite(function, "Shape parameter", alpha_val);

  if (size_zero(y, mu, sigma, alpha)) {
    return 1.0;
  }

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, sigma_ref, alpha_ref);

  const auto& diff = to_ref((y_val - mu_val) / sigma_val);
  const auto& scaled_diff
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(diff
                                                                / SQRT_TWO);
  const auto& erfc_m_scaled_diff = erfc(-scaled_diff);
  const auto& owens_t_diff_alpha = owens_t(diff, alpha_val);
  const auto& cdf_
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale, T_shape>::value>(
          0.5 * erfc_m_scaled_diff - 2 * owens_t_diff_alpha);

  T_partials_return cdf = prod(cdf_);

  if (!is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
    const auto& cdf_quot
        = to_ref_if<(!is_constant_all<T_y, T_loc, T_scale>::value
                     && !is_constant_all<T_shape>::value)>(cdf / cdf_);
    const auto& diff_square
        = to_ref_if<(!is_constant_all<T_y, T_loc, T_scale>::value
                     && !is_constant_all<T_shape>::value)>(square(diff));
    if (!is_constant_all<T_y, T_loc, T_scale>::value) {
      const auto& erf_alpha_scaled_diff = erf(alpha_val * scaled_diff);
      const auto& exp_m_scaled_diff_square = exp(-0.5 * diff_square);
      auto rep_deriv
          = to_ref_if<!is_constant_all<T_y>::value
                          + !is_constant_all<T_scale>::value
                          + !is_constant_all<T_loc>::value
                      >= 2>((erf_alpha_scaled_diff + 1) * INV_SQRT_TWO_PI
                            * cdf_quot / sigma_val * exp_m_scaled_diff_square);
      if (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials) = -rep_deriv;
      }
      if (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials) = -rep_deriv * diff;
      }
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = std::move(rep_deriv);
      }
    }
    if (!is_constant_all<T_shape>::value) {
      const auto& alpha_square = square(alpha_val);
      const auto& exp_tmp = exp(-0.5 * diff_square * (1.0 + alpha_square));
      edge<3>(ops_partials).partials_
          = -2.0 * exp_tmp / ((1 + alpha_square) * TWO_PI) * cdf_quot;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_normal_cdf>(y, mu, sigma, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_skew_normal_cdf, false>(
          [](const auto&... nico_a) { return skew_normal_cdf(nico_a...); }, y, mu, sigma, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return skew_normal_cdf(nico_a...); }(y, mu, sigma, alpha));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("skew_normal_cdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(mu)), std::max(::nico::chunked_functions::elements_of_an_operand(sigma), ::nico::chunked_functions::elements_of_an_operand(alpha))));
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
