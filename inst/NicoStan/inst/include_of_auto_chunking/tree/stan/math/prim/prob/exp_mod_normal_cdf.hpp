#ifndef STAN_MATH_PRIM_PROB_EXP_MOD_NORMAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_EXP_MOD_NORMAL_CDF_HPP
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
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/max_size.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/exp_mod_normal_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_inv_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_cdf(
    const T_y& y, const T_loc& mu, const T_scale& sigma,
    const T_inv_scale& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/exp_mod_normal_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma, lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)) {
      return ::nico::chunked_functions::exp_mod_normal_cdf_by_chunks(y, mu, sigma, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("exp_mod_normal_cdf", static_cast<long>(max_size(y, mu, sigma, lambda)));
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_inv_scale>;
  using T_partials_array = Eigen::Array<T_partials_return, -1, 1>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_inv_scale>;
  static constexpr const char* function = "exp_mod_normal_cdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma, "Inv_scale paramter",
                         lambda);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;
  T_lambda_ref lambda_ref = lambda;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    check_positive_finite(function, "Inv_scale parameter", lambda_ref);
    if (size_zero(y, mu, sigma, lambda)) {
      return 1.0;
    }
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, sigma_ref, lambda_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    scalar_seq_view<T_lambda_ref> lambda_vec(lambda_ref);
    const size_t N = max_size(y, mu, sigma, lambda);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    constexpr bool lam_is_vec = is_vector<T_inv_scale>::value;
    constexpr bool sl_scalar = !sig_is_vec && !lam_is_vec;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    if constexpr (!y_is_vec) {
      if (y_s == NEGATIVE_INFTY) {
        return ops_partials.build(0.0);
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        if (value_of(y_vec[i]) == NEGATIVE_INFTY) {
          return ops_partials.build(0.0);
        }
      }
    }
    const T_partials_return mu_s
        = !mu_is_vec ? value_of(mu_vec[0]) : T_partials_return(0.0);
    const T_partials_return sigma_s
        = !sig_is_vec ? value_of(sigma_vec[0]) : T_partials_return(1.0);
    const T_partials_return inv_sigma_s
        = !sig_is_vec ? inv(sigma_s) : T_partials_return(0.0);
    const T_partials_return inv_sigma_sqrt2_s = inv_sigma_s * INV_SQRT_TWO;
    const T_partials_return inv_sqrt2pi_inv_sigma_s
        = INV_SQRT_TWO_PI * inv_sigma_s;
    const T_partials_return lambda_s
        = !lam_is_vec ? value_of(lambda_vec[0]) : T_partials_return(0.0);
    const T_partials_return v_s = sl_scalar ? (lambda_s * sigma_s) : T_partials_return(0.0);
    const T_partials_return half_v2_s = sl_scalar ? (0.5 * square(v_s)) : T_partials_return(0.0);
    const T_partials_return v_inv_sqrt2_s = sl_scalar ? (v_s * INV_SQRT_TWO) : T_partials_return(0.0);
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0), sum_dmu(0.0), sum_dsig(0.0), sum_dlam(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return mu_i = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return sigma_i
          = sig_is_vec ? value_of(sigma_vec[i]) : sigma_s;
      const T_partials_return inv_sigma
          = sig_is_vec ? inv(sigma_i) : inv_sigma_s;
      const T_partials_return lambda_i
          = lam_is_vec ? value_of(lambda_vec[i]) : lambda_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return v = sl_scalar ? v_s : (lambda_i * sigma_i);
      const T_partials_return inv_sigma_sqrt2
          = sig_is_vec ? (INV_SQRT_TWO * inv_sigma) : inv_sigma_sqrt2_s;
      const T_partials_return scaled_diff = diff * inv_sigma_sqrt2;
      const T_partials_return scaled_diff_diff
          = scaled_diff - (sl_scalar ? v_inv_sqrt2_s : (v * INV_SQRT_TWO));
      const T_partials_return erf_calc = 0.5 * (1.0 + erf(scaled_diff_diff));
      const T_partials_return exp_term
          = exp((sl_scalar ? half_v2_s : (0.5 * square(v))) - lambda_i * diff);
      const T_partials_return cdf_n
          = 0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc;
      cdf *= cdf_n;
      if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value) {
        const T_partials_return inv_cdf_n = T_partials_return(1.0) / cdf_n;
        const T_partials_return exp_term_2 = exp(-square(scaled_diff_diff));
        if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
          const T_partials_return deriv_1 = lambda_i * exp_term * erf_calc;
          const T_partials_return c_s2p
              = sig_is_vec ? (INV_SQRT_TWO_PI * inv_sigma)
                           : inv_sqrt2pi_inv_sigma_s;
          const T_partials_return deriv_2 = c_s2p * exp_term * exp_term_2;
          const T_partials_return deriv_3 = c_s2p * exp(-square(scaled_diff));
          if constexpr (!is_constant_all<T_y, T_loc>::value) {
            const T_partials_return deriv
                = (deriv_1 - deriv_2 + deriv_3) * inv_cdf_n;
            if constexpr (!is_constant_all<T_y>::value) {
              if constexpr (y_is_vec) partials<0>(ops_partials)[i] += deriv;
              else sum_dy += deriv;
            }
            if constexpr (!is_constant_all<T_loc>::value) {
              if constexpr (mu_is_vec) partials<1>(ops_partials)[i] += -deriv;
              else sum_dmu += -deriv;
            }
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return dsig
                = -((deriv_1 - deriv_2) * v
                    + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO)
                  * inv_cdf_n;
            if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += dsig;
            else sum_dsig += dsig;
          }
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          const T_partials_return dlam
              = exp_term
                * (INV_SQRT_TWO_PI * sigma_i * exp_term_2
                   - (v * sigma_i - diff) * erf_calc)
                * inv_cdf_n;
          if constexpr (lam_is_vec) partials<3>(ops_partials)[i] += dlam;
          else sum_dlam += dlam;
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
    if constexpr (!is_constant_all<T_inv_scale>::value) {
      if constexpr (lam_is_vec) {
        const size_t nl = math::size(lambda);
        for (size_t i = 0; i < nl; i++) partials<3>(ops_partials)[i] *= cdf;
      } else {
        partials<3>(ops_partials)[0] += sum_dlam * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);
  check_positive_finite(function, "Inv_scale parameter", lambda_val);

  if (size_zero(y, mu, sigma, lambda)) {
    return 1.0;
  }

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, sigma_ref, lambda_ref);

  using T_y_val_scalar = scalar_type_t<decltype(y_val)>;
  if (is_vector<T_y>::value) {
    if ((forward_as<Eigen::Array<T_y_val_scalar, -1, 1>>(y_val)
         == NEGATIVE_INFTY)
            .any()) {
      return ops_partials.build(0.0);
    }
  } else {
    if (forward_as<T_y_val_scalar>(y_val) == NEGATIVE_INFTY) {
      return ops_partials.build(0.0);
    }
  }

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(inv(sigma_val));
  const auto& diff = to_ref(y_val - mu_val);
  const auto& v = to_ref(lambda_val * sigma_val);
  const auto& scaled_diff = to_ref(diff * INV_SQRT_TWO * inv_sigma);
  const auto& scaled_diff_diff
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value>(
          scaled_diff - v * INV_SQRT_TWO);
  const auto& erf_calc = to_ref(0.5 * (1 + erf(scaled_diff_diff)));

  const auto& exp_term
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value>(
          exp(0.5 * square(v) - lambda_val * diff));
  const auto& cdf_n
      = to_ref(0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc);

  T_partials_return cdf(1.0);
  if (is_vector<decltype(cdf_n)>::value) {
    cdf = forward_as<T_partials_array>(cdf_n).prod();
  } else {
    cdf = forward_as<T_partials_return>(cdf_n);
  }

  if (!is_constant_all<T_y, T_loc, T_scale, T_inv_scale>::value) {
    const auto& exp_term_2
        = to_ref_if<(!is_constant_all<T_y, T_loc, T_scale>::value
                     && !is_constant_all<T_inv_scale>::value)>(
            exp(-square(scaled_diff_diff)));
    if (!is_constant_all<T_y, T_loc, T_scale>::value) {
      constexpr bool need_deriv_refs = !is_constant_all<T_y, T_loc>::value
                                       && !is_constant_all<T_scale>::value;
      const auto& deriv_1
          = to_ref_if<need_deriv_refs>(lambda_val * exp_term * erf_calc);
      const auto& deriv_2 = to_ref_if<need_deriv_refs>(
          INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma);
      const auto& sq_scaled_diff = square(scaled_diff);
      const auto& exp_m_sq_scaled_diff = exp(-sq_scaled_diff);
      const auto& deriv_3 = to_ref_if<need_deriv_refs>(
          INV_SQRT_TWO_PI * exp_m_sq_scaled_diff * inv_sigma);
      if (!is_constant_all<T_y, T_loc>::value) {
        const auto& deriv = to_ref_if<(!is_constant_all<T_loc>::value
                                       && !is_constant_all<T_y>::value)>(
            cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n);
        if (!is_constant_all<T_y>::value) {
          partials<0>(ops_partials) = deriv;
        }
        if (!is_constant_all<T_loc>::value) {
          partials<1>(ops_partials) = -deriv;
        }
      }
      if (!is_constant_all<T_scale>::value) {
        edge<2>(ops_partials).partials_
            = -cdf
              * ((deriv_1 - deriv_2) * v
                 + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO)
              / cdf_n;
      }
    }
    if (!is_constant_all<T_inv_scale>::value) {
      edge<3>(ops_partials).partials_
          = cdf * exp_term
            * (INV_SQRT_TWO_PI * sigma_val * exp_term_2
               - (v * sigma_val - diff) * erf_calc)
            / cdf_n;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_cdf>(y, mu, sigma, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exp_mod_normal_cdf, false>(
          [](const auto&... nico_a) { return exp_mod_normal_cdf(nico_a...); }, y, mu, sigma, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exp_mod_normal_cdf(nico_a...); }(y, mu, sigma, lambda));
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
