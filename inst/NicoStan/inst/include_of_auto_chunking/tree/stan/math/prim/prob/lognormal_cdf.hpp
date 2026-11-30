#ifndef STAN_MATH_PRIM_PROB_LOGNORMAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_LOGNORMAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/prod.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lognormal_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
return_type_t<T_y, T_loc, T_scale> lognormal_cdf(const T_y& y, const T_loc& mu,
                                                 const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/lognormal_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::lognormal_cdf_by_chunks(y, mu, sigma);
    }
  }
  //// (cut WB12 a, as WB10 b: the stop inside the body, as gumbel_lpdf's, so a call another route below takes
  ////  is never stopped; the stop before, kept)
  // ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lognormal_cdf",
  //                                                              static_cast<long>(max_size(y, mu, sigma)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lognormal_cdf",
                                                               static_cast<long>(max_size(y, mu, sigma)));
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "lognormal_cdf";

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;

//// (cut WB12 b: the whole-vector loop of our own writing, not Stan's own body (A1); kept, never compiled)
// #ifdef NICOSTAN_AUTO_CHUNKING
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    if (size_zero(y, mu, sigma)) {
      return 1.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    const size_t N = max_size(y, mu, sigma);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(1.0);
    if constexpr (!y_is_vec) {
      if (y_s == 0) {
        return ops_partials.build(0.0);
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        if (value_of(y_vec[i]) == 0) {
          return ops_partials.build(0.0);
        }
      }
    }
    const T_partials_return log_y_s
        = !y_is_vec ? log(y_s) : T_partials_return(0.0);
    const T_partials_return inv_y_s
        = !y_is_vec ? T_partials_return(1.0) / y_s : T_partials_return(0.0);
    const T_partials_return mu_s
        = !mu_is_vec ? value_of(mu_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_sigma_s
        = !sig_is_vec ? T_partials_return(1.0) / value_of(sigma_vec[0])
                      : T_partials_return(0.0);
    const T_partials_return inv_sigma_sqrt2_s = inv_sigma_s * INV_SQRT_TWO;
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dsig(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_s;
      const T_partials_return mu_i = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return inv_sigma
          = sig_is_vec ? T_partials_return(1.0) / value_of(sigma_vec[i])
                       : inv_sigma_s;
      const T_partials_return inv_sigma_sqrt2
          = sig_is_vec ? inv_sigma * INV_SQRT_TWO : inv_sigma_sqrt2_s;
      const T_partials_return scaled_diff = (log_y_i - mu_i) * inv_sigma_sqrt2;
      const T_partials_return cdf_n = 0.5 * erfc(-scaled_diff);
      cdf *= cdf_n;
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        const T_partials_return exp_m_sq_diff = exp(-scaled_diff * scaled_diff);
        const T_partials_return rep_u
            = -INV_SQRT_TWO_PI * exp_m_sq_diff * inv_sigma / cdf_n;
        if constexpr (!is_constant_all<T_y>::value) {
          const T_partials_return dy = y_is_vec ? (-rep_u / y_i) : (-rep_u * inv_y_s);
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += dy;
          else sum_dy += dy;
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) partials<1>(ops_partials)[i] += rep_u;
          else sum_dmu += rep_u;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return ds = rep_u * scaled_diff * SQRT_TWO;
          if constexpr (sig_is_vec) partials<2>(ops_partials)[i] += ds;
          else sum_dsig += ds;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        const size_t ny = math::size(y);
        for (size_t i = 0; i < ny; i++) {
          partials<0>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * cdf;
      }
    }
    if constexpr (!is_constant_all<T_loc>::value) {
      if constexpr (mu_is_vec) {
        const size_t nm = math::size(mu);
        for (size_t i = 0; i < nm; i++) {
          partials<1>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_dmu * cdf;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (sig_is_vec) {
        const size_t ns = math::size(sigma);
        for (size_t i = 0; i < ns; i++) {
          partials<2>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_dsig * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, mu, sigma)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  if (sum(promote_scalar<int>(y_val == 0))) {
    return ops_partials.build(0.0);
  }

  const auto& log_y = log(y_val);
  const auto& scaled_diff
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(
          (log_y - mu_val) / (sigma_val * SQRT_TWO));
  const auto& erfc_m_diff = erfc(-scaled_diff);
  const auto& cdf_n = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(
      0.5 * erfc_m_diff);

  T_partials_return cdf = prod(cdf_n);

  if (!is_constant_all<T_y, T_loc, T_scale>::value) {
    const auto& exp_m_sq_diff = exp(-scaled_diff * scaled_diff);
    const auto& rep_deriv = to_ref_if<!is_constant_all<T_y>::value
                                          + !is_constant_all<T_scale>::value
                                          + !is_constant_all<T_loc>::value
                                      >= 2>(
        -cdf * INV_SQRT_TWO_PI * exp_m_sq_diff / (sigma_val * cdf_n));
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -rep_deriv / y_val;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = rep_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials) = rep_deriv * scaled_diff * SQRT_TWO;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_cdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lognormal_cdf, false>(
          [](const auto&... nico_a) { return lognormal_cdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lognormal_cdf(nico_a...); }(y, mu, sigma));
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
