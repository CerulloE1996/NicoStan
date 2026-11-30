#ifndef STAN_MATH_PRIM_PROB_WEIBULL_CDF_HPP
#define STAN_MATH_PRIM_PROB_WEIBULL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/log1m_exp.hpp>
#endif
#include <stan/math/prim/fun/max_size.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the Weibull cumulative distribution function for the given
 * location and scale. Given containers of matching sizes, returns the
 * product of probabilities.
 *
 * @tparam T_y type of real parameter
 * @tparam T_shape type of shape parameter
 * @tparam T_scale type of scale parameter
 * @param y real parameter
 * @param alpha shape parameter
 * @param sigma scale parameter
 * @return probability or product of probabilities
 * @throw std::domain_error if y is negative, alpha sigma is nonpositive
 */
template <typename T_y, typename T_shape, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_shape, T_scale>* = nullptr>
return_type_t<T_y, T_shape, T_scale> weibull_cdf(const T_y& y,
                                                 const T_shape& alpha,
                                                 const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/weibull_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::weibull_cdf_by_chunks(y, alpha, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "weibull_cdf";

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_sigma_ref sigma_ref = sigma;

#if 0
  //// (the earlier whole-vector block, switched off and kept: it ran after the N partials of
  ////  make_partials_propagator were made during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    check_positive_finite(function, "Scale parameter", sigma_ref);
    if (size_zero(y, alpha, sigma)) {
      return 1.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    const size_t N = max_size(y, alpha, sigma);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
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
    const T_partials_return alpha_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    const T_partials_return sigma_s
        = !s_is_vec ? value_of(sigma_vec[0]) : T_partials_return(1.0);
    const T_partials_return log_sigma_s
        = !s_is_vec ? log(sigma_s) : T_partials_return(0.0);
    const T_partials_return inv_sigma_s
        = !s_is_vec ? T_partials_return(1.0) / sigma_s : T_partials_return(0.0);
    T_partials_return log_cdf(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_da(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return alpha_i
          = a_is_vec ? value_of(alpha_vec[i]) : alpha_s;
      const T_partials_return log_y = y_is_vec ? log(y_i) : log_y_s;
      const T_partials_return log_sigma
          = s_is_vec ? log(value_of(sigma_vec[i])) : log_sigma_s;
      const T_partials_return log_y_div_sigma = log_y - log_sigma;
      const T_partials_return log_pow_n = alpha_i * log_y_div_sigma;
      const T_partials_return pow_n = exp(log_pow_n);
      const T_partials_return log_cdf_n = log1m_exp(-pow_n);
      log_cdf += log_cdf_n;
      if constexpr (!is_constant_all<T_y, T_shape, T_scale>::value) {
        const T_partials_return rep_u = exp(log_pow_n - log_cdf_n - pow_n);
        if constexpr (!is_constant_all<T_y, T_scale>::value) {
          const T_partials_return rep_a = rep_u * alpha_i;
          if constexpr (!is_constant_all<T_y>::value) {
            const T_partials_return dy = y_is_vec ? (rep_a / y_i) : (rep_a * inv_y_s);
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += dy;
            else sum_dy += dy;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return inv_sig
                = s_is_vec ? T_partials_return(1.0) / value_of(sigma_vec[i])
                           : inv_sigma_s;
            if constexpr (s_is_vec) partials<2>(ops_partials)[i] += -rep_a * inv_sig;
            else sum_ds += -rep_a;
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return da = rep_u * log_y_div_sigma;
          if constexpr (a_is_vec) partials<1>(ops_partials)[i] += da;
          else sum_da += da;
        }
      }
    }
    const T_partials_return P = exp(log_cdf);
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        const size_t ny = math::size(y);
        for (size_t i = 0; i < ny; i++) {
          partials<0>(ops_partials)[i] *= P;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * P;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (a_is_vec) {
        const size_t na = math::size(alpha);
        for (size_t i = 0; i < na; i++) {
          partials<1>(ops_partials)[i] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_da * P;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (s_is_vec) {
        const size_t ns = math::size(sigma);
        for (size_t i = 0; i < ns; i++) {
          partials<2>(ops_partials)[i] *= P;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_ds * inv_sigma_s * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Shape parameter", alpha_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y, alpha, sigma)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);
  if (any(value_of_rec(y_val) == 0)) {
    return ops_partials.build(0.0);
  }

  constexpr bool any_derivs = !is_constant_all<T_y, T_shape, T_scale>::value;
  const auto& log_y = to_ref_if<any_derivs>(log(y_val));
  const auto& log_sigma = to_ref_if<any_derivs>(log(sigma_val));
  const auto& log_y_div_sigma = to_ref_if<any_derivs>(log_y - log_sigma);
  const auto& log_pow_n = to_ref_if<any_derivs>(alpha_val * log_y_div_sigma);
  const auto& pow_n = to_ref_if<any_derivs>(exp(log_pow_n));
  const auto& log_cdf_n = to_ref_if<any_derivs>(log1m_exp(-pow_n));

  T_partials_return log_cdf = sum(log_cdf_n);

  if (any_derivs) {
    const auto& log_rep_deriv = to_ref(log_pow_n + log_cdf - log_cdf_n - pow_n);
    if (!is_constant_all<T_y, T_scale>::value) {
      const auto& log_deriv_y_sigma = to_ref(log_rep_deriv + log(alpha_val));
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = exp(log_deriv_y_sigma - log_y);
      }
      if (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials) = -exp(log_deriv_y_sigma - log_sigma);
      }
    }
    if (!is_constant_all<T_shape>::value) {
      partials<1>(ops_partials) = exp(log_rep_deriv) * log_y_div_sigma;
    }
  }
  return ops_partials.build(exp(log_cdf));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_cdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_weibull_cdf, false>(
          [](const auto&... nico_a) { return weibull_cdf(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return weibull_cdf(nico_a...); }(y, alpha, sigma));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>, std::decay_t<decltype(alpha)>, std::decay_t<decltype(sigma)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("weibull_cdf", std::max(std::max(ncf::elements_of_an_operand(y), ncf::elements_of_an_operand(alpha)), ncf::elements_of_an_operand(sigma)));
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
