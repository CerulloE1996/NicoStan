#ifndef STAN_MATH_PRIM_PROB_PARETO_TYPE_2_CDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_TYPE_2_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/log.hpp>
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
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_loc, typename T_scale, typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_cdf(
    const T_y& y, const T_loc& mu, const T_scale& lambda,
    const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_type_2_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, lambda, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_type_2_cdf_by_chunks(y, mu, lambda, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  using std::pow;
  static constexpr const char* function = "pareto_type_2_cdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", lambda, "Shape parameter",
                         alpha);

  if (size_zero(y, mu, lambda, alpha)) {
    return 1.0;
  }

  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_lambda_ref lambda_ref = lambda;
  T_alpha_ref alpha_ref = alpha;

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Scale parameter", lambda_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    check_greater_or_equal(function, "Random variable", y_ref, mu_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
    scalar_seq_view<T_lambda_ref> lambda_vec(lambda_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    const size_t N = max_size(y, mu, lambda, alpha);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool lam_is_vec = is_vector<T_scale>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return mu_s
        = !mu_is_vec ? value_of(mu_vec[0]) : T_partials_return(0.0);
    const T_partials_return lam_s
        = !lam_is_vec ? value_of(lambda_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_lam_s
        = !lam_is_vec ? inv(lam_s) : T_partials_return(0.0);
    const T_partials_return a_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    T_partials_return P(1.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dlam(0.0);
    T_partials_return sum_da(0.0);
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return mu_i = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return lambda_i
          = lam_is_vec ? value_of(lambda_vec[i]) : lam_s;
      const T_partials_return inv_lambda
          = lam_is_vec ? inv(lambda_i) : inv_lam_s;
      const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return summed = lambda_i + diff;
      const T_partials_return temp = summed * inv_lambda;
      const T_partials_return p1_pow_alpha = pow(temp, -alpha_i);
      const T_partials_return Pn = 1.0 - p1_pow_alpha;
      P *= Pn;
      if constexpr (!is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
        const T_partials_return p_over_Pn = p1_pow_alpha / Pn;
        if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
          const T_partials_return grad_1_2 = p_over_Pn * alpha_i / summed;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += grad_1_2;
            else sum_dy += grad_1_2;
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) partials<1>(ops_partials)[i] += -grad_1_2;
            else sum_dmu += -grad_1_2;
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            const T_partials_return dlam = -diff * inv_lambda * grad_1_2;
            if constexpr (lam_is_vec) partials<2>(ops_partials)[i] += dlam;
            else sum_dlam += dlam;
          }
        }
        if constexpr (!is_constant_all<T_shape>::value) {
          const T_partials_return da = log(temp) * p_over_Pn;
          if constexpr (a_is_vec) partials<3>(ops_partials)[i] += da;
          else sum_da += da;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        for (size_t i = 0; i < stan::math::size(y); i++) {
          partials<0>(ops_partials)[i] *= P;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * P;
      }
    }
    if constexpr (!is_constant_all<T_loc>::value) {
      if constexpr (mu_is_vec) {
        for (size_t i = 0; i < stan::math::size(mu); i++) {
          partials<1>(ops_partials)[i] *= P;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_dmu * P;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (lam_is_vec) {
        for (size_t i = 0; i < stan::math::size(lambda); i++) {
          partials<2>(ops_partials)[i] *= P;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_dlam * P;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (a_is_vec) {
        for (size_t i = 0; i < stan::math::size(alpha); i++) {
          partials<3>(ops_partials)[i] *= P;
        }
      } else {
        partials<3>(ops_partials)[0] += sum_da * P;
      }
    }
    return ops_partials.build(P);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Scale parameter", lambda_val);
  check_positive_finite(function, "Shape parameter", alpha_val);
  check_greater_or_equal(function, "Random variable", y_val, mu_val);

  const auto& summed = to_ref_if<!is_constant_all<T_y, T_loc, T_scale>::value>(
      lambda_val + y_val - mu_val);
  const auto& temp
      = to_ref_if<!is_constant_all<T_shape>::value>(summed / lambda_val);
  const auto& p1_pow_alpha
      = to_ref_if<!is_constant_all<T_y, T_loc, T_scale, T_shape>::value>(
          pow(temp, -alpha_val));
  T_partials_return P = prod(1.0 - p1_pow_alpha);

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);

  if (!is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
    const auto& P_div_Pn
        = to_ref_if<(!is_constant_all<T_y, T_loc, T_scale>::value
                     && !is_constant_all<T_shape>::value)>(
            P / (1.0 - p1_pow_alpha));
    if (!is_constant_all<T_y, T_loc, T_scale>::value) {
      auto grad_1_2
          = to_ref_if<!is_constant_all<T_loc>::value
                          + !is_constant_all<T_scale>::value
                          + !is_constant_all<T_y>::value
                      >= 2>(p1_pow_alpha / summed * alpha_val * P_div_Pn);
      if (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials) = -grad_1_2;
      }
      if (!is_constant_all<T_scale>::value) {
        edge<2>(ops_partials).partials_
            = (mu_val - y_val) / lambda_val * grad_1_2;
      }
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = std::move(grad_1_2);
      }
    }
    if (!is_constant_all<T_shape>::value) {
      partials<3>(ops_partials) = log(temp) * p1_pow_alpha * P_div_Pn;
    }
  }
  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_cdf>(y, mu, lambda, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_cdf, false>(
          [](const auto&... nico_a) { return pareto_type_2_cdf(nico_a...); }, y, mu, lambda, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_type_2_cdf(nico_a...); }(y, mu, lambda, alpha));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_type_2_cdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(mu)), std::max(::nico::chunked_functions::elements_of_an_operand(lambda), ::nico::chunked_functions::elements_of_an_operand(alpha))));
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
