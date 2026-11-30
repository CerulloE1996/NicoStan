#ifndef STAN_MATH_PRIM_PROB_PARETO_TYPE_2_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_TYPE_2_LCCDF_HPP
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
#include <stan/math/prim/fun/pow.hpp>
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
return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lccdf(
    const T_y& y, const T_loc& mu, const T_scale& lambda,
    const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_type_2_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, lambda, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_type_2_lccdf_by_chunks(y, mu, lambda, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  static constexpr const char* function = "pareto_type_2_lccdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", lambda, "Shape parameter",
                         alpha);

  if (size_zero(y, mu, lambda, alpha)) {
    return 0;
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
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);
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
    T_partials_return P(0.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_dmu(0.0);
    T_partials_return sum_dlam(0.0);
    T_partials_return sum_da(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return mu_i = mu_is_vec ? value_of(mu_vec[i]) : mu_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return lambda_i
          = lam_is_vec ? value_of(lambda_vec[i]) : lam_s;
      const T_partials_return inv_lambda
          = lam_is_vec ? inv(lambda_i) : inv_lam_s;
      const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
      const T_partials_return log_temp = log1p(diff * inv_lambda);
      P -= alpha_i * log_temp;
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        const T_partials_return rep_deriv = alpha_i / (diff + lambda_i);
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += -rep_deriv;
          else sum_dy += -rep_deriv;
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) partials<1>(ops_partials)[i] += rep_deriv;
          else sum_dmu += rep_deriv;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return dlam = rep_deriv * diff * inv_lambda;
          if constexpr (lam_is_vec) partials<2>(ops_partials)[i] += dlam;
          else sum_dlam += dlam;
        }
      }
      if constexpr (!is_constant_all<T_shape>::value) {
        if constexpr (a_is_vec) partials<3>(ops_partials)[i] += -log_temp;
        else sum_da += -log_temp;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_dmu;
    }
    if constexpr (!is_constant_all<T_scale>::value && !lam_is_vec) {
      partials<2>(ops_partials)[0] += sum_dlam;
    }
    if constexpr (!is_constant_all<T_shape>::value && !a_is_vec) {
      partials<3>(ops_partials)[0] += sum_da;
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

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);

  const auto& log_temp = to_ref_if<!is_constant_all<T_shape>::value>(
      log1p((y_val - mu_val) / lambda_val));
  T_partials_return P = -sum(alpha_val * log_temp);

  if (!is_constant_all<T_y, T_loc, T_scale>::value) {
    auto rep_deriv = to_ref_if<(!is_constant_all<T_y>::value
                                + !is_constant_all<T_scale>::value
                                + !is_constant_all<T_loc>::value)
                               >= 2>(alpha_val / (y_val - mu_val + lambda_val));
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -rep_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      edge<2>(ops_partials).partials_
          = rep_deriv * (y_val - mu_val) / lambda_val;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = std::move(rep_deriv);
    }
  }
  size_t N = max_size(y, mu, lambda, alpha);
  if (!is_constant_all<T_shape>::value) {
    if (is_vector<T_shape>::value) {
      using Log_temp_scalar = partials_return_t<T_y, T_loc, T_scale>;
      using Log_temp_array = Eigen::Array<Log_temp_scalar, -1, 1>;
      if (is_vector<T_y>::value || is_vector<T_loc>::value
          || is_vector<T_scale>::value) {
        partials<3>(ops_partials) = -forward_as<Log_temp_array>(log_temp);
      } else {
        partials<3>(ops_partials) = Log_temp_array::Constant(
            N, 1, -forward_as<Log_temp_scalar>(log_temp));
      }
    } else {
      forward_as<internal::broadcast_array<T_partials_return>>(
          partials<3>(ops_partials))
          = -log_temp * N / max_size(y, mu, lambda);
    }
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lccdf>(y, mu, lambda, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lccdf, false>(
          [](const auto&... nico_a) { return pareto_type_2_lccdf(nico_a...); }, y, mu, lambda, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_type_2_lccdf(nico_a...); }(y, mu, lambda, alpha));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_loc, T_scale, T_shape>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pareto_type_2_lccdf", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(mu)), std::max(::nico::chunked_functions::elements_of_an_operand(lambda), ::nico::chunked_functions::elements_of_an_operand(alpha))));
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
