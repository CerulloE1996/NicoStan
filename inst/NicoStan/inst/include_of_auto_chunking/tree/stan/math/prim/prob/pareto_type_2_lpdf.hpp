#ifndef STAN_MATH_PRIM_PROB_PARETO_TYPE_2_LPDF_HPP
#define STAN_MATH_PRIM_PROB_PARETO_TYPE_2_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

// pareto_type_2(y|lambda, alpha)  [y >= 0;  lambda > 0;  alpha > 0]
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          typename T_shape,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale, T_shape>* = nullptr>
return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& lambda,
    const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/pareto_type_2_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_shape>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, lambda, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::pareto_type_2_lpdf_by_chunks<propto>(y, mu, lambda, alpha);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("pareto_type_2_lpdf", std::max(std::max(ncf::elements_of_an_operand(y),
                                                                                     ncf::elements_of_an_operand(mu)),
                                                                            std::max(ncf::elements_of_an_operand(lambda),
                                                                                     ncf::elements_of_an_operand(alpha))));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale, T_shape>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_scale>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_shape>;
  static constexpr const char* function = "pareto_type_2_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", lambda, "Shape parameter",
                         alpha);

  if (size_zero(y, mu, lambda, alpha)) {
    return 0.0;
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
    using std::log;
    check_greater_or_equal(function, "Random variable", y_ref, mu_ref);
    check_positive_finite(function, "Scale parameter", lambda_ref);
    check_positive_finite(function, "Shape parameter", alpha_ref);
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
      return 0.0;
    }
    const size_t N = max_size(y, mu, lambda, alpha);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_lambda_ref>> lambda_seq(lambda_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) return mu_seq.val(idx);
      else return value_of(mu_seq[idx]);
    };
    auto lambda_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_lambda_ref>::value) return lambda_seq.val(idx);
      else return value_of(lambda_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto ops_partials
        = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool l_is_vec = is_vector<T_scale>::value;
    constexpr bool a_is_vec = is_vector<T_shape>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return l_s = lambda_at(0);
    const T_partials_return inv_l_s = inv(l_s);
    const T_partials_return a_s = alpha_at(0);
    const T_partials_return log_l_s
        = (!l_is_vec && include_summand<propto, T_scale>::value)
              ? log(l_s)
              : T_partials_return(0.0);
    const T_partials_return log_a_s
        = (!a_is_vec && include_summand<propto, T_shape>::value)
              ? log(a_s)
              : T_partials_return(0.0);
    const T_partials_return inv_a_s
        = (!a_is_vec && !is_constant_all<T_shape>::value)
              ? inv(a_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_shape>::value && !a_is_vec) {
      logp += log_a_s * N;
    }
    if constexpr (include_summand<propto, T_scale>::value && !l_is_vec) {
      logp -= log_l_s * N;
    }
    T_partials_return sum_l1p(0.0);
    T_partials_return sum_d12(0.0);
    T_partials_return sum_dl(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return diff = y_i - mu_i;
      const T_partials_return l_i = l_is_vec ? lambda_at(i) : l_s;
      const T_partials_return inv_l_i = l_is_vec ? inv(l_i) : inv_l_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return l1p_sd = log1p(diff * inv_l_i);
      if constexpr (include_summand<propto, T_shape>::value && a_is_vec) {
        logp += log(a_i);
      }
      if constexpr (include_summand<propto, T_scale>::value && l_is_vec) {
        logp -= log(l_i);
      }
      if constexpr (a_is_vec) {
        logp -= (a_i + 1.0) * l1p_sd;
      } else {
        sum_l1p += l1p_sd;
      }
      if constexpr (!is_constant_all<T_y, T_loc, T_scale>::value) {
        const T_partials_return inv_sum = inv(l_i + diff);
        const T_partials_return a_div_sum = a_i * inv_sum;
        if constexpr (!is_constant_all<T_y, T_loc>::value) {
          const T_partials_return d12 = inv_sum + a_div_sum;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += -d12;
            } else {
              sum_d12 += d12;
            }
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) {
              partials<1>(ops_partials)[i] += d12;
            } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
              sum_d12 += d12;
            }
          }
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return dl_i = a_div_sum * diff * inv_l_i - inv_sum;
          if constexpr (l_is_vec) {
            partials<2>(ops_partials)[i] += dl_i;
          } else {
            sum_dl += dl_i;
          }
        }
      }
      if constexpr (!is_constant_all<T_shape>::value && a_is_vec) {
        partials<3>(ops_partials)[i] += inv(a_i) - l1p_sd;
      }
    }
    if constexpr (!a_is_vec) {
      logp -= (a_s + 1.0) * sum_l1p;
      if constexpr (!is_constant_all<T_shape>::value) {
        partials<3>(ops_partials)[0] += N * inv_a_s - sum_l1p;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += -sum_d12;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_d12;
    }
    if constexpr (!is_constant_all<T_scale>::value && !l_is_vec) {
      partials<2>(ops_partials)[0] += sum_dl;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));

  check_greater_or_equal(function, "Random variable", y_val, mu_val);
  check_positive_finite(function, "Scale parameter", lambda_val);
  check_positive_finite(function, "Shape parameter", alpha_val);

  if (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
    return 0.0;
  }

  const auto& log1p_scaled_diff = to_ref_if<!is_constant_all<T_shape>::value>(
      log1p((y_val - mu_val) / lambda_val));

  size_t N = max_size(y, mu, lambda, alpha);
  T_partials_return logp(0.0);
  if (include_summand<propto, T_shape>::value) {
    logp += sum(log(alpha_val)) * N / math::size(alpha);
  }
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log(lambda_val)) * N / math::size(lambda);
  }
  if (include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
    logp -= sum((alpha_val + 1.0) * log1p_scaled_diff);
  }

  auto ops_partials
      = make_partials_propagator(y_ref, mu_ref, lambda_ref, alpha_ref);

  if (!is_constant_all<T_y, T_loc, T_scale>::value) {
    const auto& inv_sum = to_ref_if<(!is_constant_all<T_y, T_loc>::value
                                     && !is_constant_all<T_scale>::value)>(
        inv(lambda_val + y_val - mu_val));
    const auto& alpha_div_sum
        = to_ref_if<(!is_constant_all<T_y, T_loc>::value
                     && !is_constant_all<T_scale>::value)>(alpha_val * inv_sum);
    if (!is_constant_all<T_y, T_loc>::value) {
      auto deriv_1_2 = to_ref_if<(!is_constant_all<T_y>::value
                                  && !is_constant_all<T_loc>::value)>(
          inv_sum + alpha_div_sum);
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = -deriv_1_2;
      }
      if (!is_constant_all<T_loc>::value) {
        partials<1>(ops_partials) = std::move(deriv_1_2);
      }
    }
    if (!is_constant_all<T_scale>::value) {
      edge<2>(ops_partials).partials_
          = alpha_div_sum * (y_val - mu_val) / lambda_val - inv_sum;
    }
  }
  if (!is_constant_all<T_shape>::value) {
    partials<3>(ops_partials) = inv(alpha_val) - log1p_scaled_diff;
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lpdf>(y, mu, lambda, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lpdf, propto>(
          [](const auto&... nico_a) { return pareto_type_2_lpdf<propto>(nico_a...); }, y, mu, lambda, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_type_2_lpdf<propto>(nico_a...); }(y, mu, lambda, alpha));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
inline return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lpdf(
    const T_y& y, const T_loc& mu, const T_scale& lambda,
    const T_shape& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to pareto_type_2_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale, T_shape>::value) {
    return pareto_type_2_lpdf<false>(y, mu, lambda, alpha);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale, T_shape> {
#endif

  return pareto_type_2_lpdf<false>(y, mu, lambda, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lpdf>(y, mu, lambda, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pareto_type_2_lpdf, false>(
          [](const auto&... nico_a) { return pareto_type_2_lpdf(nico_a...); }, y, mu, lambda, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(lambda), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pareto_type_2_lpdf(nico_a...); }(y, mu, lambda, alpha));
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
