#ifndef STAN_MATH_PRIM_PROB_RAYLEIGH_LPDF_HPP
#define STAN_MATH_PRIM_PROB_RAYLEIGH_LPDF_HPP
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
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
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

template <bool propto, typename T_y, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale>* = nullptr>
return_type_t<T_y, T_scale> rayleigh_lpdf(const T_y& y, const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/rayleigh_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::rayleigh_lpdf_by_chunks<propto>(y, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0; the stop in the every_call branch before)
  if constexpr (include_summand<propto, T_y, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rayleigh_lpdf",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(y),
                                                                           ::nico::chunked_functions::elements_of_an_operand(sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "rayleigh_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Scale parameter",
                         sigma);

  T_y_ref y_ref = y;
  T_sigma_ref sigma_ref = sigma;

//// (the block of staging before the one density design, kept and not compiled: it made N-sized partials on the
////  arena through make_partials_propagator during sampling)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_positive(function, "Scale parameter", sigma_ref);
    check_positive(function, "Random variable", y_ref);
    if (size_zero(y, sigma)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_scale>::value) {
      return 0.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, sigma_ref);
    const size_t N = max_size(y, sigma);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto sigma_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_sigma_ref>::value) return sigma_seq.val(idx);
      else return value_of(sigma_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = y_at(0);
    const T_partials_return inv_y_s
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_s)
                                                      : T_partials_return(0.0);
    const T_partials_return s_s = sigma_at(0);
    const T_partials_return inv_s_s = inv(s_s);
    const T_partials_return inv_s_sq_s = inv_s_s * inv_s_s;
    const T_partials_return log_s_s
        = (!s_is_vec && include_summand<propto, T_scale>::value)
              ? log(s_s)
              : T_partials_return(0.0);
    const T_partials_return log_y_s
        = (!y_is_vec && include_summand<propto, T_y>::value)
              ? log(y_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_scale>::value && !s_is_vec) {
      logp -= 2.0 * log_s_s * N;
    }
    if constexpr (include_summand<propto, T_y>::value && !y_is_vec) {
      logp += log_y_s * N;
    }
    T_partials_return sum_y_sq(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return s_i = s_is_vec ? sigma_at(i) : s_s;
      const T_partials_return inv_s_i = s_is_vec ? inv(s_i) : inv_s_s;
      if constexpr (s_is_vec) {
        const T_partials_return y_over_s = y_i * inv_s_i;
        logp -= 0.5 * y_over_s * y_over_s;
        if constexpr (include_summand<propto, T_scale>::value) {
          logp -= 2.0 * log(s_i);
        }
        if constexpr (!is_constant_all<T_y, T_scale>::value) {
          const T_partials_return sd_i = inv_s_i * y_over_s;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += inv(y_i) - sd_i;
            } else {
              sum_dy += inv_y_s - sd_i;
            }
          }
          if constexpr (!is_constant_all<T_scale>::value) {
            partials<1>(ops_partials)[i] += y_over_s * sd_i - 2.0 * inv_s_i;
          }
        }
      } else {
        sum_y_sq += y_i * y_i;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i] += inv(y_i) - y_i * inv_s_sq_s;
          } else {
            sum_dy += inv_y_s - y_s * inv_s_sq_s;
          }
        }
      }
      if constexpr (include_summand<propto, T_y>::value && y_is_vec) {
        logp += log(y_i);
      }
    }
    if constexpr (!s_is_vec) {
      const T_partials_return scaled_sq_sum = sum_y_sq * inv_s_sq_s;
      logp -= 0.5 * scaled_sq_sum;
      if constexpr (!is_constant_all<T_scale>::value) {
        partials<1>(ops_partials)[0] += (scaled_sq_sum - 2.0 * N) * inv_s_s;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_positive(function, "Scale parameter", sigma_val);
  check_positive(function, "Random variable", y_val);

  if (size_zero(y, sigma)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_scale>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_y, T_scale>::value>(inv(sigma_val));
  const auto& y_over_sigma
      = to_ref_if<!is_constant_all<T_y, T_scale>::value>(y_val * inv_sigma);

  size_t N = max_size(y, sigma);
  T_partials_return logp = -0.5 * sum(square(y_over_sigma));
  if (include_summand<propto, T_scale>::value) {
    logp -= 2.0 * sum(log(sigma_val)) * N / math::size(sigma);
  }
  if (include_summand<propto, T_y>::value) {
    logp += sum(log(y_val)) * N / math::size(y);
  }

  if (!is_constant_all<T_y, T_scale>::value) {
    const auto& scaled_diff = to_ref_if<(!is_constant_all<T_y>::value
                                         && !is_constant_all<T_scale>::value)>(
        inv_sigma * y_over_sigma);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = inv(y_val) - scaled_diff;
    }
    if (!is_constant_all<T_scale>::value) {
      edge<1>(ops_partials).partials_
          = y_over_sigma * scaled_diff - 2.0 * inv_sigma;
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lpdf>(y, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lpdf, propto>(
          [](const auto&... nico_a) { return rayleigh_lpdf<propto>(nico_a...); }, y, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rayleigh_lpdf<propto>(nico_a...); }(y, sigma));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_scale>
inline return_type_t<T_y, T_scale> rayleigh_lpdf(const T_y& y,
                                                 const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to rayleigh_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale>::value) {
    return rayleigh_lpdf<false>(y, sigma);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale> {
#endif

  return rayleigh_lpdf<false>(y, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lpdf>(y, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lpdf, false>(
          [](const auto&... nico_a) { return rayleigh_lpdf(nico_a...); }, y, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rayleigh_lpdf(nico_a...); }(y, sigma));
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
