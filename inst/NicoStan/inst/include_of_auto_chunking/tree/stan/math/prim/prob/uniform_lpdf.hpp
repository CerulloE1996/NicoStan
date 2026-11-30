#ifndef STAN_MATH_PRIM_PROB_UNIFORM_LPDF_HPP
#define STAN_MATH_PRIM_PROB_UNIFORM_LPDF_HPP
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
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of a uniform density for the given
 * y, lower, and upper bound.
 *
 \f{eqnarray*}{
 y &\sim& \mbox{\sf{U}}(\alpha, \beta) \\
 \log (p (y \, |\, \alpha, \beta)) &=& \log \left( \frac{1}{\beta-\alpha}
 \right) \\
 &=& \log (1) - \log (\beta - \alpha) \\
 &=& -\log (\beta - \alpha) \\
 & & \mathrm{ where } \; y \in [\alpha, \beta], \log(0) \; \mathrm{otherwise}
 \f}
 *
 * @tparam T_y type of scalar
 * @tparam T_low type of lower bound
 * @tparam T_high type of upper bound
 * @param y A scalar variable.
 * @param alpha Lower bound.
 * @param beta Upper bound.
 * @throw std::invalid_argument if the lower bound is greater than
 *    or equal to the lower bound
 */
template <bool propto, typename T_y, typename T_low, typename T_high,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_low, T_high>* = nullptr>
return_type_t<T_y, T_low, T_high> uniform_lpdf(const T_y& y, const T_low& alpha,
                                               const T_high& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/uniform_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_low, T_high>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::uniform_lpdf_by_chunks<propto>(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_low, T_high> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_low, T_high>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("uniform_lpdf", std::max(ncf::elements_of_an_operand(y),
                                                                     std::max(ncf::elements_of_an_operand(alpha),
                                                                              ncf::elements_of_an_operand(beta))));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_low, T_high>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_low>;
  using T_beta_ref = ref_type_if_not_constant_t<T_high>;
  static constexpr const char* function = "uniform_lpdf";
  check_consistent_sizes(function, "Random variable", y,
                         "Lower bound parameter", alpha,
                         "Upper bound parameter", beta);

  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;

#if 0
  //// (the earlier whole-vector block, switched off and kept: its partials, N of them, were made through
  ////  make_partials_propagator during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Lower bound parameter", alpha_ref);
    check_finite(function, "Upper bound parameter", beta_ref);
    check_greater(function, "Upper bound parameter", beta_ref, alpha_ref);
    if (size_zero(y, alpha, beta)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_low, T_high>::value) {
      return 0.0;
    }
    const size_t N = max_size(y, alpha, beta);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_alpha_ref>> alpha_seq(alpha_ref);
    scalar_seq_view<std::decay_t<T_beta_ref>> beta_seq(beta_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto alpha_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_alpha_ref>::value) return alpha_seq.val(idx);
      else return value_of(alpha_seq[idx]);
    };
    auto beta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_beta_ref>::value) return beta_seq.val(idx);
      else return value_of(beta_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_low>::value;
    constexpr bool b_is_vec = is_vector<T_high>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return y_s
        = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return a_s
        = !a_is_vec ? alpha_at(0) : T_partials_return(0.0);
    const T_partials_return b_s
        = !b_is_vec ? beta_at(0) : T_partials_return(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
      const T_partials_return b_i = b_is_vec ? beta_at(i) : b_s;
      if (y_i < a_i || b_i < y_i) {
        return LOG_ZERO;
      }
    }
    T_partials_return logp(0.0);
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    if constexpr (ab_scalar) {
      const T_partials_return diff = b_s - a_s;
      if constexpr (include_summand<propto, T_low, T_high>::value) {
        logp -= log(diff) * N;
      }
      if constexpr (!is_constant_all<T_low, T_high>::value) {
        const T_partials_return inv_diff = inv(diff);
        if constexpr (!is_constant_all<T_high>::value) {
          partials<2>(ops_partials)[0] += -inv_diff * N;
        }
        if constexpr (!is_constant_all<T_low>::value) {
          partials<1>(ops_partials)[0] += inv_diff * N;
        }
      }
    } else {
      T_partials_return sum_inv_diff(0.0);
      for (size_t i = 0; i < N; i++) {
        const T_partials_return a_i = a_is_vec ? alpha_at(i) : a_s;
        const T_partials_return b_i = b_is_vec ? beta_at(i) : b_s;
        const T_partials_return diff = b_i - a_i;
        if constexpr (include_summand<propto, T_low, T_high>::value) {
          logp -= log(diff);
        }
        if constexpr (!is_constant_all<T_low, T_high>::value) {
          const T_partials_return inv_diff = inv(diff);
          if constexpr (!is_constant_all<T_high>::value && b_is_vec) {
            partials<2>(ops_partials)[i] += -inv_diff;
          }
          if constexpr (!is_constant_all<T_low>::value && a_is_vec) {
            partials<1>(ops_partials)[i] += inv_diff;
          }
          if constexpr ((!is_constant_all<T_low>::value && !a_is_vec)
                        || (!is_constant_all<T_high>::value && !b_is_vec)) {
            sum_inv_diff += inv_diff;
          }
        }
      }
      if constexpr (!is_constant_all<T_low>::value && !a_is_vec) {
        partials<1>(ops_partials)[0] += sum_inv_diff;
      }
      if constexpr (!is_constant_all<T_high>::value && !b_is_vec) {
        partials<2>(ops_partials)[0] += -sum_inv_diff;
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) alpha_val = to_ref(as_value_column_array_or_scalar(alpha_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Lower bound parameter", alpha_val);
  check_finite(function, "Upper bound parameter", beta_val);
  check_greater(function, "Upper bound parameter", beta_val, alpha_val);

  if (size_zero(y, alpha, beta)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_low, T_high>::value) {
    return 0.0;
  }

  if (sum(promote_scalar<int>(y_val < alpha_val))
      || sum(promote_scalar<int>(beta_val < y_val))) {
    return LOG_ZERO;
  }

  T_partials_return logp = 0;
  size_t N = max_size(y, alpha, beta);
  if (include_summand<propto, T_low, T_high>::value) {
    logp -= sum(log(beta_val - alpha_val)) * N / max_size(alpha, beta);
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  if (!is_constant_all<T_low, T_high>::value) {
    auto inv_beta_minus_alpha = to_ref_if<(!is_constant_all<T_high>::value
                                           && !is_constant_all<T_low>::value)>(
        inv(beta_val - alpha_val));
    if (!is_constant_all<T_high>::value) {
      if (is_vector<T_y>::value && !is_vector<T_low>::value
          && !is_vector<T_high>::value) {
        partials<2>(ops_partials) = -inv_beta_minus_alpha * math::size(y);
      } else {
        partials<2>(ops_partials) = -inv_beta_minus_alpha;
      }
    }
    if (!is_constant_all<T_low>::value) {
      if (is_vector<T_y>::value && !is_vector<T_low>::value
          && !is_vector<T_high>::value) {
        partials<1>(ops_partials) = inv_beta_minus_alpha * math::size(y);
      } else {
        partials<1>(ops_partials) = std::move(inv_beta_minus_alpha);
      }
    }
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_lpdf, propto>(
          [](const auto&... nico_a) { return uniform_lpdf<propto>(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return uniform_lpdf<propto>(nico_a...); }(y, alpha, beta));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_low, typename T_high>
inline return_type_t<T_y, T_low, T_high> uniform_lpdf(const T_y& y,
                                                      const T_low& alpha,
                                                      const T_high& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_low, T_high> {
#endif

  return uniform_lpdf<false>(y, alpha, beta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_lpdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_lpdf, false>(
          [](const auto&... nico_a) { return uniform_lpdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return uniform_lpdf(nico_a...); }(y, alpha, beta));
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
