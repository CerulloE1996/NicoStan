#ifndef STAN_MATH_PRIM_PROB_CHI_SQUARE_LPDF_HPP
#define STAN_MATH_PRIM_PROB_CHI_SQUARE_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/chi_square_lpdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of a chi-squared density for y with the specified
 * degrees of freedom parameter.
 * The degrees of freedom parameter must be greater than 0.
 * y must be greater than or equal to 0.
 *
 \f{eqnarray*}{
 y &\sim& \chi^2_\nu \\
 \log (p (y \, |\, \nu)) &=& \log \left( \frac{2^{-\nu / 2}}{\Gamma (\nu / 2)}
 y^{\nu / 2 - 1} \exp^{- y / 2} \right) \\
 &=& - \frac{\nu}{2} \log(2) - \log (\Gamma (\nu / 2)) + (\frac{\nu}{2} - 1)
 \log(y) - \frac{y}{2} \\ & & \mathrm{ where } \; y \ge 0 \f}
 *
 * @tparam T_y type of scalar
 * @tparam T_dof type of degrees of freedom
 * @param y A scalar variable.
 * @param nu Degrees of freedom.
 * @throw std::domain_error if nu is not greater than or equal to 0
 * @throw std::domain_error if y is not greater than or equal to 0.
 */
template <bool propto, typename T_y, typename T_dof,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_dof>* = nullptr>
return_type_t<T_y, T_dof> chi_square_lpdf(const T_y& y, const T_dof& nu) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/chi_square_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)) {
      return ::nico::chunked_functions::chi_square_lpdf_by_chunks<propto>(y, nu);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("chi_square_lpdf", static_cast<long>(max_size(y, nu)));
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof> {
#endif

  using T_partials_return = partials_return_t<T_y, T_dof>;
  using T_partials_array = Eigen::Array<T_partials_return, -1, 1>;
  using std::log;
  static constexpr const char* function = "chi_square_lpdf";
  using T_y_ref = ref_type_t<T_y>;
  using T_nu_ref = ref_type_t<T_dof>;
  check_consistent_sizes(function, "Random variable", y,
                         "Degrees of freedom parameter", nu);
  T_y_ref y_ref = y;
  T_nu_ref nu_ref = nu;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
    if (size_zero(y, nu)) {
      return 0;
    }
    if constexpr (!include_summand<propto, T_y, T_dof>::value) {
      return 0;
    }
    const size_t N = max_size(y, nu);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_nu_ref>> nu_seq(nu_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto nu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_nu_ref>::value) return nu_seq.val(idx);
      else return value_of(nu_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    T_partials_return logp(0.0);
    auto ops_partials = make_partials_propagator(y_ref, nu_ref);
    const T_partials_return y_scalar = y_at(0);
    const T_partials_return inv_y_scalar
        = (!y_is_vec && !is_constant_all<T_y>::value) ? inv(y_scalar)
                                                      : T_partials_return(0.0);
    const T_partials_return nu_scalar = nu_at(0);
    const T_partials_return half_nu_scalar = 0.5 * nu_scalar;
    const T_partials_return lgamma_half_nu_scalar
        = (!nu_is_vec && include_summand<propto, T_dof>::value)
              ? lgamma(half_nu_scalar)
              : T_partials_return(0.0);
    const T_partials_return digamma_half_nu_scalar
        = (!nu_is_vec && !is_constant_all<T_dof>::value)
              ? digamma(half_nu_scalar)
              : T_partials_return(0.0);
    const T_partials_return log_y_scalar
        = !y_is_vec ? log(y_scalar) : T_partials_return(0.0);
    if constexpr (include_summand<propto, T_dof>::value && !nu_is_vec) {
      logp -= (nu_scalar * HALF_LOG_TWO + lgamma_half_nu_scalar) * N;
    }
    if constexpr (include_summand<propto, T_y>::value && !y_is_vec) {
      logp -= 0.5 * y_scalar * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_y(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_scalar;
      const T_partials_return nu_i = nu_is_vec ? nu_at(i) : nu_scalar;
      const T_partials_return half_nu_i
          = nu_is_vec ? (0.5 * nu_i) : half_nu_scalar;
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_scalar;
      if constexpr (nu_is_vec) {
        if constexpr (include_summand<propto, T_dof>::value) {
          logp -= nu_i * HALF_LOG_TWO + lgamma(half_nu_i);
        }
        logp += (half_nu_i - 1.0) * log_y_i;
      } else {
        sum_log_y += log_y_i;
      }
      if constexpr (include_summand<propto, T_y>::value && y_is_vec) {
        sum_y += y_i;
      }
      if constexpr (!is_constant_all<T_y>::value) {
        if constexpr (y_is_vec) {
          partials<0>(ops_partials)[i] += (half_nu_i - 1.0) / y_i - 0.5;
        } else {
          sum_dy += (half_nu_i - 1.0) * inv_y_scalar - 0.5;
        }
      }
      if constexpr (!is_constant_all<T_dof>::value && nu_is_vec) {
        partials<1>(ops_partials)[i]
            += (log_y_i - digamma(half_nu_i)) * 0.5 - HALF_LOG_TWO;
      }
    }
    if constexpr (!nu_is_vec) {
      logp += (half_nu_scalar - 1.0) * sum_log_y;
      if constexpr (!is_constant_all<T_dof>::value) {
        partials<1>(ops_partials)[0]
            += (sum_log_y - N * digamma_half_nu_scalar) * 0.5 - N * HALF_LOG_TWO;
      }
    }
    if constexpr (include_summand<propto, T_y>::value && y_is_vec) {
      logp -= 0.5 * sum_y;
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) nu_val = to_ref(as_value_column_array_or_scalar(nu_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Degrees of freedom parameter", nu_val);

  if (size_zero(y, nu)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_dof>::value) {
    return 0;
  }

  size_t N = max_size(y, nu);
  const auto& log_y = to_ref_if<!is_constant_all<T_dof>::value>(log(y_val));
  const auto& half_nu = to_ref(0.5 * nu_val);

  T_partials_return logp(0);
  if (include_summand<propto, T_dof>::value) {
    logp -= sum(nu_val * HALF_LOG_TWO + lgamma(half_nu)) * N / math::size(nu);
  }
  logp += sum((half_nu - 1.0) * log_y);

  if (include_summand<propto, T_y>::value) {
    logp -= 0.5 * sum(y_val) * N / math::size(y);
  }

  auto ops_partials = make_partials_propagator(y_ref, nu_ref);
  if (!is_constant_all<T_y>::value) {
    partials<0>(ops_partials) = (half_nu - 1.0) / y_val - 0.5;
  }
  if (!is_constant_all<T_dof>::value) {
    if (is_vector<T_dof>::value) {
      partials<1>(ops_partials) = forward_as<T_partials_array>(
          (log_y - digamma(half_nu)) * 0.5 - HALF_LOG_TWO);
    } else {
      partials<1>(ops_partials)[0]
          = sum(log_y - digamma(half_nu)) * 0.5 - HALF_LOG_TWO * N;
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chi_square_lpdf>(y, nu)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chi_square_lpdf, propto>(
          [](const auto&... nico_a) { return chi_square_lpdf<propto>(nico_a...); }, y, nu);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return chi_square_lpdf<propto>(nico_a...); }(y, nu));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof>
inline return_type_t<T_y, T_dof> chi_square_lpdf(const T_y& y,
                                                 const T_dof& nu) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to chi_square_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof>::value) {
    return chi_square_lpdf<false>(y, nu);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof> {
#endif

  return chi_square_lpdf<false>(y, nu);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chi_square_lpdf>(y, nu)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_chi_square_lpdf, false>(
          [](const auto&... nico_a) { return chi_square_lpdf(nico_a...); }, y, nu);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return chi_square_lpdf(nico_a...); }(y, nu));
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
