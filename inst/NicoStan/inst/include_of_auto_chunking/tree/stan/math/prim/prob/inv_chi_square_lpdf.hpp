#ifndef STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_LPDF_HPP
#define STAN_MATH_PRIM_PROB_INV_CHI_SQUARE_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/promote_scalar.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/inv_chi_square_lpdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of an inverse chi-squared density for y with the specified
 * degrees of freedom parameter.
 * The degrees of freedom parameter must be greater than 0.
 * y must be greater than 0.
 *
 \f{eqnarray*}{
 y &\sim& \mbox{\sf{Inv-}}\chi^2_\nu \\
 \log (p (y \, |\, \nu)) &=& \log \left( \frac{2^{-\nu / 2}}{\Gamma (\nu / 2)}
 y^{- (\nu / 2 + 1)} \exp^{-1 / (2y)} \right) \\
 &=& - \frac{\nu}{2} \log(2) - \log (\Gamma (\nu / 2)) - (\frac{\nu}{2} + 1)
 \log(y) - \frac{1}{2y} \\ & & \mathrm{ where } \; y > 0 \f}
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
return_type_t<T_y, T_dof> inv_chi_square_lpdf(const T_y& y, const T_dof& nu) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/inv_chi_square_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, nu)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(nu)) {
      return ::nico::chunked_functions::inv_chi_square_lpdf_by_chunks<propto>(y, nu);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_chi_square_lpdf", static_cast<long>(max_size(y, nu)));
#endif

  using T_partials_return = partials_return_t<T_y, T_dof>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_nu_ref = ref_type_if_not_constant_t<T_dof>;
  static constexpr const char* function = "inv_chi_square_lpdf";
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
    using std::log;
    check_positive_finite(function, "Degrees of freedom parameter", nu_ref);
    check_not_nan(function, "Random variable", y_ref);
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
    if constexpr (!y_is_vec) {
      if (y_at(0) <= 0) {
        return LOG_ZERO;
      }
    } else {
      for (size_t i = 0, ny = stan::math::size(y); i < ny; i++) {
        if (y_at(i) <= 0) {
          return LOG_ZERO;
        }
      }
    }
    constexpr bool nu_is_vec = is_vector<T_dof>::value;
    auto ops_partials = make_partials_propagator(y_ref, nu_ref);
    const T_partials_return y_s = y_at(0);
    const T_partials_return nu_s = nu_at(0);
    const T_partials_return half_nu_s = 0.5 * nu_s;
    const T_partials_return log_y_s
        = !y_is_vec ? log(y_s) : T_partials_return(0.0);
    const T_partials_return inv_y_s
        = !y_is_vec ? inv(y_s) : T_partials_return(0.0);
    const T_partials_return lg_hnu_s
        = (!nu_is_vec && include_summand<propto, T_dof>::value)
              ? lgamma(half_nu_s)
              : T_partials_return(0.0);
    const T_partials_return dig_hnu_s
        = (!nu_is_vec && !is_constant_all<T_dof>::value)
              ? digamma(half_nu_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto, T_dof>::value && !nu_is_vec) {
      logp -= (nu_s * HALF_LOG_TWO + lg_hnu_s) * N;
    }
    if constexpr (include_summand<propto, T_y>::value && !y_is_vec) {
      logp -= 0.5 * inv_y_s * N;
    }
    T_partials_return sum_log_y(0.0);
    T_partials_return sum_inv_y(0.0);
    T_partials_return sum_dy(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return nu_i = nu_is_vec ? nu_at(i) : nu_s;
      const T_partials_return half_nu_i = nu_is_vec ? (0.5 * nu_i) : half_nu_s;
      const T_partials_return log_y_i = y_is_vec ? log(y_i) : log_y_s;
      if constexpr (nu_is_vec) {
        logp -= (half_nu_i + 1.0) * log_y_i;
        if constexpr (include_summand<propto, T_dof>::value) {
          logp -= nu_i * HALF_LOG_TWO + lgamma(half_nu_i);
        }
      } else {
        sum_log_y += log_y_i;
      }
      if constexpr (include_summand<propto, T_y>::value) {
        const T_partials_return inv_y_i = y_is_vec ? inv(y_i) : inv_y_s;
        if constexpr (y_is_vec) {
          sum_inv_y += inv_y_i;
        }
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i]
                += (0.5 * inv_y_i - half_nu_i - 1.0) * inv_y_i;
          } else {
            sum_dy += (0.5 * inv_y_s - half_nu_i - 1.0) * inv_y_s;
          }
        }
      }
      if constexpr (!is_constant_all<T_dof>::value && nu_is_vec) {
        partials<1>(ops_partials)[i]
            += -HALF_LOG_TWO - (digamma(half_nu_i) + log_y_i) * 0.5;
      }
    }
    if constexpr (!nu_is_vec) {
      logp -= (half_nu_s + 1.0) * sum_log_y;
      if constexpr (!is_constant_all<T_dof>::value) {
        const T_partials_return N_d = static_cast<T_partials_return>(N);
        partials<1>(ops_partials)[0]
            += -N_d * HALF_LOG_TWO - (N_d * dig_hnu_s + sum_log_y) * 0.5;
      }
    }
    if constexpr (include_summand<propto, T_y>::value && y_is_vec) {
      logp -= 0.5 * sum_inv_y;
    }
    if constexpr (include_summand<propto, T_y>::value
                  && !is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) nu_val = to_ref(as_value_column_array_or_scalar(nu_ref));

  check_positive_finite(function, "Degrees of freedom parameter", nu_val);
  check_not_nan(function, "Random variable", y_val);

  if (size_zero(y, nu)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_dof>::value) {
    return 0;
  }

  if (sum(promote_scalar<int>(y_val <= 0))) {
    return LOG_ZERO;
  }

  auto ops_partials = make_partials_propagator(y_ref, nu_ref);

  const auto& log_y = to_ref_if<!is_constant_all<T_dof>::value>(log(y_val));
  const auto& half_nu = to_ref(0.5 * nu_val);

  size_t N = max_size(y, nu);
  T_partials_return logp = -sum((half_nu + 1.0) * log_y);
  if (include_summand<propto, T_dof>::value) {
    logp -= (sum(nu_val) * HALF_LOG_TWO + sum(lgamma(half_nu))) * N
            / math::size(nu);
  }
  if (include_summand<propto, T_y>::value) {
    const auto& inv_y = to_ref_if<!is_constant_all<T_y>::value>(inv(y_val));
    logp -= 0.5 * sum(inv_y) * N / math::size(y);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = (0.5 * inv_y - half_nu - 1.0) * inv_y;
    }
  }

  if (!is_constant_all<T_dof>::value) {
    edge<1>(ops_partials).partials_
        = -HALF_LOG_TWO - (digamma(half_nu) + log_y) * 0.5;
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_lpdf>(y, nu)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_lpdf, propto>(
          [](const auto&... nico_a) { return inv_chi_square_lpdf<propto>(nico_a...); }, y, nu);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_chi_square_lpdf<propto>(nico_a...); }(y, nu));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_dof>
inline return_type_t<T_y, T_dof> inv_chi_square_lpdf(const T_y& y,
                                                     const T_dof& nu) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to inv_chi_square_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_dof>::value) {
    return inv_chi_square_lpdf<false>(y, nu);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_dof> {
#endif

  return inv_chi_square_lpdf<false>(y, nu);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(nu)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_lpdf>(y, nu)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_chi_square_lpdf, false>(
          [](const auto&... nico_a) { return inv_chi_square_lpdf(nico_a...); }, y, nu);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(nu)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_chi_square_lpdf(nico_a...); }(y, nu));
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
