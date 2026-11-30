#ifndef STAN_MATH_PRIM_PROB_NORMAL_SUFFICIENT_LPDF_HPP
#define STAN_MATH_PRIM_PROB_NORMAL_SUFFICIENT_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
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
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/prob/normal_lpdf.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the normal density for the specified scalar(s) given
 * the specified mean(s) and deviation(s).
 * y, s_squared, mu, or sigma can each be either
 * a scalar, a std vector or Eigen vector.
 * n can be either a single int or an std vector of ints.
 * Any vector inputs must be the same length.
 *
 * <p>The result log probability is defined to be the sum of the
 * log probabilities for each observation/mean/deviation triple.
 *
 * @tparam T_y type of sample average parameter
 * @tparam T_s type of sample squared errors parameter
 * @tparam T_n type of sample size parameter
 * @tparam T_loc type of location parameter
 * @tparam T_scale type of scale parameter
 *
 * @param y_bar (Sequence of) scalar(s) (sample average(s)).
 * @param s_squared (Sequence of) sum(s) of sample squared errors
 * @param n_obs (Sequence of) sample size(s)
 * @param mu (Sequence of) location parameter(s)
 * for the normal distribution.
 * @param sigma (Sequence of) scale parameters for the normal
 * distribution.
 * @return The log of the product of the densities.
 * @throw std::domain_error if either n or sigma are not positive,
 * if s_squared is negative or if any parameter is not finite.
 */
template <bool propto, typename T_y, typename T_s, typename T_n, typename T_loc,
          typename T_scale>
return_type_t<T_y, T_s, T_loc, T_scale> normal_sufficient_lpdf(
    const T_y& y_bar, const T_s& s_squared, const T_n& n_obs, const T_loc& mu,
    const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/normal_sufficient_lpdf.hpp: rows more than min(50, chunk_size); the
  ////  counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_s, T_loc, T_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y_bar, s_squared, n_obs, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_bar)
        && ::nico::chunked_functions::rows_are_read_by_chunks(s_squared)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::normal_sufficient_lpdf_by_chunks<propto>(y_bar, s_squared, n_obs, mu, sigma);
    }
  }
  //// (cut WB10 b: the stop inside the body, as gumbel_lpdf's, so a call another route below takes is never stopped,
  ////  and under stock's own include_summand test, so a propto all-data call returns 0; the stop before it stood here)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_s, T_loc, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (include_summand<propto, T_y, T_s, T_loc, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("normal_sufficient_lpdf",
                                                                  static_cast<long>(max_size(y_bar, s_squared, n_obs, mu, sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_s, T_n, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_s_ref = ref_type_if_not_constant_t<T_s>;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "normal_sufficient_lpdf";
  check_consistent_sizes(function, "Location parameter sufficient statistic",
                         y_bar, "Scale parameter sufficient statistic",
                         s_squared, "Number of observations", n_obs,
                         "Location parameter", mu, "Scale parameter", sigma);

  T_y_ref y_ref = y_bar;
  T_s_ref s_squared_ref = s_squared;
  T_n_ref n_obs_ref = n_obs;
  T_mu_ref mu_ref = mu;
  T_sigma_ref sigma_ref = sigma;

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) s_squared_val
      = to_ref(as_value_column_array_or_scalar(s_squared_ref));
  decltype(auto) n_obs_val_int
      = to_ref(as_value_column_array_or_scalar(n_obs_ref));
  decltype(auto) n_obs_val = to_ref(
      promote_scalar<double>(as_value_column_array_or_scalar(n_obs_ref)));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_finite(function, "Location parameter sufficient statistic", y_val);
  check_finite(function, "Scale parameter sufficient statistic", s_squared_val);
  check_nonnegative(function, "Scale parameter sufficient statistic",
                    s_squared_val);
  check_positive_finite(function, "Number of observations", n_obs_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive_finite(function, "Scale parameter", sigma_val);

  if (size_zero(y_bar, s_squared, n_obs, mu, sigma)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_s, T_loc, T_scale>::value) {
    return 0.0;
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()) {
    using std::log;
    const size_t N = max_size(y_bar, s_squared, n_obs, mu, sigma);
    scalar_seq_view<decltype(y_val)> y_seq(y_val);
    scalar_seq_view<decltype(s_squared_val)> s_seq(s_squared_val);
    scalar_seq_view<decltype(n_obs_val)> n_seq(n_obs_val);
    scalar_seq_view<decltype(mu_val)> mu_seq(mu_val);
    scalar_seq_view<decltype(sigma_val)> sigma_seq(sigma_val);
    T_partials_return logp(0.0);
    auto ops_partials
        = make_partials_propagator(y_ref, s_squared_ref, mu_ref, sigma_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool s_is_vec = is_vector<T_s>::value;
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_seq[0] : T_partials_return(0.0);
    const T_partials_return s_s = !s_is_vec ? s_seq[0] : T_partials_return(0.0);
    const T_partials_return n_s = !n_is_vec ? n_seq[0] : T_partials_return(0.0);
    const T_partials_return mu_s
        = !mu_is_vec ? mu_seq[0] : T_partials_return(0.0);
    const T_partials_return sig_scalar
        = !sig_is_vec ? sigma_seq[0] : T_partials_return(1.0);
    const T_partials_return inv_sig_s
        = !sig_is_vec ? inv(sig_scalar) : T_partials_return(0.0);
    const T_partials_return inv_sig_sq_s = inv_sig_s * inv_sig_s;
    const T_partials_return log_sig_scalar
        = (!sig_is_vec && include_summand<propto, T_scale>::value)
              ? log(sig_scalar)
              : T_partials_return(0.0);
    T_partials_return sum_dy(0.0), sum_ds(0.0), sum_dmu(0.0), sum_dsig(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_seq[i] : y_s;
      const T_partials_return s_i = s_is_vec ? s_seq[i] : s_s;
      const T_partials_return n_i = n_is_vec ? n_seq[i] : n_s;
      const T_partials_return mu_i = mu_is_vec ? mu_seq[i] : mu_s;
      const T_partials_return sig_i = sig_is_vec ? sigma_seq[i] : sig_scalar;
      const T_partials_return inv_sig = sig_is_vec ? inv(sig_i) : inv_sig_s;
      const T_partials_return inv_sig_sq
          = sig_is_vec ? (inv_sig * inv_sig) : inv_sig_sq_s;
      const T_partials_return diff_i = mu_i - y_i;
      const T_partials_return cons_i = s_i + n_i * diff_i * diff_i;
      const T_partials_return cons_inv_sig_sq = cons_i * inv_sig_sq;
      logp -= 0.5 * cons_inv_sig_sq;
      if constexpr (include_summand<propto>::value) {
        logp += NEG_LOG_SQRT_TWO_PI * n_i;
      }
      if constexpr (include_summand<propto, T_scale>::value) {
        const T_partials_return log_sig_i
            = sig_is_vec ? log(sig_i) : log_sig_scalar;
        logp -= n_i * log_sig_i;
      }
      if constexpr (!is_constant_all<T_y, T_loc>::value) {
        const T_partials_return cd_i = (n_i * inv_sig_sq) * diff_i;
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) partials<2>(ops_partials)[i] += -cd_i;
          else sum_dmu += -cd_i;
        }
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += cd_i;
          else sum_dy += cd_i;
        }
      }
      if constexpr (!is_constant_all<T_s>::value) {
        const T_partials_return ds = -0.5 * inv_sig_sq;
        if constexpr (s_is_vec) partials<1>(ops_partials)[i] += ds;
        else if constexpr (sig_is_vec) sum_ds += ds;
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        const T_partials_return dsig = (cons_inv_sig_sq - n_i) * inv_sig;
        if constexpr (sig_is_vec) partials<3>(ops_partials)[i] += dsig;
        else sum_dsig += dsig;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += sum_dy;
    }
    if constexpr (!is_constant_all<T_s>::value && !s_is_vec) {
      if constexpr (!sig_is_vec) {
        partials<1>(ops_partials)[0]
            += -0.5 * static_cast<T_partials_return>(N) * inv_sig_sq_s;
      } else {
        partials<1>(ops_partials)[0] += sum_ds;
      }
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<2>(ops_partials)[0] += sum_dmu;
    }
    if constexpr (!is_constant_all<T_scale>::value && !sig_is_vec) {
      partials<3>(ops_partials)[0] += sum_dsig;
    }
    return ops_partials.build(logp);
  }
#endif

  const auto& sigma_squared
      = to_ref_if<!is_constant_all<T_y, T_loc, T_s, T_scale>::value>(
          square(sigma_val));
  const auto& diff = to_ref(mu_val - y_val);
  const auto& cons_expr = to_ref_if<!is_constant_all<T_scale>::value>(
      s_squared_val + n_obs_val * diff * diff);

  size_t N = max_size(y_bar, s_squared, n_obs, mu, sigma);
  T_partials_return logp = -sum(cons_expr / (2 * sigma_squared));
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * sum(n_obs_val) * N / math::size(n_obs);
  }
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(n_obs_val * log(sigma_val)) * N / max_size(n_obs, sigma);
  }

  auto ops_partials
      = make_partials_propagator(y_ref, s_squared_ref, mu_ref, sigma_ref);
  if (!is_constant_all<T_y, T_loc>::value) {
    auto common_derivative = to_ref_if<(!is_constant_all<T_loc>::value
                                        && !is_constant_all<T_y>::value)>(
        N / max_size(y_bar, mu, n_obs, sigma) * n_obs_val / sigma_squared
        * diff);
    if (!is_constant_all<T_loc>::value) {
      partials<2>(ops_partials) = -common_derivative;
    }
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = std::move(common_derivative);
    }
  }
  if (!is_constant_all<T_s>::value) {
    using T_sigma_value_scalar = scalar_type_t<decltype(sigma_val)>;
    using T_sigma_value_vector
        = Eigen::Array<T_sigma_value_scalar, -1, 1>;
    if (is_vector<T_scale>::value) {
      edge<1>(ops_partials).partials_
          = -0.5 / forward_as<T_sigma_value_vector>(sigma_squared);
    } else {
      if (is_vector<T_s>::value) {
        partials<1>(ops_partials) = T_sigma_value_vector::Constant(
            N, -0.5 / forward_as<T_sigma_value_scalar>(sigma_squared));
      } else {
        forward_as<internal::broadcast_array<T_partials_return>>(
            partials<1>(ops_partials))
            = -0.5 / sigma_squared * N / math::size(sigma);
      }
    }
  }
  if (!is_constant_all<T_scale>::value) {
    edge<3>(ops_partials).partials_
        = (cons_expr / sigma_squared - n_obs_val) / sigma_val;
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y_bar), decltype(s_squared), decltype(n_obs), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_sufficient_lpdf>(y_bar, s_squared, n_obs, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_sufficient_lpdf, propto>(
          [](const auto&... nico_a) { return normal_sufficient_lpdf<propto>(nico_a...); }, y_bar, s_squared, n_obs, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y_bar), decltype(s_squared), decltype(n_obs), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_sufficient_lpdf<propto>(nico_a...); }(y_bar, s_squared, n_obs, mu, sigma));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_s, typename T_n, typename T_loc,
          typename T_scale>
inline return_type_t<T_y, T_s, T_loc, T_scale> normal_sufficient_lpdf(
    const T_y& y_bar, const T_s& s_squared, const T_n& n_obs, const T_loc& mu,
    const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_s, T_loc, T_scale>::value
                && ::nico::chunked_functions::is_plain_integers_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y_bar, s_squared, n_obs, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y_bar)
        && ::nico::chunked_functions::rows_are_read_by_chunks(s_squared)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::normal_sufficient_lpdf_by_chunks<false>(y_bar, s_squared, n_obs, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_s, T_loc, T_scale> {
#endif

  return normal_sufficient_lpdf<false>(y_bar, s_squared, n_obs, mu, sigma);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y_bar), decltype(s_squared), decltype(n_obs), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_sufficient_lpdf>(y_bar, s_squared, n_obs, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_sufficient_lpdf, false>(
          [](const auto&... nico_a) { return normal_sufficient_lpdf(nico_a...); }, y_bar, s_squared, n_obs, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y_bar), decltype(s_squared), decltype(n_obs), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_sufficient_lpdf(nico_a...); }(y_bar, s_squared, n_obs, mu, sigma));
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
