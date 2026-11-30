#ifndef STAN_MATH_PRIM_PROB_NORMAL_LPDF_HPP
#define STAN_MATH_PRIM_PROB_NORMAL_LPDF_HPP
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
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * The log of the normal density for the specified scalar(s) given
 * the specified mean(s) and deviation(s). y, mu, or sigma can
 * each be either a scalar or a vector. Any vector inputs
 * must be the same length.
 *
 * <p>The result log probability is defined to be the sum of the
 * log probabilities for each observation/mean/deviation triple.
 *
 * @tparam T_y type of scalar
 * @tparam T_loc type of location parameter
 * @tparam T_scale type of scale parameter
 * @param y (Sequence of) scalar(s).
 * @param mu (Sequence of) location parameter(s)
 * for the normal distribution.
 * @param sigma (Sequence of) scale parameters for the normal distribution.
 * @return The log of the product of the densities.
 * @throw std::domain_error if the scale is not positive.
 */
template <bool propto, typename T_y, typename T_loc, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_loc, T_scale>* = nullptr>
inline return_type_t<T_y, T_loc, T_scale> normal_lpdf(T_y&& y, T_loc&& mu,
                                                      T_scale&& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/normal_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::normal_lpdf_by_chunks<propto>(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("normal_lpdf", std::max(ncf::elements_of_an_operand(y),
                                                                    std::max(ncf::elements_of_an_operand(mu),
                                                                             ncf::elements_of_an_operand(sigma))));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "normal_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", sigma);
  T_y_ref y_ref = std::forward<T_y>(y);
  T_mu_ref mu_ref = std::forward<T_loc>(mu);
  T_sigma_ref sigma_ref = std::forward<T_scale>(sigma);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (the block of before the one density design, left here unused: one loop over every row, its partials in a
  ////  partials_propagator on the arena, N of them each gradient; never defined, so never compiled)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log;
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_positive(function, "Scale parameter", sigma_ref);
    if (size_zero(y_ref, mu_ref, sigma_ref)) {
      return 0.0;
    }
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
      return 0.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);
    const size_t N = max_size(y_ref, mu_ref, sigma_ref);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_sigma_ref>> sigma_seq(sigma_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) {
        return y_seq.val(idx);
      } else {
        return value_of(y_seq[idx]);
      }
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) {
        return mu_seq.val(idx);
      } else {
        return value_of(mu_seq[idx]);
      }
    };
    auto sigma_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_sigma_ref>::value) {
        return sigma_seq.val(idx);
      } else {
        return value_of(sigma_seq[idx]);
      }
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool sig_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return sig_scalar = sigma_at(0);
    const T_partials_return inv_sig_scalar = inv(sig_scalar);
    const T_partials_return log_sig_scalar
        = (!sig_is_vec && include_summand<propto, T_scale>::value)
              ? log(sig_scalar)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto>::value) {
      logp += NEG_LOG_SQRT_TWO_PI * N;
    }
    if constexpr (include_summand<propto, T_scale>::value && !sig_is_vec) {
      logp -= log_sig_scalar * N;
    }
    T_partials_return y_sc_sq_sum(0.0);
    T_partials_return sd_sum(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return sig_i
          = sig_is_vec ? sigma_at(i) : sig_scalar;
      const T_partials_return inv_sig_i
          = sig_is_vec ? inv(sig_i) : inv_sig_scalar;
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return y_sc = (y_i - mu_i) * inv_sig_i;
      const T_partials_return y_sc_sq = y_sc * y_sc;
      y_sc_sq_sum += y_sc_sq;
      if constexpr (include_summand<propto, T_scale>::value && sig_is_vec) {
        logp -= log(sig_i);
      }
      if constexpr (!is_constant_all<T_y, T_loc>::value) {
        if constexpr (!sig_is_vec && (!y_is_vec || !mu_is_vec)
                      && (is_constant_all<T_y>::value || !y_is_vec)
                      && (is_constant_all<T_loc>::value || !mu_is_vec)) {
          sd_sum += y_sc;
        } else {
          const T_partials_return sd_i = inv_sig_i * y_sc;
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) {
              partials<0>(ops_partials)[i] += -sd_i;
            } else {
              sd_sum += sd_i;
            }
          }
          if constexpr (!is_constant_all<T_loc>::value) {
            if constexpr (mu_is_vec) {
              partials<1>(ops_partials)[i] += sd_i;
            } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
              sd_sum += sd_i;
            }
          }
        }
      }
      if constexpr (!is_constant_all<T_scale>::value && sig_is_vec) {
        partials<2>(ops_partials)[i] += inv_sig_i * (y_sc_sq - 1.0);
      }
    }
    logp -= 0.5 * y_sc_sq_sum;
    if constexpr (!is_constant_all<T_y, T_loc>::value) {
      if constexpr (!sig_is_vec && (!y_is_vec || !mu_is_vec)
                    && (is_constant_all<T_y>::value || !y_is_vec)
                    && (is_constant_all<T_loc>::value || !mu_is_vec)) {
        const T_partials_return sd_tot = inv_sig_scalar * sd_sum;
        if constexpr (!is_constant_all<T_y>::value) {
          partials<0>(ops_partials)[0] += -sd_tot;
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          partials<1>(ops_partials)[0] += sd_tot;
        }
      } else {
        if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
          partials<0>(ops_partials)[0] += -sd_sum;
        }
        if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
          partials<1>(ops_partials)[0] += sd_sum;
        }
      }
    }
    if constexpr (!is_constant_all<T_scale>::value && !sig_is_vec) {
      partials<2>(ops_partials)[0] += inv_sig_scalar * (y_sc_sq_sum - N);
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_not_nan(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_positive(function, "Scale parameter", sigma_val);

  if (size_zero(y_ref, mu_ref, sigma_ref)) {
    return 0.0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale>::value) {
    return 0.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_y, T_scale, T_loc>::value>(inv(sigma_val));
  const auto& y_scaled = to_ref((y_val - mu_val) * inv_sigma);
  const auto& y_scaled_sq
      = to_ref_if<!is_constant_all<T_scale>::value>(y_scaled * y_scaled);

  size_t N = max_size(y_ref, mu_ref, sigma_ref);
  T_partials_return logp = -0.5 * sum(y_scaled_sq);
  if (include_summand<propto>::value) {
    logp += NEG_LOG_SQRT_TWO_PI * N;
  }
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log(sigma_val)) * N / math::size(sigma);
  }

  if (!is_constant_all<T_y, T_scale, T_loc>::value) {
    auto scaled_diff = to_ref_if<!is_constant_all<T_y>::value
                                     + !is_constant_all<T_scale>::value
                                     + !is_constant_all<T_loc>::value
                                 >= 2>(inv_sigma * y_scaled);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -scaled_diff;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials) = inv_sigma * y_scaled_sq - inv_sigma;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = std::move(scaled_diff);
    }
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_lpdf, propto>(
          [](const auto&... nico_a) { return normal_lpdf<propto>(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_lpdf<propto>(nico_a...); }(y, mu, sigma));
    } else {
      //// (cut SB6 (3): the stop that stood here is now the lambda's first statement)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_loc, typename T_scale>
inline return_type_t<T_y, T_loc, T_scale> normal_lpdf(T_y&& y, T_loc&& mu,
                                                      T_scale&& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the call without propto, Stan's propto false: chunk by chunk as above, before the engine's route)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::normal_lpdf_by_chunks<false>(y, mu, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  return normal_lpdf<false>(std::forward<T_y>(y), std::forward<T_loc>(mu),
                            std::forward<T_scale>(sigma));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_lpdf>(y, mu, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_normal_lpdf, false>(
          [](const auto&... nico_a) { return normal_lpdf(nico_a...); }, y, mu, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return normal_lpdf(nico_a...); }(y, mu, sigma));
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
