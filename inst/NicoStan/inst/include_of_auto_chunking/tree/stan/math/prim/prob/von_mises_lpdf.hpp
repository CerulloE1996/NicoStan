#ifndef STAN_MATH_PRIM_PROB_VON_MISES_LPDF_HPP
#define STAN_MATH_PRIM_PROB_VON_MISES_LPDF_HPP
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
#include <stan/math/prim/fun/cos.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/size.hpp>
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

template <bool propto, typename T_y, typename T_loc, typename T_scale>
return_type_t<T_y, T_loc, T_scale> von_mises_lpdf(T_y const& y, T_loc const& mu,
                                                  T_scale const& kappa) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/von_mises_lpdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_loc, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, mu, kappa)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(mu)
        && ::nico::chunked_functions::rows_are_read_by_chunks(kappa)) {
      return ::nico::chunked_functions::von_mises_lpdf_by_chunks<propto>(y, mu, kappa);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
  //// (cut SB6 (3): Stan's own whole body never runs above min(50, chunk_size) elements, by any path into it, under
  ////  stock's own include_summand test, so a propto all-data call returns 0)
  if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value) {
    namespace ncf = ::nico::chunked_functions;
    ncf::stop_if_stans_whole_body_would_run("von_mises_lpdf", std::max(std::max(ncf::elements_of_an_operand(y),
                                                                                 ncf::elements_of_an_operand(mu)),
                                                                        ncf::elements_of_an_operand(kappa)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_loc, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_mu_ref = ref_type_if_not_constant_t<T_loc>;
  using T_kappa_ref = ref_type_if_not_constant_t<T_scale>;
  static char const* const function = "von_mises_lpdf";
  check_consistent_sizes(function, "Random variable", y, "Location parameter",
                         mu, "Scale parameter", kappa);
  T_y_ref y_ref = y;
  T_mu_ref mu_ref = mu;
  T_kappa_ref kappa_ref = kappa;

#if 0
  //// (the earlier whole-vector block, switched off and kept: its partials, N of them, were made through
  ////  make_partials_propagator during sampling)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::cos;
    using std::exp;
    using std::sin;
    check_finite(function, "Random variable", y_ref);
    check_finite(function, "Location parameter", mu_ref);
    check_nonnegative(function, "Scale parameter", kappa_ref);
    check_finite(function, "Scale parameter", kappa_ref);
    if (size_zero(y, mu, kappa)) {
      return 0;
    }
    if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
      return 0;
    }
    auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);
    const size_t N = max_size(y, mu, kappa);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_mu_ref>> mu_seq(mu_ref);
    scalar_seq_view<std::decay_t<T_kappa_ref>> kappa_seq(kappa_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto mu_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_mu_ref>::value) return mu_seq.val(idx);
      else return value_of(mu_seq[idx]);
    };
    auto kappa_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_kappa_ref>::value) return kappa_seq.val(idx);
      else return value_of(kappa_seq[idx]);
    };
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool mu_is_vec = is_vector<T_loc>::value;
    constexpr bool k_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s = !y_is_vec ? y_at(0) : T_partials_return(0.0);
    const T_partials_return mu_s = !mu_is_vec ? mu_at(0) : T_partials_return(0.0);
    const T_partials_return k_s = kappa_at(0);
    const T_partials_return lb0_s
        = (!k_is_vec
           && (include_summand<propto, T_scale>::value
               || !is_constant_all<T_scale>::value))
              ? log_modified_bessel_first_kind(0, k_s)
              : T_partials_return(0.0);
    const T_partials_return ratio_s
        = (!k_is_vec && !is_constant_all<T_scale>::value)
              ? exp(log_modified_bessel_first_kind(1, k_s) - lb0_s)
              : T_partials_return(0.0);
    T_partials_return logp(0.0);
    if constexpr (include_summand<propto>::value) {
      logp -= LOG_TWO_PI * N;
    }
    if constexpr (include_summand<propto, T_scale>::value && !k_is_vec) {
      logp -= lb0_s * N;
    }
    T_partials_return sum_cos(0.0);
    T_partials_return sum_ks(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? y_at(i) : y_s;
      const T_partials_return mu_i = mu_is_vec ? mu_at(i) : mu_s;
      const T_partials_return k_i = k_is_vec ? kappa_at(i) : k_s;
      const T_partials_return cos_d = cos(mu_i - y_i);
      if constexpr (k_is_vec) {
        logp += k_i * cos_d;
      } else {
        sum_cos += cos_d;
      }
      T_partials_return lb0_i = lb0_s;
      if constexpr (k_is_vec
                    && (include_summand<propto, T_scale>::value
                        || !is_constant_all<T_scale>::value)) {
        lb0_i = log_modified_bessel_first_kind(0, k_i);
      }
      if constexpr (include_summand<propto, T_scale>::value && k_is_vec) {
        logp -= lb0_i;
      }
      if constexpr (!is_constant_all<T_y, T_loc>::value) {
        const T_partials_return ks = k_i * sin(y_i - mu_i);
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i] += -ks;
          } else {
            sum_ks += ks;
          }
        }
        if constexpr (!is_constant_all<T_loc>::value) {
          if constexpr (mu_is_vec) {
            partials<1>(ops_partials)[i] += ks;
          } else if constexpr (is_constant_all<T_y>::value || y_is_vec) {
            sum_ks += ks;
          }
        }
      }
      if constexpr (!is_constant_all<T_scale>::value && k_is_vec) {
        const T_partials_return r_i
            = exp(log_modified_bessel_first_kind(1, k_i) - lb0_i);
        partials<2>(ops_partials)[i] += cos_d - r_i;
      }
    }
    if constexpr (!k_is_vec) {
      logp += k_s * sum_cos;
      if constexpr (!is_constant_all<T_scale>::value) {
        partials<2>(ops_partials)[0] += sum_cos - N * ratio_s;
      }
    }
    if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
      partials<0>(ops_partials)[0] += -sum_ks;
    }
    if constexpr (!is_constant_all<T_loc>::value && !mu_is_vec) {
      partials<1>(ops_partials)[0] += sum_ks;
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) mu_val = to_ref(as_value_column_array_or_scalar(mu_ref));
  decltype(auto) kappa_val = to_ref(as_value_column_array_or_scalar(kappa_ref));
  check_finite(function, "Random variable", y_val);
  check_finite(function, "Location parameter", mu_val);
  check_nonnegative(function, "Scale parameter", kappa_val);
  check_finite(function, "Scale parameter", kappa_val);

  if (size_zero(y, mu, kappa)) {
    return 0;
  }
  if (!include_summand<propto, T_y, T_loc, T_scale>::value) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, mu_ref, kappa_ref);

  const auto& cos_mu_minus_y
      = to_ref_if<!is_constant_all<T_scale>::value>(cos(mu_val - y_val));

  size_t N = max_size(y, mu, kappa);
  T_partials_return logp = sum(kappa_val * cos_mu_minus_y);
  if (include_summand<propto>::value) {
    logp -= LOG_TWO_PI * N;
  }
  if (include_summand<propto, T_scale>::value) {
    logp -= sum(log_modified_bessel_first_kind(0, kappa_val)) * N
            / math::size(kappa);
  }

  if (!is_constant_all<T_y, T_loc>::value) {
    const auto& sin_diff = sin(y_val - mu_val);
    auto kappa_sin
        = to_ref_if<(!is_constant_all<T_y>::value
                     && !is_constant_all<T_loc>::value)>(kappa_val * sin_diff);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = -kappa_sin;
    }
    if (!is_constant_all<T_loc>::value) {
      partials<1>(ops_partials) = std::move(kappa_sin);
    }
  }
  if (!is_constant_all<T_scale>::value) {
    edge<2>(ops_partials).partials_
        = cos_mu_minus_y
          - exp(log_modified_bessel_first_kind(1, kappa_val)
                - log_modified_bessel_first_kind(0, kappa_val));
  }

  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(kappa)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lpdf>(y, mu, kappa)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lpdf, propto>(
          [](const auto&... nico_a) { return von_mises_lpdf<propto>(nico_a...); }, y, mu, kappa);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(kappa)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return von_mises_lpdf<propto>(nico_a...); }(y, mu, kappa));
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
inline return_type_t<T_y, T_loc, T_scale> von_mises_lpdf(T_y const& y,
                                                         T_loc const& mu,
                                                         T_scale const& kappa) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_loc, T_scale> {
#endif

  return von_mises_lpdf<false>(y, mu, kappa);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(mu), decltype(kappa)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lpdf>(y, mu, kappa)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_von_mises_lpdf, false>(
          [](const auto&... nico_a) { return von_mises_lpdf(nico_a...); }, y, mu, kappa);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(mu), decltype(kappa)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return von_mises_lpdf(nico_a...); }(y, mu, kappa));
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
