#ifndef STAN_MATH_PRIM_PROB_POISSON_LCDF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_LCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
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
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#include <limits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_n, typename T_rate>
return_type_t<T_rate> poisson_lcdf(const T_n& n, const T_rate& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_lcdf.hpp: rows more than min(50, chunk_size); the counts
  ////  read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_rate>::value
                && ::nico::chunked_functions::counts_read_in_place<T_n>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, lambda)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(lambda)) {
      return ::nico::chunked_functions::poisson_lcdf_by_chunks(n, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_rate> {
    //// (cut WB1: Stan's whole body never runs above min(49, chunk_size) elements outside a chunk; the named stop, RA4 form)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_lcdf", static_cast<long>(max_size(n, lambda)));
#endif

  using T_partials_return = partials_return_t<T_n, T_rate>;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_lambda_ref = ref_type_if_not_constant_t<T_rate>;
  static constexpr const char* function = "poisson_lcdf";
  check_consistent_sizes(function, "Random variable", n, "Rate parameter",
                         lambda);

  T_n_ref n_ref = n;
  T_lambda_ref lambda_ref = lambda;

//// (cut WB1: the whole-vector loop of our own writing, not Stan's own body (A1); kept, never compiled)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Rate parameter", lambda_ref);
    if (size_zero(n, lambda)) {
      return 0;
    }
    auto ops_partials = make_partials_propagator(lambda_ref);
    scalar_seq_view<T_n_ref> n_vec(n_ref);
    scalar_seq_view<T_lambda_ref> lambda_vec(lambda_ref);
    const size_t N = max_size(n, lambda);
    constexpr bool n_is_vec = is_vector<T_n>::value;
    constexpr bool lam_is_vec = is_vector<T_rate>::value;
    const T_partials_return n_s
        = !n_is_vec ? value_of(n_vec[0]) : T_partials_return(0.0);
    if constexpr (!n_is_vec) {
      if (n_s < 0) {
        return ops_partials.build(negative_infinity());
      }
    } else {
      for (size_t i = 0; i < N; i++) {
        if (value_of(n_vec[i]) < 0) {
          return ops_partials.build(negative_infinity());
        }
      }
    }
    const T_partials_return lam_s
        = !lam_is_vec ? value_of(lambda_vec[0]) : T_partials_return(0.0);
    const T_partials_return log_lam_s
        = (!lam_is_vec && !is_constant_all<T_rate>::value)
              ? log(lam_s)
              : T_partials_return(0.0);
    T_partials_return P(0.0);
    T_partials_return sum_dl(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return n_i = n_is_vec ? value_of(n_vec[i]) : n_s;
      const T_partials_return lam_i
          = lam_is_vec ? value_of(lambda_vec[i]) : lam_s;
      const T_partials_return log_Pi = log(gamma_q(n_i + 1.0, lam_i));
      P += log_Pi;
      if constexpr (!is_constant_all<T_rate>::value) {
        const T_partials_return log_lam = lam_is_vec ? log(lam_i) : log_lam_s;
        const T_partials_return dl
            = -exp(n_i * log_lam - lam_i - lgamma(n_i + 1.0) - log_Pi);
        if constexpr (lam_is_vec) partials<0>(ops_partials)[i] += dl;
        else sum_dl += dl;
      }
    }
    if constexpr (!is_constant_all<T_rate>::value && !lam_is_vec) {
      partials<0>(ops_partials)[0] += sum_dl;
    }
    return ops_partials.build(P);
  }
#endif

  decltype(auto) n_val = to_ref(as_value_column_array_or_scalar(n_ref));
  decltype(auto) lambda_val
      = to_ref(as_value_column_array_or_scalar(lambda_ref));

  check_nonnegative(function, "Rate parameter", lambda_val);

  if (size_zero(n, lambda)) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(lambda_ref);

  if (sum(promote_scalar<int>(n_val < 0))) {
    return ops_partials.build(negative_infinity());
  }

  const auto& log_Pi = to_ref_if<!is_constant_all<T_rate>::value>(
      log(gamma_q(n_val + 1.0, lambda_val)));
  T_partials_return P = sum(log_Pi);

  if (!is_constant_all<T_rate>::value) {
    partials<0>(ops_partials) = -exp(n_val * log(lambda_val) - lambda_val
                                     - lgamma(n_val + 1.0) - log_Pi);
  }

  return ops_partials.build(P);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lcdf>(n, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_lcdf, false>(
          [](const auto&... nico_a) { return poisson_lcdf(nico_a...); }, n, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_lcdf(nico_a...); }(n, lambda));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_n, T_rate>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_lcdf", std::max(::nico::chunked_functions::elements_of_an_operand(n), ::nico::chunked_functions::elements_of_an_operand(lambda)));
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
