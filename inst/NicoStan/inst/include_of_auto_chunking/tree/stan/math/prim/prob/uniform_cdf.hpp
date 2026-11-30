#ifndef STAN_MATH_PRIM_PROB_UNIFORM_CDF_HPP
#define STAN_MATH_PRIM_PROB_UNIFORM_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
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

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_3_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_low, typename T_high,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_low, T_high>* = nullptr>
return_type_t<T_y, T_low, T_high> uniform_cdf(const T_y& y, const T_low& alpha,
                                              const T_high& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/uniform_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_low, T_high>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, alpha, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::uniform_cdf_by_chunks(y, alpha, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_low, T_high> {
#endif

  using T_partials_return = partials_return_t<T_y, T_low, T_high>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_alpha_ref = ref_type_if_not_constant_t<T_low>;
  using T_beta_ref = ref_type_if_not_constant_t<T_high>;
  static constexpr const char* function = "uniform_cdf";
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
    check_not_nan(function, "Random variable", y_ref);
    check_finite(function, "Lower bound parameter", alpha_ref);
    check_finite(function, "Upper bound parameter", beta_ref);
    check_greater(function, "Upper bound parameter", beta_ref, alpha_ref);
    if (size_zero(y, alpha, beta)) {
      return 1.0;
    }
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    const size_t N = max_size(y, alpha, beta);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool a_is_vec = is_vector<T_low>::value;
    constexpr bool b_is_vec = is_vector<T_high>::value;
    constexpr bool ab_scalar = !a_is_vec && !b_is_vec;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return a_s
        = !a_is_vec ? value_of(alpha_vec[0]) : T_partials_return(0.0);
    const T_partials_return b_s
        = !b_is_vec ? value_of(beta_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_bma_s
        = ab_scalar ? inv(b_s - a_s) : T_partials_return(0.0);
    T_partials_return cdf(1.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
      const T_partials_return beta_i = b_is_vec ? value_of(beta_vec[i]) : b_s;
      if (y_i < alpha_i || beta_i < y_i) {
        return 0;
      }
      const T_partials_return inv_bma
          = ab_scalar ? inv_bma_s : inv(beta_i - alpha_i);
      cdf *= (y_i - alpha_i) * inv_bma;
    }
    auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);
    if constexpr (!is_constant_all<T_y, T_low, T_high>::value) {
      T_partials_return sum_dy(0.0), sum_da(0.0), sum_db(0.0);
      for (size_t i = 0; i < N; i++) {
        const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
        const T_partials_return alpha_i = a_is_vec ? value_of(alpha_vec[i]) : a_s;
        const T_partials_return beta_i = b_is_vec ? value_of(beta_vec[i]) : b_s;
        const T_partials_return inv_bma
            = ab_scalar ? inv_bma_s : inv(beta_i - alpha_i);
        const T_partials_return rep_deriv = cdf * inv_bma;
        if constexpr (!is_constant_all<T_y, T_low>::value) {
          const T_partials_return deriv_y = cdf / (y_i - alpha_i);
          if constexpr (!is_constant_all<T_y>::value) {
            if constexpr (y_is_vec) partials<0>(ops_partials)[i] += deriv_y;
            else sum_dy += deriv_y;
          }
          if constexpr (!is_constant_all<T_low>::value) {
            const T_partials_return da = (y_i - beta_i) * deriv_y * inv_bma;
            if constexpr (a_is_vec) partials<1>(ops_partials)[i] += da;
            else sum_da += da;
          }
        }
        if constexpr (!is_constant_all<T_high>::value) {
          if constexpr (b_is_vec) partials<2>(ops_partials)[i] += -rep_deriv;
          else if constexpr (!ab_scalar) sum_db += -rep_deriv;
        }
      }
      if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
        partials<0>(ops_partials)[0] += sum_dy;
      }
      if constexpr (!is_constant_all<T_low>::value && !a_is_vec) {
        partials<1>(ops_partials)[0] += sum_da;
      }
      if constexpr (!is_constant_all<T_high>::value && !b_is_vec) {
        if constexpr (ab_scalar) {
          partials<2>(ops_partials)[0]
              += -static_cast<T_partials_return>(N) * cdf * inv_bma_s;
        } else {
          partials<2>(ops_partials)[0] += sum_db;
        }
      }
    }
    return ops_partials.build(cdf);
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
    return 1.0;
  }

  if (sum(promote_scalar<int>(y_val < alpha_val))
      || sum(promote_scalar<int>(beta_val < y_val))) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, beta_ref);

  const auto& b_minus_a
      = to_ref_if<!is_constant_all<T_y, T_low, T_high>::value>(beta_val
                                                               - alpha_val);
  const auto& cdf_n = to_ref_if<!is_constant_all<T_y, T_low>::value>(
      (y_val - alpha_val) / b_minus_a);

  T_partials_return cdf = prod(cdf_n);

  if (!is_constant_all<T_y, T_low, T_high>::value) {
    const auto& rep_deriv
        = to_ref_if<(!is_constant_all<T_y, T_low>::value
                     && !is_constant_all<T_high>::value)>(cdf / b_minus_a);
    if (!is_constant_all<T_y, T_low>::value) {
      auto deriv_y
          = to_ref_if<(!is_constant_all<T_low>::value
                       && !is_constant_all<T_y>::value)>(rep_deriv / cdf_n);
      if (!is_constant_all<T_low>::value) {
        edge<1>(ops_partials).partials_
            = (y_val - beta_val) * deriv_y / b_minus_a;
      }
      if (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials) = std::move(deriv_y);
      }
    }
    if (!is_constant_all<T_high>::value) {
      if (is_vector<T_y>::value && !is_vector<T_low>::value
          && !is_vector<T_high>::value) {
        edge<2>(ops_partials).partials_
            = -rep_deriv * max_size(y, alpha, beta) / max_size(alpha, beta);
      } else {
        partials<2>(ops_partials) = -rep_deriv;
      }
    }
  }

  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_cdf>(y, alpha, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_uniform_cdf, false>(
          [](const auto&... nico_a) { return uniform_cdf(nico_a...); }, y, alpha, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return uniform_cdf(nico_a...); }(y, alpha, beta));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>, std::decay_t<decltype(alpha)>, std::decay_t<decltype(beta)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("uniform_cdf", std::max(std::max(ncf::elements_of_an_operand(y), ncf::elements_of_an_operand(alpha)), ncf::elements_of_an_operand(beta)));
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
