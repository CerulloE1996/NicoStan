#ifndef STAN_MATH_PRIM_PROB_EXPONENTIAL_CDF_HPP
#define STAN_MATH_PRIM_PROB_EXPONENTIAL_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/exponential_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Calculates the exponential cumulative distribution function for
 * the given y and beta.
 *
 * Inverse scale parameter must be greater than 0.
 * y must be greater than or equal to 0.
 *
 * @tparam T_y type of scalar
 * @tparam T_inv_scale type of inverse scale
 * @param y A scalar variable.
 * @param beta Inverse scale parameter.
 */
template <typename T_y, typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_inv_scale>* = nullptr>
return_type_t<T_y, T_inv_scale> exponential_cdf(const T_y& y,
                                                const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/exponential_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::exponential_cdf_by_chunks(y, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("exponential_cdf", static_cast<long>(max_size(y, beta)));
#endif

  using T_partials_return = partials_return_t<T_y, T_inv_scale>;
  using T_partials_array = Eigen::Array<T_partials_return, -1, 1>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_beta_ref = ref_type_if_not_constant_t<T_inv_scale>;
  static constexpr const char* function = "exponential_cdf";
  T_y_ref y_ref = y;
  T_beta_ref beta_ref = beta;

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    check_nonnegative(function, "Random variable", y_ref);
    check_positive_finite(function, "Inverse scale parameter", beta_ref);
    if (size_zero(y, beta)) {
      return 1.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, beta_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
    const size_t N = max_size(y, beta);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool b_is_vec = is_vector<T_inv_scale>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return beta_s
        = !b_is_vec ? value_of(beta_vec[0]) : T_partials_return(0.0);
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_db(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return beta_i
          = b_is_vec ? value_of(beta_vec[i]) : beta_s;
      const T_partials_return exp_val = exp(-beta_i * y_i);
      const T_partials_return one_m_exp = 1.0 - exp_val;
      cdf *= one_m_exp;
      if constexpr (!is_constant_all<T_y, T_inv_scale>::value) {
        const T_partials_return rep_u = exp_val / one_m_exp;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += beta_i * rep_u;
          else sum_dy += beta_i * rep_u;
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          if constexpr (b_is_vec) partials<1>(ops_partials)[i] += y_i * rep_u;
          else sum_db += y_i * rep_u;
        }
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        const size_t ny = math::size(y);
        for (size_t i = 0; i < ny; i++) {
          partials<0>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * cdf;
      }
    }
    if constexpr (!is_constant_all<T_inv_scale>::value) {
      if constexpr (b_is_vec) {
        const size_t nb = math::size(beta);
        for (size_t i = 0; i < nb; i++) {
          partials<1>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_db * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Inverse scale parameter", beta_val);

  if (size_zero(y, beta)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, beta_ref);

  constexpr bool any_derivatives = !is_constant_all<T_y, T_inv_scale>::value;
  const auto& exp_val = to_ref_if<any_derivatives>(exp(-beta_val * y_val));
  const auto& one_m_exp = to_ref_if<any_derivatives>(1 - exp_val);

  T_partials_return cdf(1.0);
  if (is_vector<T_y>::value || is_vector<T_inv_scale>::value) {
    cdf = forward_as<T_partials_array>(one_m_exp).prod();
  } else {
    cdf = forward_as<T_partials_return>(one_m_exp);
  }

  if (any_derivatives) {
    const auto& rep_deriv = to_ref_if<(
        !is_constant_all<T_y>::value && !is_constant_all<T_inv_scale>::value)>(
        exp_val / one_m_exp * cdf);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = beta_val * rep_deriv;
    }
    if (!is_constant_all<T_inv_scale>::value) {
      partials<1>(ops_partials) = y_val * rep_deriv;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exponential_cdf>(y, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exponential_cdf, false>(
          [](const auto&... nico_a) { return exponential_cdf(nico_a...); }, y, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exponential_cdf(nico_a...); }(y, beta));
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
