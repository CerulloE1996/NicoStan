#ifndef STAN_MATH_PRIM_PROB_RAYLEIGH_CDF_HPP
#define STAN_MATH_PRIM_PROB_RAYLEIGH_CDF_HPP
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
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif
#include <cmath>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale>* = nullptr>
return_type_t<T_y, T_scale> rayleigh_cdf(const T_y& y, const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/rayleigh_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::rayleigh_cdf_by_chunks(y, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale> {
  if constexpr (!stan::is_constant_all<T_y, T_scale>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rayleigh_cdf", static_cast<long>(max_size(y, sigma)));
  }
#endif

  using T_partials_return = partials_return_t<T_y, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "rayleigh_cdf";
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
    check_nonnegative(function, "Random variable", y_ref);
    check_positive(function, "Scale parameter", sigma_ref);
    if (size_zero(y, sigma)) {
      return 1.0;
    }
    auto ops_partials = make_partials_propagator(y_ref, sigma_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    const size_t N = max_size(y, sigma);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    const T_partials_return y_s
        = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
    const T_partials_return inv_sigma_s
        = !s_is_vec ? inv(value_of(sigma_vec[0])) : T_partials_return(0.0);
    const T_partials_return inv_sigma_sq_s = square(inv_sigma_s);
    T_partials_return cdf(1.0);
    T_partials_return sum_dy(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t i = 0; i < N; i++) {
      const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
      const T_partials_return inv_sigma
          = s_is_vec ? inv(value_of(sigma_vec[i])) : inv_sigma_s;
      const T_partials_return inv_sigma_square
          = s_is_vec ? square(inv_sigma) : inv_sigma_sq_s;
      const T_partials_return exp_val
          = exp(-0.5 * square(y_i) * inv_sigma_square);
      const T_partials_return one_m_exp = 1.0 - exp_val;
      cdf *= one_m_exp;
      if constexpr (!is_constant_all<T_y, T_scale>::value) {
        const T_partials_return common_u
            = y_i * inv_sigma_square * exp_val / one_m_exp;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) partials<0>(ops_partials)[i] += common_u;
          else sum_dy += common_u;
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          const T_partials_return ds = -y_i * inv_sigma * common_u;
          if constexpr (s_is_vec) partials<1>(ops_partials)[i] += ds;
          else sum_ds += ds;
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
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (s_is_vec) {
        const size_t ns = math::size(sigma);
        for (size_t i = 0; i < ns; i++) {
          partials<1>(ops_partials)[i] *= cdf;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_ds * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive(function, "Scale parameter", sigma_val);

  if (size_zero(y, sigma)) {
    return 1.0;
  }

  auto ops_partials = make_partials_propagator(y_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& inv_sigma_square
      = to_ref_if<!is_constant_all<T_y, T_scale>::value>(square(inv_sigma));
  const auto& exp_val = to_ref_if<!is_constant_all<T_y, T_scale>::value>(
      exp(-0.5 * square(y_val) * inv_sigma_square));

  T_partials_return cdf = prod(1 - exp_val);

  if (!is_constant_all<T_y, T_scale>::value) {
    const auto& common_deriv = to_ref_if<(!is_constant_all<T_y>::value
                                          && !is_constant_all<T_scale>::value)>(
        y_val * inv_sigma_square * exp_val / (1.0 - exp_val) * cdf);
    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials) = common_deriv;
    }
    if (!is_constant_all<T_scale>::value) {
      partials<1>(ops_partials) = -y_val * inv_sigma * common_deriv;
    }
  }

  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_cdf>(y, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_cdf, false>(
          [](const auto&... nico_a) { return rayleigh_cdf(nico_a...); }, y, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rayleigh_cdf(nico_a...); }(y, sigma));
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
