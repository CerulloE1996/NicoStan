#ifndef STAN_MATH_PRIM_PROB_FRECHET_CDF_HPP
#define STAN_MATH_PRIM_PROB_FRECHET_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random/weibull_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/frechet_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_shape, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_shape, T_scale>* = nullptr>
return_type_t<T_y, T_shape, T_scale> frechet_cdf(const T_y& y,
                                                 const T_shape& alpha,
                                                 const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/frechet_cdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_shape, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, sigma, alpha)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::frechet_cdf_by_chunks(y, alpha, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_shape, T_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("frechet_cdf", static_cast<long>(max_size(y, sigma, alpha)));
#endif

  using T_partials_return = partials_return_t<T_y, T_shape, T_scale>;
  using T_y_ref = ref_type_t<T_y>;
  using T_alpha_ref = ref_type_t<T_shape>;
  using T_sigma_ref = ref_type_t<T_scale>;
  using std::pow;
  static constexpr const char* function = "frechet_cdf";
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_sigma_ref sigma_ref = sigma;

  check_positive(function, "Random variable", y_ref);
  check_positive_finite(function, "Shape parameter", alpha_ref);
  check_positive_finite(function, "Scale parameter", sigma_ref);

  if (size_zero(y_ref, alpha_ref, sigma_ref)) {
    return 1.0;
  }

  T_partials_return cdf(1.0);
  auto ops_partials = make_partials_propagator(y_ref, alpha_ref, sigma_ref);

  scalar_seq_view<T_y> y_vec(y_ref);
  scalar_seq_view<T_scale> sigma_vec(sigma_ref);
  scalar_seq_view<T_shape> alpha_vec(alpha_ref);
  size_t N = max_size(y_ref, sigma_ref, alpha_ref);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool sigma_scalar = !is_vector<T_scale>::value;
    constexpr bool alpha_scalar = !is_vector<T_shape>::value;
    const T_partials_return y_s
        = !y_is_vec ? y_vec.val(0) : T_partials_return(0.0);
    const T_partials_return y_inv_s
        = !y_is_vec ? (T_partials_return(1.0) / y_s) : T_partials_return(0.0);
    const T_partials_return sigma_s
        = sigma_scalar ? sigma_vec.val(0) : T_partials_return(0.0);
    const T_partials_return sigma_inv_s
        = sigma_scalar ? (T_partials_return(1.0) / sigma_s)
                       : T_partials_return(0.0);
    const T_partials_return alpha_s
        = alpha_scalar ? alpha_vec.val(0) : T_partials_return(0.0);
    const T_partials_return alpha_over_sigma_s
        = (sigma_scalar && alpha_scalar) ? (alpha_s * sigma_inv_s)
                                         : T_partials_return(0.0);

    T_partials_return sum_dy(0.0);
    T_partials_return sum_da(0.0);
    T_partials_return sum_ds(0.0);
    for (size_t n = 0; n < N; n++) {
      const T_partials_return y_dbl = y_is_vec ? y_vec.val(n) : y_s;
      const T_partials_return y_inv
          = y_is_vec ? (T_partials_return(1.0) / y_dbl) : y_inv_s;
      const T_partials_return sigma_dbl
          = sigma_scalar ? sigma_s : sigma_vec.val(n);
      const T_partials_return sigma_inv
          = sigma_scalar ? sigma_inv_s : (T_partials_return(1.0) / sigma_dbl);
      const T_partials_return alpha_dbl
          = alpha_scalar ? alpha_s : alpha_vec.val(n);
      const T_partials_return pow_n = std::pow(sigma_dbl * y_inv, alpha_dbl);
      const T_partials_return cdf_n = std::exp(-pow_n);

      cdf *= cdf_n;

      if constexpr (!is_constant_all<T_y>::value) {
        const T_partials_return dy = pow_n * alpha_dbl * y_inv;
        if constexpr (y_is_vec) partials<0>(ops_partials)[n] += dy;
        else sum_dy += dy;
      }
      if constexpr (!is_constant_all<T_shape>::value) {
        const T_partials_return da = pow_n * std::log(y_dbl * sigma_inv);
        if constexpr (!alpha_scalar) partials<1>(ops_partials)[n] += da;
        else sum_da += da;
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        const T_partials_return alpha_over_sigma
            = (sigma_scalar && alpha_scalar) ? alpha_over_sigma_s
                                             : (alpha_dbl * sigma_inv);
        const T_partials_return ds = -pow_n * alpha_over_sigma;
        if constexpr (!sigma_scalar) partials<2>(ops_partials)[n] += ds;
        else sum_ds += ds;
      }
    }
    if constexpr (!is_constant_all<T_y>::value) {
      if constexpr (y_is_vec) {
        for (size_t n = 0; n < stan::math::size(y); n++) {
          partials<0>(ops_partials)[n] *= cdf;
        }
      } else {
        partials<0>(ops_partials)[0] += sum_dy * cdf;
      }
    }
    if constexpr (!is_constant_all<T_shape>::value) {
      if constexpr (!alpha_scalar) {
        for (size_t n = 0; n < stan::math::size(alpha); n++) {
          partials<1>(ops_partials)[n] *= cdf;
        }
      } else {
        partials<1>(ops_partials)[0] += sum_da * cdf;
      }
    }
    if constexpr (!is_constant_all<T_scale>::value) {
      if constexpr (!sigma_scalar) {
        for (size_t n = 0; n < stan::math::size(sigma); n++) {
          partials<2>(ops_partials)[n] *= cdf;
        }
      } else {
        partials<2>(ops_partials)[0] += sum_ds * cdf;
      }
    }
    return ops_partials.build(cdf);
  }
#endif

  for (size_t n = 0; n < N; n++) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return sigma_dbl = sigma_vec.val(n);
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return pow_n = pow(sigma_dbl / y_dbl, alpha_dbl);
    const T_partials_return cdf_n = exp(-pow_n);

    cdf *= cdf_n;

    if (!is_constant_all<T_y>::value) {
      partials<0>(ops_partials)[n] += pow_n * alpha_dbl / y_dbl;
    }
    if (!is_constant_all<T_shape>::value) {
      partials<1>(ops_partials)[n] += pow_n * log(y_dbl / sigma_dbl);
    }
    if (!is_constant_all<T_scale>::value) {
      partials<2>(ops_partials)[n] -= pow_n * alpha_dbl / sigma_dbl;
    }
  }

  if (!is_constant_all<T_y>::value) {
    for (size_t n = 0; n < stan::math::size(y); ++n) {
      partials<0>(ops_partials)[n] *= cdf;
    }
  }
  if (!is_constant_all<T_shape>::value) {
    for (size_t n = 0; n < stan::math::size(alpha); ++n) {
      partials<1>(ops_partials)[n] *= cdf;
    }
  }
  if (!is_constant_all<T_scale>::value) {
    for (size_t n = 0; n < stan::math::size(sigma); ++n) {
      partials<2>(ops_partials)[n] *= cdf;
    }
  }
  return ops_partials.build(cdf);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(alpha), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_cdf>(y, alpha, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_frechet_cdf, false>(
          [](const auto&... nico_a) { return frechet_cdf(nico_a...); }, y, alpha, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(alpha), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return frechet_cdf(nico_a...); }(y, alpha, sigma));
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
