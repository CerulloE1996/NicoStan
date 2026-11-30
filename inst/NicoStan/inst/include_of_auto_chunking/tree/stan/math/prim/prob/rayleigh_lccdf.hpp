#ifndef STAN_MATH_PRIM_PROB_RAYLEIGH_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_RAYLEIGH_LCCDF_HPP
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
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_scale>* = nullptr>
return_type_t<T_y, T_scale> rayleigh_lccdf(const T_y& y, const T_scale& sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/rayleigh_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, sigma)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(sigma)) {
      return ::nico::chunked_functions::rayleigh_lccdf_by_chunks(y, sigma);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_scale> {
#endif

  using T_partials_return = partials_return_t<T_y, T_scale>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_sigma_ref = ref_type_if_not_constant_t<T_scale>;
  static constexpr const char* function = "rayleigh_lccdf";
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
      return 0;
    }
    auto ops_partials = make_partials_propagator(y_ref, sigma_ref);
    scalar_seq_view<T_y_ref> y_vec(y_ref);
    scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
    const size_t N = max_size(y, sigma);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool s_is_vec = is_vector<T_scale>::value;
    if constexpr (!s_is_vec) {
      const T_partials_return inv_sigma = inv(value_of(sigma_vec[0]));
      const T_partials_return inv_sigma_sq = square(inv_sigma);
      const T_partials_return y_s
          = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
      T_partials_return sum_y_sq(0.0);
      T_partials_return sum_y(0.0);
      if constexpr (!y_is_vec) {
        const T_partials_return N_d = static_cast<T_partials_return>(N);
        sum_y_sq = y_s * y_s * N_d;
        sum_y = y_s * N_d;
      } else {
        for (size_t i = 0; i < N; i++) {
          const T_partials_return y_i = value_of(y_vec[i]);
          sum_y_sq += y_i * y_i;
          if constexpr (!is_constant_all<T_y>::value) {
            partials<0>(ops_partials)[i] += -y_i * inv_sigma_sq;
          }
        }
      }
      const T_partials_return ccdf_log = -0.5 * sum_y_sq * inv_sigma_sq;
      if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
        partials<0>(ops_partials)[0] += -sum_y * inv_sigma_sq;
      }
      if constexpr (!is_constant_all<T_scale>::value) {
        partials<1>(ops_partials)[0] += sum_y_sq * inv_sigma_sq * inv_sigma;
      }
      return ops_partials.build(ccdf_log);
    } else {
      const T_partials_return y_s
          = !y_is_vec ? value_of(y_vec[0]) : T_partials_return(0.0);
      T_partials_return ccdf_log(0.0);
      T_partials_return sum_dy(0.0);
      for (size_t i = 0; i < N; i++) {
        const T_partials_return y_i = y_is_vec ? value_of(y_vec[i]) : y_s;
        const T_partials_return inv_sigma = inv(value_of(sigma_vec[i]));
        const T_partials_return y_div_sigma_square
            = y_i * inv_sigma * inv_sigma;
        const T_partials_return y_square_div_sigma_square
            = y_i * y_div_sigma_square;
        ccdf_log += -0.5 * y_square_div_sigma_square;
        if constexpr (!is_constant_all<T_y>::value) {
          if constexpr (y_is_vec) {
            partials<0>(ops_partials)[i] += -y_div_sigma_square;
          } else {
            sum_dy += -y_div_sigma_square;
          }
        }
        if constexpr (!is_constant_all<T_scale>::value) {
          partials<1>(ops_partials)[i]
              += y_square_div_sigma_square * inv_sigma;
        }
      }
      if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
        partials<0>(ops_partials)[0] += sum_dy;
      }
      return ops_partials.build(ccdf_log);
    }
  }
#endif

  decltype(auto) y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  decltype(auto) sigma_val = to_ref(as_value_column_array_or_scalar(sigma_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive(function, "Scale parameter", sigma_val);

  if (size_zero(y, sigma)) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, sigma_ref);

  const auto& inv_sigma
      = to_ref_if<!is_constant_all<T_scale>::value>(inv(sigma_val));
  const auto& y_div_sigma_square
      = to_ref_if<!is_constant_all<T_y>::value>(y_val * inv_sigma * inv_sigma);
  const auto& y_square_div_sigma_square
      = to_ref_if<!is_constant_all<T_scale>::value>(y_val * y_div_sigma_square);
  T_partials_return ccdf_log = -0.5 * sum(y_square_div_sigma_square);

  if (!is_constant_all<T_y>::value) {
    partials<0>(ops_partials) = -y_div_sigma_square;
  }
  if (!is_constant_all<T_scale>::value) {
    partials<1>(ops_partials) = y_square_div_sigma_square * inv_sigma;
  }

  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lccdf>(y, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rayleigh_lccdf, false>(
          [](const auto&... nico_a) { return rayleigh_lccdf(nico_a...); }, y, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rayleigh_lccdf(nico_a...); }(y, sigma));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_y, T_scale>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rayleigh_lccdf", std::max(::nico::chunked_functions::elements_of_an_operand(y), ::nico::chunked_functions::elements_of_an_operand(sigma)));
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
