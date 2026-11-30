#ifndef STAN_MATH_PRIM_PROB_EXPONENTIAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_EXPONENTIAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/exponential_lccdf_declared.hpp>
#endif

namespace stan {
namespace math {

template <typename T_y, typename T_inv_scale,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_y, T_inv_scale>* = nullptr>
return_type_t<T_y, T_inv_scale> exponential_lccdf(const T_y& y,
                                                  const T_inv_scale& beta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/exponential_lccdf.hpp: rows more than min(50, chunk_size))
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_y, T_inv_scale>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, beta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(y)
        && ::nico::chunked_functions::rows_are_read_by_chunks(beta)) {
      return ::nico::chunked_functions::exponential_lccdf_by_chunks(y, beta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_y, T_inv_scale> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("exponential_lccdf", static_cast<long>(max_size(y, beta)));
#endif

  using T_partials_return = partials_return_t<T_y, T_inv_scale>;
  using T_partials_array = Eigen::Array<T_partials_return, -1, 1>;
  using T_y_ref = ref_type_if_not_constant_t<T_y>;
  using T_beta_ref = ref_type_if_not_constant_t<T_inv_scale>;
  static constexpr const char* function = "exponential_lccdf";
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
      return 0;
    }
    const size_t N = max_size(y, beta);
    scalar_seq_view<std::decay_t<T_y_ref>> y_seq(y_ref);
    scalar_seq_view<std::decay_t<T_beta_ref>> beta_seq(beta_ref);
    auto y_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_y_ref>::value) return y_seq.val(idx);
      else return value_of(y_seq[idx]);
    };
    auto beta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_beta_ref>::value) return beta_seq.val(idx);
      else return value_of(beta_seq[idx]);
    };
    auto ops_partials = make_partials_propagator(y_ref, beta_ref);
    constexpr bool y_is_vec = is_vector<T_y>::value;
    constexpr bool b_is_vec = is_vector<T_inv_scale>::value;
    if constexpr (!b_is_vec) {
      const T_partials_return b_s = beta_at(0);
      T_partials_return sum_y(0.0);
      if constexpr (!y_is_vec) {
        sum_y = y_at(0) * static_cast<T_partials_return>(N);
      } else {
        for (size_t i = 0; i < N; i++) {
          sum_y += y_at(i);
          if constexpr (!is_constant_all<T_y>::value) {
            partials<0>(ops_partials)[i] += -b_s;
          }
        }
      }
      if constexpr (!is_constant_all<T_y>::value && !y_is_vec) {
        partials<0>(ops_partials)[0]
            += -b_s * static_cast<T_partials_return>(N);
      }
      if constexpr (!is_constant_all<T_inv_scale>::value) {
        partials<1>(ops_partials)[0] += -sum_y;
      }
      return ops_partials.build(-b_s * sum_y);
    } else if constexpr (!y_is_vec) {
      const T_partials_return y_s = y_at(0);
      T_partials_return sum_b(0.0);
      for (size_t i = 0; i < N; i++) {
        sum_b += beta_at(i);
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          partials<1>(ops_partials)[i] += -y_s;
        }
      }
      if constexpr (!is_constant_all<T_y>::value) {
        partials<0>(ops_partials)[0] += -sum_b;
      }
      return ops_partials.build(-y_s * sum_b);
    } else {
      T_partials_return ccdf_log(0.0);
      for (size_t i = 0; i < N; i++) {
        const T_partials_return y_i = y_at(i);
        const T_partials_return b_i = beta_at(i);
        ccdf_log -= b_i * y_i;
        if constexpr (!is_constant_all<T_y>::value) {
          partials<0>(ops_partials)[i] += -b_i;
        }
        if constexpr (!is_constant_all<T_inv_scale>::value) {
          partials<1>(ops_partials)[i] += -y_i;
        }
      }
      return ops_partials.build(ccdf_log);
    }
  }
#endif

  auto y_val = to_ref(as_value_column_array_or_scalar(y_ref));
  auto beta_val = to_ref(as_value_column_array_or_scalar(beta_ref));

  check_nonnegative(function, "Random variable", y_val);
  check_positive_finite(function, "Inverse scale parameter", beta_val);

  if (size_zero(y, beta)) {
    return 0;
  }

  auto ops_partials = make_partials_propagator(y_ref, beta_ref);

  T_partials_return ccdf_log = -sum(beta_val * y_val);

  if (!is_constant_all<T_y>::value) {
    using beta_val_scalar = scalar_type_t<decltype(beta_val)>;
    using beta_val_array = Eigen::Array<beta_val_scalar, -1, 1>;
    if (is_vector<T_y>::value && !is_vector<T_inv_scale>::value) {
      partials<0>(ops_partials) = T_partials_array::Constant(
          math::size(y), -forward_as<beta_val_scalar>(beta_val));
    } else if (is_vector<T_inv_scale>::value) {
      partials<0>(ops_partials) = -forward_as<beta_val_array>(beta_val);
    } else {
      partials<0>(ops_partials)[0] = -sum(beta_val);
    }
  }
  if (!is_constant_all<T_inv_scale>::value) {
    using y_val_scalar = scalar_type_t<decltype(y_val)>;
    using y_val_array = Eigen::Array<y_val_scalar, -1, 1>;
    if (is_vector<T_inv_scale>::value && !is_vector<T_y>::value) {
      partials<1>(ops_partials) = T_partials_array::Constant(
          math::size(beta), -forward_as<y_val_scalar>(y_val));
    } else if (is_vector<T_y>::value) {
      partials<1>(ops_partials) = -forward_as<y_val_array>(y_val);
    } else {
      partials<1>(ops_partials)[0] = -sum(y_val);
    }
  }
  return ops_partials.build(ccdf_log);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(beta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exponential_lccdf>(y, beta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_exponential_lccdf, false>(
          [](const auto&... nico_a) { return exponential_lccdf(nico_a...); }, y, beta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(beta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return exponential_lccdf(nico_a...); }(y, beta));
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
