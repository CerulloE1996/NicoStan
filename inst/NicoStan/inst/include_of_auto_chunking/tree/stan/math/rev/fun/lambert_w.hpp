#ifndef STAN_MATH_REV_FUN_LAMBERT_W_HPP
#define STAN_MATH_REV_FUN_LAMBERT_W_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct lambert_w0_run_by_chunks;
struct lambert_wm1_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/boost_policy.hpp>
#include <stan/math/prim/fun/lambert_w.hpp>

namespace stan {
namespace math {

/**
 * Return the Lambert W function on W0 branch applied to the specified variable.
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param a Variable argument.
 * @return the Lambert W function (W0 branch) applied to the specified argument.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto lambert_w0(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!is_stan_scalar<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own lambert_w0, functions/lambert_w.hpp, chunk by
    ////  chunk at the calculator's chunk size through the elementwise route
    ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation; the
    ////  old fixed 32-element block with its two whole arena results is gone (25 Nov), copy in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::lambert_w0_run_by_chunks>(a);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lambert_w0", static_cast<long>(a.size()));
  } else {
    return make_callback_var(lambert_w0(a.val()), [a](auto& vi) mutable {
      const double g = vi.adj();
      if (g == 0.0) {
        return;
      }
      a.adj() += g / (a.val() + exp(vi.val()));
    });
  }
#endif
  return make_callback_var(lambert_w0(a.val()), [a](auto& vi) mutable {
    as_array_or_scalar(a.adj())
        += (as_array_or_scalar(vi.adj())
            / as_array_or_scalar(a.val() + exp(vi.val())));
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lambert_w0>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lambert_w0, false>(
          [](const auto&... nico_a) { return lambert_w0(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lambert_w0(nico_a...); }(a));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the Lambert W function on W-1 branch applied to the specified
 * variable.
 *
 * @tparam T Arithmetic or a type inheriting from `EigenBase`.
 * @param a Variable argument.
 * @return the Lambert W function (W-1 branch) applied to the specified
 * argument.
 */
template <typename T, require_stan_scalar_or_eigen_t<T>* = nullptr>
inline auto lambert_wm1(const var_value<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (!is_stan_scalar<T>::value) {
    //// (a var_value matrix bigger than min(50, chunk_size): Stan's own lambert_wm1, functions/lambert_w.hpp, chunk by
    ////  chunk at the calculator's chunk size through the elementwise route
    ////  (functions/elementwise_function_run_by_chunks.hpp), its values and adjoints in the store of the evaluation; the
    ////  old fixed 32-element block with its two whole arena results is gone (25 Nov), copy in
    ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::var_matrix_runs_by_chunks(a)) {
      return ::nico::chunked_functions::var_matrix_elementwise_by_chunks<
          ::nico::chunked_functions::lambert_wm1_run_by_chunks>(a);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lambert_wm1", static_cast<long>(a.size()));
  } else {
    return make_callback_var(lambert_wm1(a.val()), [a](auto& vi) mutable {
      const double g = vi.adj();
      if (g == 0.0) {
        return;
      }
      a.adj() += g / (a.val() + exp(vi.val()));
    });
  }
#endif
  return make_callback_var(lambert_wm1(a.val()), [a](auto& vi) mutable {
    as_array_or_scalar(a.adj())
        += (as_array_or_scalar(vi.adj())
            / as_array_or_scalar(a.val() + exp(vi.val())));
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lambert_wm1>(a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lambert_wm1, false>(
          [](const auto&... nico_a) { return lambert_wm1(nico_a...); }, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lambert_wm1(nico_a...); }(a));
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
