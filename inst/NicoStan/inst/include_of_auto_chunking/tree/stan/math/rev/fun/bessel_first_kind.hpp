#ifndef STAN_MATH_REV_FUN_BESSEL_FIRST_KIND_HPP
#define STAN_MATH_REV_FUN_BESSEL_FIRST_KIND_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/bessel_first_kind.hpp>

namespace stan {
namespace math {

inline var bessel_first_kind(int v, const var& a) {
  auto ret_val = bessel_first_kind(v, a.val());
  auto precomp_bessel
      = v * ret_val / a.val() - bessel_first_kind(v + 1, a.val());
  return make_callback_var(ret_val,
                           [precomp_bessel, a](const auto& vi) mutable {
                             a.adj() += vi.adj_ * precomp_bessel;
                           });
}

/**
 * Overload with `var_value<Matrix>` for `int`, `std::vector<int>`, and
 * `std::vector<std::vector<int>>`
 */
template <typename T1, typename T2, require_st_integral<T1>* = nullptr,
          require_eigen_t<T2>* = nullptr>
inline auto bessel_first_kind(const T1& v, const var_value<T2>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block (both branches, integer order
  ////  and container of orders) with its two whole arena results is gone (25 Nov); the copy of this file before the
  ////  edit is in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()))) {
    throw std::domain_error(
        "auto-chunking: bessel_first_kind of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks "
        "yet");
  }
#endif
  auto ret_val = bessel_first_kind(v, a.val()).array().eval();
  auto v_map = as_array_or_scalar(v);
  auto precomp_bessel
      = to_arena(v_map * ret_val / a.val().array()
                 - bessel_first_kind(v_map + 1, a.val().array()));
  return make_callback_var(
      ret_val.matrix(), [precomp_bessel, a](const auto& vi) mutable {
        a.adj().array() += vi.adj().array() * precomp_bessel;
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(a)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bessel_first_kind>(v, a)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bessel_first_kind, false>(
          [](const auto&... nico_a) { return bessel_first_kind(nico_a...); }, v, a);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(a)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bessel_first_kind(nico_a...); }(v, a));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("bessel_first_kind", ncf::elements_of_an_operand(a));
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
