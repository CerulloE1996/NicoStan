#ifndef STAN_MATH_PRIM_FUN_TO_REF_HPP
#define STAN_MATH_PRIM_FUN_TO_REF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>

namespace stan {
namespace math {

/**
 * This evaluates expensive Eigen expressions. If given expression involves no
 * calculations this is a no-op that should be optimized away.
 * @tparam T argument type
 * @param a argument
 * @return optionally evaluated argument
 */
template <typename T>
inline ref_type_t<T&&> to_ref(T&& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (#2, 25 Nov, agent 103's finding: when stock's ref_type_t is itself a view (to_ref(y.transpose()) of a plain
  ////  matrix), stock evaluates nothing, so there is nothing to chunk and the view is returned as stock returns it;
  ////  the every-call route runs only when stock would evaluate into a plain type)
  if constexpr (!std::is_reference_v<ref_type_t<T&&>> && !stan::is_plain_type<std::decay_t<T>>::value
                && stan::is_plain_type<std::decay_t<ref_type_t<T&&>>>::value) {
    auto nico_body_of_the_call = [&]() -> ref_type_t<T&&> {
      //// (#2, 25 Nov, #3's QC 22:5x: stock's evaluation of the whole expression never runs on more than
      ////  min(50, chunk_size) elements during an evaluation; the stop fires only here, where stock's body would run)
      if constexpr (!stan::is_stan_scalar<std::decay_t<T>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_ref", static_cast<long>(a.size()));
      }
      return std::forward<T>(a);
    };
    if constexpr (::nico::chunked_var::every_call_may_be_taken<
                      decltype(nico_body_of_the_call()), decltype(a)>::value) {
      using nico_plain_of_the_call
          = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
      if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_ref>(a)) {
        return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_ref, false>(
            [](const auto&... nico_a) { return to_ref(nico_a...); }, a);
      }
      if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
        return nico_plain_of_the_call([](const auto&... nico_a) { return to_ref(nico_a...); }(a));
      } else {
        return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
      }
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  } else {
    return std::forward<T>(a);
  }
#else
  return std::forward<T>(a);
#endif
}

/**
 * No-op that should be optimized away.
 * @tparam Cond condition
 * @tparam T argument type
 * @param a argument
 * @return argument
 */
template <bool Cond, typename T, std::enable_if_t<!Cond>* = nullptr>
inline T to_ref_if(T&& a) {
  return std::forward<T>(a);
}

/**
 * If the condition is true, evaluates expensive Eigen expressions. If given
 * expression involves no calculations this is a no-op that should be optimized
 * away.
 * @tparam Cond condition
 * @tparam T argument type (Eigen expression)
 * @param a argument
 * @return argument converted to `Eigen::Ref`
 */
template <bool Cond, typename T, std::enable_if_t<Cond>* = nullptr>
inline ref_type_t<T&&> to_ref_if(T&& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (#2, 25 Nov, agent 103's finding: when stock's ref_type_t is itself a view (to_ref(y.transpose()) of a plain
  ////  matrix), stock evaluates nothing, so there is nothing to chunk and the view is returned as stock returns it;
  ////  the every-call route runs only when stock would evaluate into a plain type)
  if constexpr (!std::is_reference_v<ref_type_t<T&&>> && !stan::is_plain_type<std::decay_t<T>>::value
                && stan::is_plain_type<std::decay_t<ref_type_t<T&&>>>::value) {
    auto nico_body_of_the_call = [&]() -> ref_type_t<T&&> {
      //// (#2, 25 Nov, #3's QC 22:5x: stock's evaluation of the whole expression never runs on more than
      ////  min(50, chunk_size) elements during an evaluation; the stop fires only here, where stock's body would run)
      if constexpr (!stan::is_stan_scalar<std::decay_t<T>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_ref", static_cast<long>(a.size()));
      }
      return std::forward<T>(a);
    };
    if constexpr (::nico::chunked_var::every_call_may_be_taken<
                      decltype(nico_body_of_the_call()), decltype(a)>::value) {
      using nico_plain_of_the_call
          = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
      if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_ref>(a)) {
        return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_ref, false>(
            [](const auto&... nico_a) { return to_ref_if<Cond>(nico_a...); }, a);
      }
      if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a)>::value) {
        return nico_plain_of_the_call([](const auto&... nico_a) { return to_ref_if<Cond>(nico_a...); }(a));
      } else {
        return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
      }
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  } else {
    return std::forward<T>(a);
  }
#else
  return std::forward<T>(a);
#endif
}

}  // namespace math
}  // namespace stan
#endif
