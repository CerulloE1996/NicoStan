#ifndef STAN_MATH_PRIM_FUN_SORT_INDICES_DESC_HPP
#define STAN_MATH_PRIM_FUN_SORT_INDICES_DESC_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/sort_indices.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_vector.hpp>
#include <type_traits>
#endif
#include <algorithm>
#include <vector>

namespace stan {
namespace math {

/**
 * Return a sorted copy of the argument container in ascending order.
 *
 * @tparam C type of container
 * @param xs Container to sort
 * @return sorted version of container
 */
template <typename C>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (a call that may be taken gives its indices by reference: a view of storage made once, no array made)
std::conditional_t<::nico::chunked_var::every_call_may_be_taken<std::vector<int>, const C&>::value,
                   const std::vector<int>&, std::vector<int>>
sort_indices_desc(const C& xs) {
#else
std::vector<int> sort_indices_desc(const C& xs) {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
    //// (cut SO1, rep_vector.hpp's form: the named stop inside the body, so every path to Stan's whole sort meets it)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sort_indices_desc", static_cast<long>(xs.size()));
    return internal::sort_indices_unwrapped<false>(xs);
  };
#else
  return sort_indices<false>(xs);
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(xs)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_indices_desc>(xs)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sort_indices_desc, false>(
          [](const auto&... nico_a) { return sort_indices_desc(nico_a...); }, xs);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(xs)>::value) {
      return [](const auto&... nico_a) -> decltype(auto) { return sort_indices_desc(nico_a...); }(xs);
    } else {
      if constexpr (std::is_same<std::decay_t<C>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool xs_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<C>, -1, 1, -1, 0>&>(xs).nico_holds_an_operation();
        if (xs.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (xs_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(xs.size())) && ::nico::auto_chunking::buffer_can_wait(xs.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(xs.size()))))) {
          return sort_indices_desc(to_vector(xs));
        }
      } else if constexpr (std::is_same<std::decay_t<C>, std::vector<stan::math::var_value<double>>>::value) {
        if (xs.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(xs)
                || ::nico::auto_chunking::is_a_nuisance_array(xs))) {
          return sort_indices_desc(to_vector(xs));
        }
      }
      return ::nico::chunked_var::indices_of_stans_own_body(
          ::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
