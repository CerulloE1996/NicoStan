#ifndef STAN_MATH_PRIM_FUN_PLUS_HPP
#define STAN_MATH_PRIM_FUN_PLUS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#include <utility>
#include <vector>
#endif

namespace stan {
namespace math {

/**
 * Returns the unary plus of the input.
 *
 * @tparam T Type of input.
 * @param x input.
 * @return result of unary plus of the input.
 */
template <typename T>
inline T plus(T&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  return std::forward<T>(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (!std::is_reference<T>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_plus>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_plus, false>(
          [](const auto&... nico_a) { return plus(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return plus(nico_a...); }(x));
    } else {
      using d_t = std::decay_t<T>;
      using v_t = scalar_type_t<d_t>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, 1>>::value) {
        const bool x_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(x).nico_holds_an_operation();
        if (x.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return std::forward<T>(x);
        }
      } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
        const bool x_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x).nico_holds_an_operation();
        if (x.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return std::forward<T>(x);
        }
      } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
        const auto& mst = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(x);
        const bool m_held = mst.nico_in_columns() || mst.nico_in_rows();
        if (x.rows() > 0 && x.cols() > 0
            && (((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.rows())) || m_held)
                 && ::nico::auto_chunking::buffer_can_wait(x.rows())
                 && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.rows())))
                || ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.cols())) || m_held)
                    && ::nico::auto_chunking::buffer_can_wait(x.cols())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.cols()))))) {
          return std::forward<T>(x);
        }
      } else if constexpr (std::is_same<d_t, std::vector<v_t>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return std::forward<T>(x);
        }
      }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("plus", ::nico::chunked_functions::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return std::forward<T>(x);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
