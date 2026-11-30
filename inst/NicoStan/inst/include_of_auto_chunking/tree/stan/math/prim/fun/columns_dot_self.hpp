#ifndef STAN_MATH_PRIM_FUN_COLUMNS_DOT_SELF_HPP
#define STAN_MATH_PRIM_FUN_COLUMNS_DOT_SELF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/rows_dot_self.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Returns the dot product of each column of a matrix with itself.
 *
 * @tparam T type of the matrix (must be derived from \c Eigen::MatrixBase)
 *
 * @param x Matrix.
 * @return Row vector containing the dot product of each column of the matrix
 * with itself.
 */
template <typename T, require_eigen_t<T>* = nullptr,
          require_not_eigen_vt<is_var, T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, 1, T::ColsAtCompileTime> columns_dot_self(
    const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<T>, 1, T::ColsAtCompileTime> {
  //// (cut SB6 (4): a matrix of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("columns_dot_self", static_cast<long>(x.size()));
#endif

  return x.colwise().squaredNorm();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_columns_dot_self, false>(
          [](const auto&... nico_a) { return columns_dot_self(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return columns_dot_self(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<value_type_t<T>, stan::math::var_value<double>>::value
                    && std::is_same<
                        std::decay_t<T>,
                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
          const auto& st = reinterpret_cast<
              const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
          if (st.nico_in_columns() || st.nico_in_rows()) {
            return nico_plain_of_the_call(
                stan::math::transpose(
                    stan::math::rows_dot_self(
                        stan::math::transpose(x))));
          }
        }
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
