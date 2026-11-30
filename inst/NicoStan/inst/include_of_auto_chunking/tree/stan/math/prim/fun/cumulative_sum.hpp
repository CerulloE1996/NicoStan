#ifndef STAN_MATH_PRIM_FUN_CUMULATIVE_SUM_HPP
#define STAN_MATH_PRIM_FUN_CUMULATIVE_SUM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <vector>
#include <numeric>
#include <functional>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the cumulative sum of the specified vector.
 *
 * The cumulative sum of a vector of values \code{x} is the
 *
 * \code x[0], x[1] + x[2], ..., x[1] + , ..., + x[x.size()-1] @endcode
 *
 * @tparam T type of elements in the vector
 * @param x Vector of values.
 * @return Cumulative sum of values.
 */
template <typename T>
inline std::vector<T> cumulative_sum(const std::vector<T>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every element type, moved in from after the
    ////  gather route, so the every_call route below can still take the call)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cumulative_sum",
                                                                  ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  std::vector<T> result(x.size());
  if (x.size() == 0) {
    return result;
  }
  std::partial_sum(x.begin(), x.end(), result.begin(), std::plus<T>());
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk in its own file, functions/cumulative_sum.hpp (cumulative_sum_of_an_array_by_chunks): an
    ////  array of vars of more than min(50, chunk_size) elements during an evaluation, read as the gather route reads a
    ////  source; the result the engine's held array over two stores of the evaluation)
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      if (x.size() > 0 && ::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::cumulative_sum_of_an_array_by_chunks(nico_result, x);
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum, false>(
          [](const auto&... nico_a) { return cumulative_sum(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cumulative_sum(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        const Eigen::Index n = static_cast<Eigen::Index>(x.size());
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(cumulative_sum(to_vector(x)));
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the cumulative sum of the specified vector.
 *
 * The cumulative sum is of the same type as the input and
 * has values defined by
 *
 * \code x(0), x(1) + x(2), ..., x(1) + , ..., + x(x.size()-1) @endcode
 *
 * @tparam EigVec type of the vector (must be derived from \c Eigen::MatrixBase
 * and have one compile time dimension equal to 1)
 *
 * @param m Vector of values.
 * @return Cumulative sum of values.
 */
template <typename EigVec, require_eigen_vector_t<EigVec>* = nullptr,
          require_not_st_var<EigVec>* = nullptr>
inline auto cumulative_sum(const EigVec& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cumulative_sum",
                                                                  ::nico::chunked_functions::elements_of_an_operand(m));
#endif
  using T_scalar = value_type_t<EigVec>;
  Eigen::Matrix<T_scalar, EigVec::RowsAtCompileTime, EigVec::ColsAtCompileTime>
      result(m.rows(), m.cols());
  if (m.size() == 0) {
    return result;
  }
  const auto& m_ref = to_ref(m);
  result.coeffRef(0) = m_ref.coeff(0);
  for (Eigen::Index i = 1; i < m_ref.size(); ++i) {
    result.coeffRef(i) = m_ref.coeff(i) + result.coeffRef(i - 1);
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum, false>(
          [](const auto&... nico_a) { return cumulative_sum(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cumulative_sum(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<std::decay_t<EigVec>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const Eigen::Index n = m.size();
        const bool m_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<EigVec>, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (m_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && ::nico::auto_chunking::buffer_can_wait(n)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))))) {
          return transpose(cumulative_sum(to_vector(m)));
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
