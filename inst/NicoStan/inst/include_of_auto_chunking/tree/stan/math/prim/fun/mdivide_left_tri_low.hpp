#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_TRI_LOW_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_TRI_LOW_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <algorithm>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
//// (a K x M right-hand side by chunks of its columns, defined in functions/mdivide_left_tri_low.hpp)
namespace nico {
namespace chunked_functions {

template <typename Result, typename TA, typename TB>
Result mdivide_left_tri_low_by_columns(const TA& A,
                                       const TB& B);

}  // namespace chunked_functions
}  // namespace nico
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void mdivide_left_tri_low_prewhole(const M& x) {
  using d_t = std::decay_t<M>;
  using v_t = stan::math::var_value<double>;
  if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
    const auto& st
        = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(x);
    if (st.nico_in_columns() || st.nico_in_rows()) {
      (void)x.data();
    }
  } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, 1>>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(x)
            .nico_holds_an_operation()) {
      (void)x.data();
    }
  } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x)
            .nico_holds_an_operation()) {
      (void)x.data();
    }
  }
}

}  // namespace internal
#endif

/**
 * Return the result of left dividing the second argument by the
 * first argument.  Calling <code>mdivide_left_tri_low(A,
 * b)</code> with divisor <code>A</code> and dividend
 * <code>b</code> is more arithmetically stable than calling
 * <code>inv(A) * b</code>.
 *
 * @tparam T1 type of the divisor matrix
 * @tparam T2 type of the dividend matrix
 *
 * @param A divisor, an invertible square matrix
 * @param b dividend, a matrix or vector with the same number of
 *   rows as the divisor has columns
 * @return left division of b by A
 * @throws std::invalid_argument if the divisor is not square or
 *   the dividend does not have the same number of rows as the
 *   divisor has columns.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T, require_eigen_t<T>* = nullptr,
          require_not_eigen_vt<is_fvar, T>* = nullptr>
inline plain_type_t<T> mdivide_left_tri_low(const T& A);
#endif
template <typename T1, typename T2, require_all_eigen_t<T1, T2>* = nullptr,
          require_all_not_eigen_vt<is_fvar, T1, T2>* = nullptr>
inline Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime,
                     T2::ColsAtCompileTime>
mdivide_left_tri_low(const T1& A, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 052, 25 Nov: a plain matrix of vars and a plain column of vars of min(49, chunk_size) or more: stock's
  ////  checks, then block forward substitution at the calculator's chunk length, functions/mdivide_left_tri.hpp)
  if constexpr (std::is_same<std::decay_t<T1>, Eigen::Matrix<var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      check_square("mdivide_left_tri_low", "A", A);
      check_multiplicable("mdivide_left_tri_low", "A", A, "b", b);
      if (A.rows() == 0) {
        return {0, b.cols()};
      }
      return ::nico::chunked_functions::mdivide_left_tri_low_by_chunks<
          Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime, T2::ColsAtCompileTime>>(A, b);
    }
  }
  //// (a plain matrix of numbers or vars and a plain matrix or column of numbers or vars, the result of vars, of
  ////  min(49, chunk_size) elements or more: stock's checks, then stock's own solve on chunks of b's columns,
  ////  functions/mdivide_left_tri_low.hpp; a matrix the engine holds in columns or rows is read one line after another)
  //// (a Map of a matrix of numbers, the form stanc gives data in, is read in place too, by matrix_operand_of)
  if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<var_value<double>, -1, -1>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, -1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, -1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    //// (cut MG6: stanc's data column, read in place as the plain one is)
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, 1>>::value)
                && std::is_same<return_type_t<T1, T2>, var_value<double>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > b.size() ? A.size() : b.size()))) {
      check_square("mdivide_left_tri_low", "A", A);
      check_multiplicable("mdivide_left_tri_low", "A", A, "b", b);
      if (A.rows() == 0) {
        return {0, b.cols()};
      }
      return ::nico::chunked_functions::mdivide_left_tri_low_by_columns<
          Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime, T2::ColsAtCompileTime>>(A, b);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T1, T2>, T1::RowsAtCompileTime, T2::ColsAtCompileTime> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_tri_low",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(A),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  check_square("mdivide_left_tri_low", "A", A);
  check_multiplicable("mdivide_left_tri_low", "A", A, "b", b);
  if (A.rows() == 0) {
    return {0, b.cols()};
  }

  return mdivide_left_tri<Eigen::Lower>(A, b);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_tri_low>(A, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_tri_low, false>(
          [](const auto&... nico_a) { return mdivide_left_tri_low(nico_a...); }, A, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_tri_low(nico_a...); }(A, b));
    } else {
      //// (taken out: the held routes that copied each column block or row whole (vec_t(blk), to_vector(row(..)),
      ////  a whole matrix out); a call no chunked route took goes to the stop in front of Stan's own body)
      //// (agent 094, QC #3 21:3x: no chunked route took the call: Stan's own whole body never runs above
      ////  min(49, chunk_size) elements or more whilst an evaluation runs outside a chunk, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "mdivide_left_tri_low", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
      if constexpr (!is_constant_all<T1, T2>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::buffers_go_on_the_arena()) {
          internal::mdivide_left_tri_low_prewhole(A);
          internal::mdivide_left_tri_low_prewhole(b);
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "mdivide_left_tri_low", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T, require_eigen_t<T>* = nullptr,
          require_not_eigen_vt<is_fvar, T>* = nullptr>
inline plain_type_t<T> mdivide_left_tri_low(const T& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> plain_type_t<T> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_tri_low", ::nico::chunked_functions::elements_of_an_operand(A));
#endif
  check_square("mdivide_left_tri_low", "A", A);
  if (A.rows() == 0) {
    return {};
  }

  return mdivide_left_tri<Eigen::Lower>(A);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_tri_low>(A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left_tri_low, false>(
          [](const auto&... nico_a) { return mdivide_left_tri_low(nico_a...); }, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left_tri_low(nico_a...); }(A));
    } else {
      //// (taken out: the held routes that copied each column block or row whole; a call no chunked route took
      ////  goes to the stop in front of Stan's own body)
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_tri_low", static_cast<long>(A.size()));
      if constexpr (!is_constant_all<T>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::buffers_go_on_the_arena()) {
          internal::mdivide_left_tri_low_prewhole(A);
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_tri_low", static_cast<long>(A.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
