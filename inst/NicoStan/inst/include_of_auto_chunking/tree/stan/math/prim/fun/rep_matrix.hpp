#ifndef STAN_MATH_PRIM_FUN_REP_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_REP_MATRIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Implementation of rep_matrix returning an Eigen matrix with scalar
 * type equal to the input scalar type.
 * @tparam Ret An Eigen type.
 * @tparam T A Scalar type.
 * @param x A Scalar whose values are propogated to all values in the return
 * matrix.
 * @param m Number or rows.
 * @param n Number of columns.
 */
template <typename Ret, typename T,
          require_eigen_matrix_dynamic_vt<is_stan_scalar, Ret>* = nullptr,
          require_stan_scalar_t<T>* = nullptr>
inline auto rep_matrix(const T& x, int m, int n) {
  check_nonnegative("rep_matrix", "rows", m);
  check_nonnegative("rep_matrix", "cols", n);
  return Ret::Constant(m, n, x);
}

/**
 * Default Implementation of rep_matrix returning an Eigen matrix with scalar
 * type equal to the input scalar type.
 * @tparam T A Scalar type.
 * @param x A Scalar whose values are propogated to all values in the return
 * matrix.
 * @param m Number or rows.
 * @param n Number of columns.
 */
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline auto rep_matrix(const T& x, int m, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement for non-constant x: the result's m * n)
    if constexpr (!stan::is_constant_all<std::decay_t<T>>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_matrix", static_cast<long>(m) * static_cast<long>(n));
    }
#endif
  return rep_matrix<
      Eigen::Matrix<return_type_t<T>, -1, -1>>(x, m, n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: m x n elements, each
    ////  x, more than min(50, chunk_size) during an evaluation; the result held over two stores of the evaluation)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, T>::value) {
      if (m >= 0 && n >= 0
          && ::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(m) * static_cast<long>(n))) {
        check_nonnegative("rep_matrix", "rows", m);
        check_nonnegative("rep_matrix", "cols", n);
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(m), static_cast<long>(n),
                                                    ::nico::chunked_functions::index_of_the_one_element{});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_matrix>(x, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_matrix, false>(
          [](const auto&... nico_a) { return rep_matrix(nico_a...); }, x, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_matrix(nico_a...); }(x, m, n));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never makes an m x n matrix of vars above
      ////  min(50, chunk_size) elements)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_matrix", static_cast<long>(m) * static_cast<long>(n));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      using v_t = std::decay_t<T>;
      if (::nico::auto_chunking::more_than_one_chunk() && m > 0 && n > 0
          && ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m)) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(m))
               && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m)))
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))))) {
        Eigen::Matrix<v_t, -1, -1> out;
        if (::nico::auto_chunking::hold_a_constant_matrix(
                out, x, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n))) {
          return out;
        }
      }
      return Eigen::Matrix<v_t, -1, -1>(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  }
#endif
}

/**
 * Implementation of rep_matrix returning an Eigen matrix from an Eigen
 * vector.
 * @tparam Vec An Eigen vector.
 * @param x An Eigen vector. For Row vectors the values are replacated rowwise.
 * and for column vectors the values are repliacated colwise.
 * @param n Number of rows or columns.
 */
template <typename Vec, require_eigen_vector_t<Vec>* = nullptr>
inline auto rep_matrix(const Vec& x, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  its body makes x's elements by n)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_matrix",
                                                                  ::nico::chunked_functions::elements_of_an_operand(x)
                                                                      * static_cast<long>(n));
#endif
  if (is_eigen_row_vector<Vec>::value) {
    check_nonnegative("rep_matrix", "rows", n);
    return x.replicate(n, 1);
  } else {
    check_nonnegative("rep_matrix", "cols", n);
    return x.replicate(1, n);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (a column of vars the engine holds as an operation, replicated into n columns: every column of the result is
    ////  a handle onto that one operation, nothing copied, as stock's replicate copies only the vari pointers; its
    ////  readers read the one column where it is (sum adds its adjoint into the column's own adjoints, once a column,
    ////  operations_piece_10.hpp held_matrix_reduction_taken). Before the gather, which would write n copies of the
    ////  column's values and adjoints into the store and add them back; the same test as the held route below)
    if constexpr (std::is_same<std::decay_t<Vec>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                  && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
      const auto& nico_x_st = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(x);
      if (::nico::auto_chunking::more_than_one_chunk()
          && x.size() > 0 && n > 0
          && nico_x_st.nico_holds_an_operation()
          && ::nico::auto_chunking::buffer_can_wait(x.size())
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
        check_nonnegative("rep_matrix", "cols", n);
        const std::uintptr_t h = nico_x_st.nico_operation();
        nico_plain_of_the_call nico_result;
        auto& nico_result_st = reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(nico_result);
        nico_result_st.nico_wait(x.size(), static_cast<Eigen::Index>(n));
        for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(n); j++) {
          ::nico::auto_chunking::operation_is_shared(h);
          ::nico::auto_chunking::a_vector_holds_the_operation(h);
          nico_result_st.nico_hold_the_column(j, h);
        }
        return nico_result;
      }
    }
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: a column of R
    ////  replicated into n columns (R x n, element k the column's k mod R), or a row of C into n rows (n x C, element
    ////  k = i + j n the row's j), more than min(50, chunk_size) during an evaluation; a column the engine already
    ////  holds for another operation is not read by chunks and keeps the route below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, Vec>::value) {
      if (n >= 0
          && ::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()) * static_cast<long>(n))) {
        nico_plain_of_the_call nico_result;
        if (is_eigen_row_vector<Vec>::value) {
          check_nonnegative("rep_matrix", "rows", n);
          ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(n), static_cast<long>(x.size()),
                                                      ::nico::chunked_functions::index_of_a_replicated_row{
                                                          static_cast<long>(n)});
        } else {
          check_nonnegative("rep_matrix", "cols", n);
          ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(x.size()), static_cast<long>(n),
                                                      ::nico::chunked_functions::index_of_a_replicated_column{
                                                          static_cast<long>(x.size())});
        }
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_matrix>(x, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_matrix, false>(
          [](const auto&... nico_a) { return rep_matrix(nico_a...); }, x, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_matrix(nico_a...); }(x, n));
    } else {
      using v_t = value_type_t<Vec>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<std::decay_t<Vec>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        const auto& x_st = reinterpret_cast<const col_st_t&>(x);
        if (::nico::auto_chunking::more_than_one_chunk()
            && x.size() > 0 && n > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_st.nico_holds_an_operation())
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          if (x_st.nico_holds_an_operation()) {
            const std::uintptr_t h = x_st.nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(x.size(), static_cast<Eigen::Index>(n));
            for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(n); j++) {
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            return out;
          }
        }
      } else if constexpr (std::is_same<std::decay_t<Vec>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool x_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk()
            && x.size() > 0 && n > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          vec_t xv = to_vector(x);
          const auto& x_st = reinterpret_cast<const col_st_t&>(xv);
          if (x_st.nico_holds_an_operation()) {
            const std::uintptr_t h = x_st.nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(static_cast<Eigen::Index>(n), x.size());
            for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); i++) {
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            return out;
          }
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never makes a matrix of vars above
      ////  min(50, chunk_size) elements)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_matrix", ::nico::chunked_functions::elements_of_an_operand(x) * static_cast<long>(n));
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
