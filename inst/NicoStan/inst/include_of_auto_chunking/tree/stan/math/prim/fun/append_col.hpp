#ifndef STAN_MATH_PRIM_FUN_APPEND_COL_HPP
#define STAN_MATH_PRIM_FUN_APPEND_COL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Return the result of appending the second argument matrix after the
 * first argument matrix, that is, putting them side by side, with
 * the first matrix followed by the second matrix.
 *
 * Given input types result in following outputs:
 * (matrix, matrix) -> matrix,
 * (matrix, vector) -> matrix,
 * (vector, matrix) -> matrix,
 * (vector, vector) -> matrix,
 * (row vector, row vector) -> row_vector.
 *
 * @tparam T1 type of the first matrix
 * @tparam T2 type of the second matrix
 *
 * @param A First matrix.
 * @param B Second matrix.
 * @return Result of appending the first matrix followed by the
 * second matrix side by side.
 */
template <typename T1, typename T2, typename = require_all_eigen_t<T1, T2>>
inline auto append_col(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): the result holds A and B, so its count is theirs together)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("append_col", static_cast<long>(A.size() + B.size()));
#endif
  using Eigen::Matrix;
  using T_return = return_type_t<T1, T2>;
  constexpr int row_type
      = (T1::RowsAtCompileTime == 1 && T2::RowsAtCompileTime == 1)
            ? 1
            : -1;

  int Arows = A.rows();
  int Brows = B.rows();
  int Acols = A.cols();
  int Bcols = B.cols();
  check_size_match("append_col", "rows of A", Arows, "rows of B", Brows);

  Matrix<T_return, row_type, -1> result(Arows, Acols + Bcols);
  result.leftCols(Acols) = A.template cast<T_return>();
  result.rightCols(Bcols) = B.template cast<T_return>();
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
    } else {
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      const Eigen::Index R = A.rows();
      const Eigen::Index C1 = A.cols();
      const Eigen::Index C2 = B.cols();
      const Eigen::Index C = C1 + C2;
      check_size_match("append_col", "rows of A", R, "rows of B", B.rows());
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<nico_plain_of_the_call, rv_t>::value) {
        auto nico_is_held = [](const auto& m) -> bool {
          using dt = std::decay_t<decltype(m)>;
          using vt = stan::math::var_value<double>;
          if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, 1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, 1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, 1, -1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, -1>>::value) {
            const auto& st = reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, -1, 0>&>(m);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        const bool any_held = nico_is_held(A) || nico_is_held(B);
        if (C > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (any_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::buffer_can_wait(C)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))
            && (::nico::auto_chunking::element_is_the_engines(A)
                || ::nico::auto_chunking::element_is_the_engines(B))) {
          if (C1 == 0) {
            if constexpr (std::is_same<value_type_t<T2>, stan::math::var_value<double>>::value) {
              return transpose(to_vector(B));
            }
          } else if (C2 == 0) {
            if constexpr (std::is_same<value_type_t<T1>, stan::math::var_value<double>>::value) {
              return transpose(to_vector(A));
            }
          } else {
            return transpose(append_row(to_vector(A), to_vector(B)));
          }
        }
      } else if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                           && std::is_same<nico_plain_of_the_call, mat_t>::value) {
        auto nico_is_held = [](const auto& m) -> bool {
          using dt = std::decay_t<decltype(m)>;
          using vt = stan::math::var_value<double>;
          if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, 1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, 1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, 1, -1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, -1>>::value) {
            const auto& st = reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, -1, 0>&>(m);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        auto nico_is_held_cols = [](const auto& m) -> bool {
          using dt = std::decay_t<decltype(m)>;
          using vt = stan::math::var_value<double>;
          if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, 1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, 1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, -1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, -1, 0>&>(m).nico_in_columns();
          } else {
            return false;
          }
        };
        auto nico_is_held_rows = [](const auto& m) -> bool {
          using dt = std::decay_t<decltype(m)>;
          using vt = stan::math::var_value<double>;
          if constexpr (std::is_same<dt, Eigen::Matrix<vt, 1, -1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
          } else if constexpr (std::is_same<dt, Eigen::Matrix<vt, -1, -1>>::value) {
            return reinterpret_cast<const Eigen::DenseStorage<vt, -1, -1, -1, 0>&>(m).nico_in_rows();
          } else {
            return false;
          }
        };
        const bool any_held_cols = nico_is_held_cols(A) || nico_is_held_cols(B);
        const bool any_held_rows = nico_is_held_rows(A) || nico_is_held_rows(B);
        if (R > 0 && C > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (any_held_cols
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || R >= C) && !any_held_rows
                    && ::nico::auto_chunking::buffer_can_wait(R)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))))) {
          constexpr bool t1_is_var = std::is_same<value_type_t<T1>, stan::math::var_value<double>>::value;
          constexpr bool t2_is_var = std::is_same<value_type_t<T2>, stan::math::var_value<double>>::value;
          constexpr bool t1_ok = t1_is_var || std::is_same<value_type_t<T1>, double>::value;
          constexpr bool t2_ok = t2_is_var || std::is_same<value_type_t<T2>, double>::value;
          if constexpr (t1_ok && t2_ok) {
            auto hold_dbl_col = [&](const auto& d_col) -> vec_t {
              return add(d_col, v_t(0.0));
            };
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < C1; j++) {
              vec_t cj;
              if constexpr (t1_is_var) {
                if constexpr (T1::ColsAtCompileTime == 1) {
                  cj = to_vector(A);
                } else {
                  cj = col(A, static_cast<size_t>(j + 1));
                }
              } else {
                if constexpr (T1::ColsAtCompileTime == 1) {
                  cj = hold_dbl_col(A);
                } else {
                  cj = hold_dbl_col(A.col(j));
                }
              }
              if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (!out_init) {
                out_st.nico_wait(R, C);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            for (Eigen::Index j = 0; all_held && j < C2; j++) {
              vec_t cj;
              if constexpr (t2_is_var) {
                if constexpr (T2::ColsAtCompileTime == 1) {
                  cj = to_vector(B);
                } else {
                  cj = col(B, static_cast<size_t>(j + 1));
                }
              } else {
                if constexpr (T2::ColsAtCompileTime == 1) {
                  cj = hold_dbl_col(B);
                } else {
                  cj = hold_dbl_col(B.col(j));
                }
              }
              if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (!out_init) {
                out_st.nico_wait(R, C);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(C1 + j, h);
            }
            if (all_held && out_init) {
              return out;
            }
          }
        }
        if (R > 0 && C > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (any_held_rows
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || C > R) && !any_held_cols
                    && ::nico::auto_chunking::buffer_can_wait(C)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))) {
          if constexpr (!(T1::ColsAtCompileTime == 1 && T2::ColsAtCompileTime == 1)) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              vec_t ri;
              if (C1 == 0) {
                if constexpr (std::is_same<value_type_t<T2>, stan::math::var_value<double>>::value && T2::ColsAtCompileTime != 1) {
                  ri = to_vector(row(B, static_cast<size_t>(i + 1)));
                } else {
                  all_held = false;
                  break;
                }
              } else if (C2 == 0) {
                if constexpr (std::is_same<value_type_t<T1>, stan::math::var_value<double>>::value && T1::ColsAtCompileTime != 1) {
                  ri = to_vector(row(A, static_cast<size_t>(i + 1)));
                } else {
                  all_held = false;
                  break;
                }
              } else {
                if constexpr (T1::ColsAtCompileTime == 1) {
                  v_t a_i;
                  if constexpr (std::is_same<std::decay_t<T1>, vec_t>::value) {
                    a_i = reinterpret_cast<const col_st_t&>(A).nico_holds_an_operation()
                        ? ::nico::auto_chunking::element_of_a_held_vector(A, i)
                        : A.coeff(i, 0);
                  } else {
                    a_i = v_t(A.coeff(i, 0));
                  }
                  ri = append_row(a_i, to_vector(row(B, static_cast<size_t>(i + 1))));
                } else if constexpr (T2::ColsAtCompileTime == 1) {
                  v_t b_i;
                  if constexpr (std::is_same<std::decay_t<T2>, vec_t>::value) {
                    b_i = reinterpret_cast<const col_st_t&>(B).nico_holds_an_operation()
                        ? ::nico::auto_chunking::element_of_a_held_vector(B, i)
                        : B.coeff(i, 0);
                  } else {
                    b_i = v_t(B.coeff(i, 0));
                  }
                  ri = append_row(to_vector(row(A, static_cast<size_t>(i + 1))), b_i);
                } else {
                  ri = append_row(to_vector(row(A, static_cast<size_t>(i + 1))), to_vector(row(B, static_cast<size_t>(i + 1))));
                }
              }
              if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (!out_init) {
                out_st.nico_wait_in_rows(R, C);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held && out_init) {
              return out;
            }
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

/**
 * Return the result of stacking an scalar on top of the
 * a row vector, with the result being a row vector.
 *
 * This function applies to (scalar, row vector) and returns a
 * row vector.
 *
 * @tparam Scal type of the scalar
 * @tparam RowVec type of the row vector
 *
 * @param A scalar.
 * @param B row vector.
 * @return Result of stacking the scalar on top of the row vector.
 */
template <typename Scal, typename RowVec,
          require_stan_scalar_t<Scal>* = nullptr,
          require_t<is_eigen_row_vector<RowVec>>* = nullptr>
inline Eigen::Matrix<return_type_t<Scal, RowVec>, 1, -1> append_col(
    const Scal& A, const RowVec& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<Scal, RowVec>, 1, -1> {
#endif
  using Eigen::Matrix;
  using T_return = return_type_t<Scal, RowVec>;

  Matrix<T_return, 1, -1> result(B.size() + 1);
  result << A, B.template cast<T_return>();
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
    } else {
      using v_t = return_type_t<Scal, RowVec>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        const Eigen::Index len = B.size() + 1;
        if (B.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::element_is_the_engines(B)) {
          return transpose(append_row(A, to_vector(B)));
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
 * Return the result of stacking a row vector on top of the
 * an scalar, with the result being a row vector.
 *
 * This function applies to (row vector, scalar) and returns a
 * row vector.
 *
 * @tparam RowVec type of the row vector
 * @tparam Scal type of the scalar
 *
 * @param A row vector.
 * @param B scalar.
 * @return Result of stacking the row vector on top of the scalar.
 */
template <typename RowVec, typename Scal,
          require_t<is_eigen_row_vector<RowVec>>* = nullptr,
          require_stan_scalar_t<Scal>* = nullptr>
inline Eigen::Matrix<return_type_t<RowVec, Scal>, 1, -1> append_col(
    const RowVec& A, const Scal& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<RowVec, Scal>, 1, -1> {
#endif
  using Eigen::Matrix;
  using T_return = return_type_t<RowVec, Scal>;

  Matrix<T_return, 1, -1> result(A.size() + 1);
  result << A.template cast<T_return>(), B;
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
    } else {
      using v_t = return_type_t<RowVec, Scal>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        const Eigen::Index len = A.size() + 1;
        if (A.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::element_is_the_engines(A)) {
          return transpose(append_row(to_vector(A), B));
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
