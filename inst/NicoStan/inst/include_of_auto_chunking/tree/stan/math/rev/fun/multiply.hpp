#ifndef STAN_MATH_REV_FUN_MULTIPLY_HPP
#define STAN_MATH_REV_FUN_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply_declared.hpp>
#include <stdexcept>
#include <cstring>
#include <cstdint>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#endif
#include <type_traits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T1, typename T2, require_all_vector_t<T1, T2>* = nullptr,
          require_not_complex_t<return_type_t<T1, T2>>* = nullptr,
          require_all_not_std_vector_t<T1, T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr>
inline stan::math::var dot_product(const T1& v1, const T2& v2);
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T1, typename T2, require_not_matrix_t<T1>* = nullptr,
          require_matrix_t<T2>* = nullptr,
          require_return_type_t<is_var, T1, T2>* = nullptr,
          require_not_row_and_col_vector_t<T1, T2>* = nullptr>
inline auto multiply(const T1& a, T2&& B);
#endif

/**
 * Return the product of two matrices.
 *
 * This version does not handle row vector times column vector
 *
 * @tparam T1 type of first matrix
 * @tparam T2 type of second matrix
 *
 *
 * @param[in] A first matrix
 * @param[in] B second matrix
 * @return A * B
 */
template <typename T1, typename T2, require_all_matrix_t<T1, T2>* = nullptr,
          require_return_type_t<is_var, T1, T2>* = nullptr,
          require_not_row_and_col_vector_t<T1, T2>* = nullptr>
inline auto multiply(T1&& A, T2&& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov, #2's order, the gap agent 090 found: a plain matrix of vars on either side, the other a plain
  ////  matrix of vars or of numbers; Stan's own product and its own reverse chunk by chunk, functions/multiply.hpp;
  ////  stock's check first)
  if constexpr (::nico::chunked_functions::a_product_of_plain_matrices_of_vars_takes<T1, T2>()) {
    if (::nico::chunked_functions::product_of_plain_matrices_of_vars_runs_by_chunks(A, B)) {
      check_multiplicable("multiply", "A", A, "B", B);
      return ::nico::chunked_functions::product_of_plain_matrices_of_vars_by_chunks(A, B);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  check_multiplicable("multiply", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a product with a var_value matrix and a result or an operand of min(49, chunk_size) elements or more: Stan's own product,
  ////  functions/multiply.hpp, chunk by chunk over the rows (or columns) of the result at the calculator's chunk size,
  ////  its values and adjoints in the store of the evaluation; anything else that big which no route takes stops naming
  ////  the call, never Stan's whole-size body during sampling, rules B03 / G04. The old fixed 32-row blocks with their
  ////  whole arena results are gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr ((is_var_matrix<std::decay_t<T1>>::value || is_var_matrix<std::decay_t<T2>>::value)
                && ::nico::chunked_functions::is_an_operand_of_a_product<T1>()
                && ::nico::chunked_functions::is_an_operand_of_a_product<T2>()) {
    if (::nico::chunked_functions::product_runs_by_chunks(A, B)) {
      return ::nico::chunked_functions::product_by_chunks(A, B);
    }
  }
  //// (agent 087, 25 Nov: the route of a plain matrix of vars on either side moved to the top of the call, outside
  ////  this body, so its result type is the call's own)
  {
    long nico_most = static_cast<long>(A.size()) > static_cast<long>(B.size()) ? static_cast<long>(A.size())
                                                                               : static_cast<long>(B.size());
    if (static_cast<long>(A.rows()) * static_cast<long>(B.cols()) > nico_most) {
      nico_most = static_cast<long>(A.rows()) * static_cast<long>(B.cols());
    }
    if (::nico::chunked_functions::runs_by_chunks(nico_most)) {
      throw std::domain_error(
          "auto-chunking: multiply of min(49, chunk_size) elements or more that no route takes cannot run by chunks yet");
    }
  }
#endif
  if (!is_constant<T2>::value && !is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A(std::forward<T1>(A));
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    auto arena_A_val = to_arena(arena_A.val());
    auto arena_B_val = to_arena(arena_B.val());
    using return_t
        = return_var_matrix_t<decltype(arena_A_val * arena_B_val), T1, T2>;
    arena_t<return_t> res = arena_A_val * arena_B_val;

    reverse_pass_callback(
        [arena_A, arena_B, arena_A_val, arena_B_val, res]() mutable {
          if (is_var_matrix<T1>::value || is_var_matrix<T2>::value) {
            arena_A.adj() += res.adj_op() * arena_B_val.transpose();
            arena_B.adj() += arena_A_val.transpose() * res.adj_op();
          } else {
            auto res_adj = res.adj().eval();
            arena_A.adj() += res_adj * arena_B_val.transpose();
            arena_B.adj() += arena_A_val.transpose() * res_adj;
          }
        });
    return res;
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<double, T1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    using return_t
        = return_var_matrix_t<decltype(arena_A * value_of(B).eval()), T1, T2>;
    arena_t<return_t> res = arena_A * arena_B.val_op();
    reverse_pass_callback([arena_B, arena_A, res]() mutable {
      arena_B.adj() += arena_A.transpose() * res.adj_op();
    });
    return res;
  } else {
    arena_t<promote_scalar_t<var, T1>> arena_A(std::forward<T1>(A));
    arena_t<promote_scalar_t<double, T2>> arena_B = value_of(B);
    using return_t
        = return_var_matrix_t<decltype(value_of(arena_A).eval() * arena_B), T1,
                              T2>;
    arena_t<return_t> res = arena_A.val_op() * arena_B;
    reverse_pass_callback([arena_A, arena_B, res]() mutable {
      arena_A.adj() += res.adj_op() * arena_B.transpose();
    });

    return res;
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value
                || ::nico::chunked_var::every_call_makes_a_row_product<
                    decltype(nico_body_of_the_call())>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(A, B));
    } else {
      if constexpr (!is_var_matrix<T1>::value && !is_var_matrix<T2>::value
                    && !is_eigen_sparse_base<T1>::value && !is_eigen_sparse_base<value_type_t<T1>>::value
                    && !is_eigen_sparse_base<T2>::value && !is_eigen_sparse_base<value_type_t<T2>>::value) {
        using dT1 = std::decay_t<T1>;
        using dT2 = std::decay_t<T2>;
        using mat_v_t = Eigen::Matrix<stan::math::var_value<double>, -1, -1>;
        using col_v_t = Eigen::Matrix<stan::math::var_value<double>, -1, 1>;
        using row_v_t = Eigen::Matrix<stan::math::var_value<double>, 1, -1>;
        using mat_d_t = Eigen::Matrix<double, -1, -1>;
        using col_d_t = Eigen::Matrix<double, -1, 1>;
        using row_d_t = Eigen::Matrix<double, 1, -1>;
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const Eigen::Index R = A.rows();
        const Eigen::Index K = A.cols();
        const Eigen::Index C = B.cols();
        auto nico_is_held = [](const auto& m) -> bool {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same<M, col_v_t>::value) {
            const auto& st = reinterpret_cast<const col_st_t&>(m);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<M, row_v_t>::value) {
            const auto& st = reinterpret_cast<const row_st_t&>(m);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<M, mat_v_t>::value) {
            const auto& st = reinterpret_cast<const mat_st_t&>(m);
            return st.nico_in_columns() || st.nico_in_rows();
          } else if constexpr (std::is_same<M, Eigen::Transpose<const mat_v_t>>::value
                               || std::is_same<M, Eigen::Transpose<mat_v_t>>::value) {
            const auto& st = reinterpret_cast<const mat_st_t&>(m.nestedExpression());
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        const bool nico_any_held = nico_is_held(A) || nico_is_held(B);
        if (K == B.rows() && R > 0 && K > 0 && C > 0) {
          // Route 1: Tall A(R_cut, K) * small B(K, C) -> tall out(R_cut, C) (incl. outer product vec(R_cut) * row(C).)
          if constexpr (std::is_same<nico_plain_of_the_call, mat_v_t>::value) {
            if (K <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
              if constexpr (std::is_same<dT1, col_v_t>::value || std::is_same<dT1, col_d_t>::value) {
                bool col_ready = true;
                if constexpr (std::is_same<dT1, col_v_t>::value) {
                  col_ready = reinterpret_cast<const col_st_t&>(A).nico_holds_an_operation();
                }
                if (col_ready) {
                  mat_v_t out;
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  out_st.nico_wait(R, C);
                  bool all_held = true;
                  for (Eigen::Index j = 0; j < C; j++) {
                    col_v_t cj = stan::math::multiply(B.coeff(0, j), A);
                    const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
                    if (!cj_st.nico_holds_an_operation()) {
                      all_held = false;
                      break;
                    }
                    const std::uintptr_t h = cj_st.nico_operation();
                    ::nico::auto_chunking::operation_is_shared(h);
                    ::nico::auto_chunking::a_vector_holds_the_operation(h);
                    out_st.nico_hold_the_column(j, h);
                  }
                  if (all_held) {
                    return out;
                  }
                }
              } else {
                bool a_col_ready = false;
                if constexpr (std::is_same<dT1, mat_v_t>::value) {
                  a_col_ready = reinterpret_cast<const mat_st_t&>(A).nico_in_columns();
                } else if constexpr (is_constant<T1>::value) {
                  a_col_ready = true;
                }
                if (a_col_ready) {
                  mat_v_t out;
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  out_st.nico_wait(R, C);
                  bool all_held = true;
                  for (Eigen::Index j = 0; j < C; j++) {
                    col_v_t cj;
                    if constexpr (!is_constant<T2>::value) {
                      col_v_t bj(K);
                      for (Eigen::Index k = 0; k < K; k++) {
                        bj.coeffRef(k) = B.coeff(k, j);
                      }
                      cj = stan::math::multiply(A, bj);
                    } else {
                      //// (a column of numbers of K <= 48, route 1's test above, in a buffer of 48, the rule's ceiling, under the
                      ////  engine's own guard; with the guard false the column is not held, the loop's own way out)
                      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48)) {
                      std::array<double, 48> bj_buf{};
                      Eigen::Map<col_d_t> bj(bj_buf.data(), K);
                      for (Eigen::Index k = 0; k < K; k++) {
                        bj.coeffRef(k) = B.coeff(k, j);
                      }
                      cj = stan::math::multiply(A, bj);
                      } else {
                        all_held = false;
                        break;
                      }
                    }
                    const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
                    if (!cj_st.nico_holds_an_operation()) {
                      all_held = false;
                      break;
                    }
                    const std::uintptr_t h = cj_st.nico_operation();
                    ::nico::auto_chunking::operation_is_shared(h);
                    ::nico::auto_chunking::a_vector_holds_the_operation(h);
                    out_st.nico_hold_the_column(j, h);
                  }
                  if (all_held) {
                    return out;
                  }
                }
              }
            }
            // Route 2: Wide small A(R, K) * wide B(K, C_cut) -> wide out(R, C_cut) (incl. outer product vec(R) * row(C_cut).)
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
              if constexpr (std::is_same<dT2, row_v_t>::value || std::is_same<dT2, row_d_t>::value) {
                bool row_ready = true;
                if constexpr (std::is_same<dT2, row_v_t>::value) {
                  row_ready = reinterpret_cast<const row_st_t&>(B).nico_holds_an_operation();
                }
                if (row_ready) {
                  mat_v_t out;
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  out_st.nico_wait_in_rows(R, C);
                  bool all_held = true;
                  for (Eigen::Index i = 0; i < R; i++) {
                    col_v_t ri;
                    if constexpr (std::is_same<dT2, row_v_t>::value) {
                      ri = stan::math::multiply(A.coeff(i, 0), stan::math::to_vector(B));
                    } else {
                      Eigen::Map<const col_d_t> b_vec(B.data(), C);
                      ri = stan::math::multiply(A.coeff(i, 0), b_vec);
                    }
                    const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
                    if (!ri_st.nico_holds_an_operation()) {
                      all_held = false;
                      break;
                    }
                    const std::uintptr_t h = ri_st.nico_operation();
                    ::nico::auto_chunking::operation_is_shared(h);
                    ::nico::auto_chunking::a_vector_holds_the_operation(h);
                    out_st.nico_hold_the_row(i, h);
                  }
                  if (all_held) {
                    return out;
                  }
                }
              } else if constexpr (std::is_same<dT2, mat_v_t>::value) {
                if (reinterpret_cast<const mat_st_t&>(B).nico_in_rows()) {
                  mat_v_t out;
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  out_st.nico_wait_in_rows(R, C);
                  bool all_held = true;
                  for (Eigen::Index i = 0; i < R; i++) {
                    col_v_t acc = stan::math::multiply(A.coeff(i, 0), stan::math::to_vector(stan::math::row(B, 1)));
                    for (Eigen::Index k = 1; k < K; k++) {
                      acc = stan::math::add(
                          acc, stan::math::multiply(A.coeff(i, k), stan::math::to_vector(stan::math::row(B, static_cast<int>(k + 1)))));
                    }
                    const auto& acc_st = reinterpret_cast<const col_st_t&>(acc);
                    if (!acc_st.nico_holds_an_operation()) {
                      all_held = false;
                      break;
                    }
                    const std::uintptr_t h = acc_st.nico_operation();
                    ::nico::auto_chunking::operation_is_shared(h);
                    ::nico::auto_chunking::a_vector_holds_the_operation(h);
                    out_st.nico_hold_the_row(i, h);
                  }
                  if (all_held) {
                    return out;
                  }
                }
              }
            }
          }
          // Route 3: Tall A(R_cut, K) * small b(K, 1) -> tall vec(R_cut) deferred linear combination
          if constexpr (std::is_same<nico_plain_of_the_call, col_v_t>::value
                        && (std::is_same<dT1, mat_v_t>::value || std::is_same<dT1, mat_d_t>::value)) {
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) && C == 1 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
              bool a_col_ready = true;
              if constexpr (std::is_same<dT1, mat_v_t>::value) {
                a_col_ready = reinterpret_cast<const mat_st_t&>(A).nico_in_columns();
              }
              if (a_col_ready) {
                auto a_col = [&A, R](Eigen::Index k) {
                  if constexpr (std::is_same<dT1, mat_v_t>::value) {
                    return stan::math::col(A, static_cast<int>(k + 1));
                  } else {
                    return Eigen::Map<const col_d_t>(A.data() + k * R, R);
                  }
                };
                col_v_t acc = stan::math::multiply(B.coeff(0, 0), a_col(0));
                for (Eigen::Index k = 1; k < K; k++) {
                  acc = stan::math::add(acc, stan::math::multiply(B.coeff(k, 0), a_col(k)));
                }
                if (reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation()) {
                  return acc;
                }
              }
            }
          }
          // Route 4: Inner-cut A(R, K_cut) * B(K_cut, C) -> small out(R, C) / vec(R) / row(C) via deferred dot_product.
          if constexpr ((std::is_same<dT1, mat_v_t>::value || std::is_same<dT1, row_v_t>::value
                         || std::is_same<dT1, row_d_t>::value
                         || std::is_same<dT1, Eigen::Transpose<const mat_d_t>>::value
                         || std::is_same<dT1, Eigen::Transpose<mat_d_t>>::value)
                        && (std::is_same<dT2, mat_v_t>::value || std::is_same<dT2, col_v_t>::value
                            || std::is_same<dT2, mat_d_t>::value || std::is_same<dT2, col_d_t>::value)) {
            //// (cut MU3d: out(R, C)'s total elements under the bound, not each axis apart)
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C))
                && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R * C))
                && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(K)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
              bool a_row_ready = true;
              if constexpr (std::is_same<dT1, mat_v_t>::value) {
                a_row_ready = reinterpret_cast<const mat_st_t&>(A).nico_in_rows();
              } else if constexpr (std::is_same<dT1, row_v_t>::value) {
                a_row_ready = reinterpret_cast<const row_st_t&>(A).nico_holds_an_operation();
              }
              bool b_col_ready = true;
              if constexpr (std::is_same<dT2, mat_v_t>::value) {
                b_col_ready = reinterpret_cast<const mat_st_t&>(B).nico_in_columns();
              } else if constexpr (std::is_same<dT2, col_v_t>::value) {
                b_col_ready = reinterpret_cast<const col_st_t&>(B).nico_holds_an_operation();
              }
              if (a_row_ready && b_col_ready) {
                auto a_row = [&A, K](Eigen::Index i) {
                  if constexpr (std::is_same<dT1, mat_v_t>::value) {
                    return stan::math::to_vector(stan::math::row(A, static_cast<int>(i + 1)));
                  } else if constexpr (std::is_same<dT1, row_v_t>::value) {
                    return stan::math::to_vector(A);
                  } else if constexpr (std::is_same<dT1, row_d_t>::value) {
                    return Eigen::Map<const col_d_t>(A.data(), K);
                  } else {
                    const auto& orig = A.nestedExpression();
                    return Eigen::Map<const col_d_t>(orig.data() + i * K, K);
                  }
                };
                //// (cut MU3b: a column B by reference, never a copy of its K elements for each element of the result)
                auto b_col = [&B, K](Eigen::Index j) -> decltype(auto) {
                  if constexpr (std::is_same<dT2, mat_v_t>::value) {
                    return stan::math::col(B, static_cast<int>(j + 1));
                  } else if constexpr (std::is_same<dT2, col_v_t>::value) {
                    return (B);
                  } else if constexpr (std::is_same<dT2, mat_d_t>::value) {
                    return Eigen::Map<const col_d_t>(B.data() + j * K, K);
                  } else {
                    return (B);
                  }
                };
                nico_plain_of_the_call out(R, C);
                for (Eigen::Index i = 0; i < R; i++) {
                  auto ai = a_row(i);
                  for (Eigen::Index j = 0; j < C; j++) {
                    out.coeffRef(i, j) = stan::math::dot_product(ai, b_col(j));
                  }
                }
                return out;
              }
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(A), ::nico::chunked_functions::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product of a row vector times a column vector as a scalar
 *
 * @tparam T1 type of row vector
 * @tparam T2 type of column vector
 *
 * @param[in] A row vector
 * @param[in] B column vector
 * @return A * B as a scalar
 */
template <typename T1, typename T2, require_all_matrix_t<T1, T2>* = nullptr,
          require_return_type_t<is_var, T1, T2>* = nullptr,
          require_row_and_col_vector_t<T1, T2>* = nullptr>
inline var multiply(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a row vector times a column vector, one a var_value, of min(49, chunk_size) elements or more: Stan's own dot product,
  ////  functions/multiply.hpp, chunk by chunk at the calculator's chunk size; at the top of the call, before the B03
  ////  gate of every_call_is_taken below, which refuses what no route has taken (moved here 25 Nov, round 9: inside
  ////  the body it was never reached); Stan's own check first; the old fixed 32-element blocks are gone (25 Nov), copy
  ////  in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr ((is_var_matrix<T1>::value || is_var_matrix<T2>::value)
                && ::nico::chunked_functions::is_an_operand_of_a_product<T1>()
                && ::nico::chunked_functions::is_an_operand_of_a_product<T2>()) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size()))) {
      check_multiplicable("multiply", "A", A, "B", B);
      return ::nico::chunked_functions::var_matrix_dot_product_by_chunks(A, B);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  check_multiplicable("multiply", "A", A, "B", B);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (anything else that big which no route takes stops naming the call, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size()))) {
    throw std::domain_error(
        "auto-chunking: multiply of a row vector and a column vector of min(49, chunk_size) elements or more that no route "
        "takes cannot run by chunks yet");
  }
#endif
  if (!is_constant<T2>::value && !is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    arena_t<promote_scalar_t<double, T1>> arena_A_val = value_of(arena_A);
    arena_t<promote_scalar_t<double, T2>> arena_B_val = value_of(arena_B);
    var res = arena_A_val.dot(arena_B_val);

    reverse_pass_callback(
        [arena_A, arena_B, arena_A_val, arena_B_val, res]() mutable {
          auto res_adj = res.adj();
          arena_A.adj().array() += res_adj * arena_B_val.transpose().array();
          arena_B.adj().array() += arena_A_val.transpose().array() * res_adj;
        });
    return res;
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
    arena_t<promote_scalar_t<double, T1>> arena_A_val = value_of(A);
    var res = arena_A_val.dot(value_of(arena_B));
    reverse_pass_callback([arena_B, arena_A_val, res]() mutable {
      arena_B.adj().array() += arena_A_val.transpose().array() * res.adj();
    });
    return res;
  } else {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<double, T2>> arena_B_val = value_of(B);
    var res = value_of(arena_A).dot(arena_B_val);
    reverse_pass_callback([arena_A, arena_B_val, res]() mutable {
      arena_A.adj().array() += res.adj() * arena_B_val.transpose().array();
    });
    return res;
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(A, B));
    } else {
      //// (cut MU3: stanc's data row and column, Eigen::Map of the plain double types, as the plain ones; to dot_product)
      if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                     || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, 1, -1>>::value
                     || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)
                    && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)) {
        bool nico_rc_held = false;
        if constexpr (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          const auto& stA = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 1>&>(A);
          nico_rc_held = nico_rc_held || stA.nico_holds_an_operation() || stA.nico_is_a_nuisance_row() || stA.nico_waits();
        }
        if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
          const auto& stB = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(B);
          nico_rc_held = nico_rc_held || stB.nico_holds_an_operation() || stB.nico_is_a_nuisance() || stB.nico_waits();
        }
        if (A.cols() == B.rows() && B.rows() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.rows())) || nico_rc_held)
            && ::nico::auto_chunking::buffer_can_wait(B.rows())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.rows()))) {
          return stan::math::dot_product(A, B);
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(A), ::nico::chunked_functions::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return specified matrix multiplied by specified scalar where at least one
 * input has a scalar type of a `var_value`.
 *
 * @tparam T1 type of the scalar
 * @tparam T2 type of the matrix or expression
 *
 * @param a scalar
 * @param B matrix
 * @return product of matrix and scalar
 */
template <typename T1, typename T2, require_not_matrix_t<T1>* = nullptr,
          require_matrix_t<T2>* = nullptr,
          require_return_type_t<is_var, T1, T2>* = nullptr,
          require_not_row_and_col_vector_t<T1, T2>* = nullptr>
inline auto multiply(const T1& a, T2&& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a number or a var times a var_value matrix of min(49, chunk_size) elements or more: Stan's own a b, chunk by chunk at the
  ////  calculator's chunk size through the elementwise route of a pair with functions/multiply.hpp's struct, the
  ////  result's values and adjoints in the store of the evaluation; at the top of the call, before the B03 gate of
  ////  every_call_is_taken below (moved here 25 Nov, round 9); the old fixed 32-row reverse blocks are gone (25 Nov),
  ////  copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<std::decay_t<T2>>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, B)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::multiply_run_by_chunks>(a, B);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (anything else that big which no route takes stops naming the call, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(B.size()))) {
    throw std::domain_error(
        "auto-chunking: multiply of a scalar and a matrix of min(49, chunk_size) elements or more that no route takes cannot "
        "run by chunks yet");
  }
#endif
  if (!is_constant<T2>::value && !is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    using return_t = return_var_matrix_t<T2, T1, T2>;
    var av = a;
    auto a_val = value_of(av);
    arena_t<return_t> res = a_val * arena_B.val().array();
    reverse_pass_callback([av, a_val, arena_B, res]() mutable {
      for (Eigen::Index j = 0; j < res.cols(); ++j) {
        for (Eigen::Index i = 0; i < res.rows(); ++i) {
          const auto res_adj = res.adj().coeffRef(i, j);
          av.adj() += res_adj * arena_B.val().coeff(i, j);
          arena_B.adj().coeffRef(i, j) += a_val * res_adj;
        }
      }
    });
    return res;
  } else if (!is_constant<T2>::value) {
    double val_a = value_of(a);
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    using return_t = return_var_matrix_t<T2, T1, T2>;
    arena_t<return_t> res = val_a * arena_B.val().array();
    reverse_pass_callback([val_a, arena_B, res]() mutable {
      arena_B.adj().array() += val_a * res.adj().array();
    });
    return res;
  } else {
    var av = a;
    arena_t<promote_scalar_t<double, T2>> arena_B = value_of(B);
    using return_t = return_var_matrix_t<T2, T1, T2>;
    arena_t<return_t> res = av.val() * arena_B.array();
    reverse_pass_callback([av, arena_B, res]() mutable {
      av.adj() += (res.adj().array() * arena_B.array()).sum();
    });
    return res;
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(a, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, a, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(a, B));
    } else {
      //// (cut MU3: stanc's data row, Eigen::Map<Eigen::Matrix<double, 1, -1>>, as the plain one; its B.data() read below)
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)) {
        bool nico_b_held = false;
        if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          const auto& stB = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 1>&>(B);
          nico_b_held = stB.nico_holds_an_operation() || stB.nico_is_a_nuisance_row() || stB.nico_waits();
        }
        if (B.cols() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols())) || nico_b_held) && ::nico::auto_chunking::buffer_can_wait(B.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))) {
          if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return stan::math::transpose(stan::math::multiply(a, stan::math::to_vector(B)));
          } else if constexpr (std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
            //// (cut MU3c, #3's FASTER WAY: stanc's data row lives for the model, so its numbers are read in place as a
            ////  column Map, with no copy pass each gradient)
            return stan::math::transpose(stan::math::multiply(a, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(B.data(), B.size())));
          } else {
            const Eigen::Index _nb = static_cast<Eigen::Index>(B.size());
            double* const _bb = ::nico::auto_chunking::numbers_on_the_arena(_nb);
            std::memcpy(_bb, B.data(), static_cast<std::size_t>(_nb) * sizeof(double));
            return stan::math::transpose(stan::math::multiply(a, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(_bb, _nb)));
          }
        }
      } else if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                           && (std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, -1>>::value
                               || std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value)) {
        const Eigen::Index R = B.rows();
        const Eigen::Index C = B.cols();
        bool nico_bm_held = false;
        if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& stB = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(B);
          nico_bm_held = stB.nico_in_columns() || stB.nico_in_rows();
        }
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_bm_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_bm_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
          using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
          bool b_col_ready = true;
          if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            b_col_ready = reinterpret_cast<const mat_st_t&>(B).nico_in_columns();
          }
          if (b_col_ready) {
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj;
              if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
                cj = stan::math::multiply(a, stan::math::col(B, static_cast<int>(j + 1)));
              } else {
                cj = stan::math::multiply(a, B.col(j));
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if constexpr (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_bm_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_bm_held) && ::nico::auto_chunking::buffer_can_wait(C)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            if (reinterpret_cast<const mat_st_t&>(B).nico_in_rows()) {
              Eigen::Matrix<stan::math::var_value<double>, -1, -1> out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait_in_rows(R, C);
              bool all_held = true;
              for (Eigen::Index i = 0; i < R; i++) {
                Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::multiply(a, stan::math::to_vector(stan::math::row(B, static_cast<int>(i + 1))));
                const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
                if (!ri_st.nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                const std::uintptr_t h = ri_st.nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_row(i, h);
              }
              if (all_held) {
                return out;
              }
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(B)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(B)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return specified matrix multiplied by specified scalar where at least one
 * input has a scalar type of a `var_value`.
 *
 * @tparam T1 type of the matrix or expression
 * @tparam T2 type of the scalar
 *
 * @param A matrix
 * @param B scalar
 * @return product of matrix and scalar
 */
template <typename T1, typename T2, require_matrix_t<T1>* = nullptr,
          require_not_matrix_t<T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr,
          require_not_complex_t<value_type_t<T1>>* = nullptr,
          require_not_complex_t<value_type_t<T2>>* = nullptr,
          require_not_row_and_col_vector_t<T1, T2>* = nullptr>
inline auto multiply(T1&& A, T2&& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return multiply(std::forward<T2>(B), std::forward<T1>(A));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(A, B));
    } else {
      return nico_plain_of_the_call(stan::math::multiply(std::forward<T2>(B), std::forward<T1>(A)));
    }
  } else {
    return stan::math::multiply(std::forward<T2>(B), std::forward<T1>(A));
  }
#endif
}

/**
 * Operator overload for multiplying a `var_value<Matrix>`. At least one input
 *  must be a `var_value<Matrix>` type.
 * @tparam T1 Either a `var_value<Matrix>`, type inheriting from
 * `Eigen::DenseMatrix`, or a scalar
 * @tparam T2 Either a `var_value<Matrix>`, type inheriting from
 * `Eigen::DenseMatrix`, or a scalar
 * @param a The left hand side of the multiplication
 * @param b The right hand side of the multiplication
 */
template <typename T1, typename T2, require_any_var_matrix_t<T1, T2>* = nullptr>
inline auto operator*(T1&& a, T2&& b) {
  return multiply(std::forward<T1>(a), std::forward<T2>(b));
}

}  // namespace math
}  // namespace stan
#endif
