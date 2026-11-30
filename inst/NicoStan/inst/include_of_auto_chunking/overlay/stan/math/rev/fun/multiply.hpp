#ifndef STAN_MATH_REV_FUN_MULTIPLY_HPP
#define STAN_MATH_REV_FUN_MULTIPLY_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <type_traits>

namespace nico {
namespace chunked_var {

#ifndef NICO_CHUNKED_VAR_CAN_BE_HELD
#define NICO_CHUNKED_VAR_CAN_BE_HELD
//// true for the containers a held call can be: a column vector, a row vector or a matrix of var
template <typename T>
inline constexpr bool can_be_held_v
    = std::is_same<T, Eigen::Matrix<stan::math::var, -1, 1>>::value
      || std::is_same<T, Eigen::Matrix<stan::math::var, 1, -1>>::value
      || std::is_same<T, Eigen::Matrix<stan::math::var, -1, -1>>::value;
#endif

}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {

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
  check_multiplicable("multiply", "A", A, "B", B);
  //// cut by A's rows (B whole): held, each piece its rows of A times B, Stan's own multiply on the piece's tape
  using plain_of_the_product = promote_scalar_t<var, plain_type_t<decltype(value_of(A) * value_of(B))>>;
  if constexpr (!is_var_matrix<std::decay_t<T1>>::value && !is_var_matrix<std::decay_t<T2>>::value
                && nico::chunked_var::can_be_held_v<plain_of_the_product>) {
    //// cut by B's columns, or B held (A whole): by its values, each piece its columns of B times A
    if (nico::chunked_var::nico_takes_over_product_by_columns(A, B)) {
      return nico::chunked_var::nico_defer_product_by_columns_as<plain_of_the_product>(A, B);
    }
    //// cut inside (A's columns, B's rows), fewer values than a chunk: each value a closed sum of N terms
    if (nico::chunked_var::nico_takes_over_product_by_its_inner_values(A, B)) {
      return nico::chunked_var::nico_product_by_its_inner_values_as<plain_of_the_product>(A, B);
    }
    if (nico::chunked_var::nico_takes_over_product(A, B)) {
      return nico::chunked_var::nico_defer_product_as<plain_of_the_product>(std::forward<T1>(A), B);
    }
    //// cut anywhere else (A's rows with B's rows or columns, A's columns with the product's values): by its
    //// values in tiles, each the sum over the pieces of the inner values of a block of A times a block of B
    if (nico::chunked_var::nico_takes_over_product_by_tiles(A, B)) {
      return nico::chunked_var::nico_defer_product_by_tiles_as<plain_of_the_product>(A, B);
    }
  }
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
    return return_t(res);
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<double, T1>> arena_A = value_of(A);
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    using return_t
        = return_var_matrix_t<decltype(arena_A * value_of(B).eval()), T1, T2>;
    arena_t<return_t> res = arena_A * arena_B.val_op();
    reverse_pass_callback([arena_B, arena_A, res]() mutable {
      arena_B.adj() += arena_A.transpose() * res.adj_op();
    });
    return return_t(res);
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

    return return_t(res);
  }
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
  check_multiplicable("multiply", "A", A, "B", B);
  //// cut: the dot product of each piece's values (a row vector's piece is read as a column), through the copy
  //// of nico_reduce_sum_static
  if constexpr (!is_var_matrix<T1>::value && !is_var_matrix<T2>::value) {
    if (nico::chunked_var::nico_takes_over(A, B)) {
      return nico::chunked_var::nico_close_rowwise(
          [](const auto& A_, const auto& B_) { return stan::math::dot_product(A_, B_); }, A, B);
    }
  }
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
  //// cut: value by value, held as B's own container, each piece the scalar times its values
  using plain_of_the_product = return_var_matrix_t<T2, T1, T2>;
  if constexpr (!is_var_matrix<std::decay_t<T2>>::value
                && nico::chunked_var::can_be_held_v<plain_of_the_product>) {
    if (nico::chunked_var::nico_takes_over(a, B)) {
      return nico::chunked_var::nico_defer_rowwise_as<plain_of_the_product>(
          B.rows(), B.cols(),
          nico::chunked_var::with_numbers(
              [](const auto& a_, const auto& B_) { return stan::math::multiply(a_, B_); },
              [](const auto& a_, const auto& B_) { return (a_ * B_).eval(); }),
          a, B);
    }
  }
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
    return return_t(res);
  } else if (!is_constant<T2>::value) {
    double val_a = value_of(a);
    arena_t<promote_scalar_t<var, T2>> arena_B(std::forward<T2>(B));
    using return_t = return_var_matrix_t<T2, T1, T2>;
    arena_t<return_t> res = val_a * arena_B.val().array();
    reverse_pass_callback([val_a, arena_B, res]() mutable {
      arena_B.adj().array() += val_a * res.adj().array();
    });
    return return_t(res);
  } else {
    var av = a;
    arena_t<promote_scalar_t<double, T2>> arena_B = value_of(B);
    using return_t = return_var_matrix_t<T2, T1, T2>;
    arena_t<return_t> res = av.val() * arena_B.array();
    reverse_pass_callback([av, arena_B, res]() mutable {
      av.adj() += (res.adj().array() * arena_B.array()).sum();
    });
    return return_t(res);
  }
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
  return multiply(std::forward<T2>(B), std::forward<T1>(A));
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
