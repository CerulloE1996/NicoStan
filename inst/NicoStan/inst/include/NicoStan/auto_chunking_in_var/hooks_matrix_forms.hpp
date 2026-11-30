#pragma once
////
//// ---- Hooks of the matrix forms: which calls auto-chunking takes over (declarations only) --------------------
////
//// R-row matrices (an Eigen matrix of var with more than one column, or a deferred matrix expression):
//// elementwise operations, the functions of apply_scalar_unary, sum; products with the R rows on the LEFT (a
//// matrix of R rows times a small vector or a small matrix, var or data alike); rows_dot_product,
//// columns_dot_product, diag_pre_multiply, diag_post_multiply. Row vectors are never taken over.
////
namespace Eigen {
template <typename Derived>
class MatrixBase;
}  // namespace Eigen

namespace nico {
namespace chunked_var {

struct tag_rows_dot_product {};
struct tag_columns_dot_product {};
struct tag_diag_pre_multiply {};
struct tag_diag_post_multiply {};

////
//// ---- Type traits of the matrix forms ------------------------------------------------------------------------
////
template <typename T, typename = void>
struct is_chunked_matrix : std::false_type {};
template <typename T>
struct is_chunked_matrix<T, std::void_t<typename std::decay_t<decltype(std::declval<const std::decay_t<T>&>()
                                                                           .functor())>::is_nico_chunked_matrix>>
    : std::true_type {};
template <typename T>
constexpr bool is_chunked_matrix_v = is_chunked_matrix<std::decay_t<T>>::value;

//// the scalar of an Eigen matrix or matrix expression (void for anything else)
template <typename T, typename = void>
struct scalar_of_eigen_matrix {
      using type = void;
};
template <typename T>
struct scalar_of_eigen_matrix<T, std::enable_if_t<std::is_base_of<Eigen::MatrixBase<std::decay_t<T>>,
                                                                  std::decay_t<T>>::value>> {
      using type = typename std::decay_t<T>::Scalar;
};

template <typename T>
constexpr bool is_eigen_matrix_v = !std::is_void<typename scalar_of_eigen_matrix<T>::type>::value;

template <typename T>
constexpr bool nico_has_var_scalar() {

      if constexpr (is_eigen_matrix_v<T>) {
            return stan::is_var<typename scalar_of_eigen_matrix<T>::type, void>::value;
      } else {
            return false;
      }

}

template <typename T>
constexpr bool nico_has_double_scalar() {

      if constexpr (is_eigen_matrix_v<T>) {
            return std::is_arithmetic<typename scalar_of_eigen_matrix<T>::type>::value;
      } else {
            return false;
      }

}

//// a full matrix: neither a column vector nor a row vector (at compile time)
template <typename T>
constexpr bool nico_is_full_matrix() {

      if constexpr (is_eigen_matrix_v<T>) {
            return std::decay_t<T>::RowsAtCompileTime != 1 && std::decay_t<T>::ColsAtCompileTime != 1;
      } else {
            return false;
      }

}

//// a column vector (at compile time)
template <typename T>
constexpr bool nico_is_column_vector() {

      if constexpr (is_eigen_matrix_v<T>) {
            return std::decay_t<T>::ColsAtCompileTime == 1;
      } else {
            return false;
      }

}

template <typename T>
constexpr bool is_var_full_matrix_v = nico_is_full_matrix<T>() && nico_has_var_scalar<T>();
template <typename T>
constexpr bool is_full_matrix_v = nico_is_full_matrix<T>() && (nico_has_var_scalar<T>()
                                                               || nico_has_double_scalar<T>());
template <typename T>
constexpr bool is_column_vector_of_var_or_double_v = nico_is_column_vector<T>()
                                                     && (nico_has_var_scalar<T>() || nico_has_double_scalar<T>());
template <typename T>
constexpr bool is_scalar_operand_v = is_var_scalar_v<T> || std::is_arithmetic<std::decay_t<T>>::value;

////
//// ---- Which calls are taken over -----------------------------------------------------------------------------
////
//// elementwise: matrices or scalars, at least one an R-row matrix of var (or a deferred matrix expression)
template <typename A, typename B>
constexpr bool matrix_binary_takes_over_v = (is_full_matrix_v<A> || is_scalar_operand_v<A>)
                                            && (is_full_matrix_v<B> || is_scalar_operand_v<B>)
                                            && (is_var_full_matrix_v<A> || is_var_full_matrix_v<B>);

//// products with the R rows on the left: A a full matrix, B a column vector or a full matrix, one of var
template <typename A, typename B>
constexpr bool matrix_product_takes_over_v = is_full_matrix_v<A>
                                             && (is_column_vector_of_var_or_double_v<B> || is_full_matrix_v<B>)
                                             && (nico_has_var_scalar<A>() || nico_has_var_scalar<B>());

template <typename A, typename B>
struct hook_of_matrix_forms<tag_add, A, B> {
      static constexpr bool takes_over = matrix_binary_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook_of_matrix_forms<tag_subtract, A, B> {
      static constexpr bool takes_over = matrix_binary_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook_of_matrix_forms<tag_elt_multiply, A, B> {
      static constexpr bool takes_over = matrix_binary_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook_of_matrix_forms<tag_elt_divide, A, B> {
      static constexpr bool takes_over = matrix_binary_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook_of_matrix_forms<tag_divide, A, B> {
      static constexpr bool takes_over = matrix_binary_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// multiply: a scalar times an R-row matrix (elementwise), or a product with the R rows on the left
template <typename A, typename B>
struct hook_of_matrix_forms<tag_multiply, A, B> {
      static constexpr bool scalar_and_matrix = matrix_binary_takes_over_v<A, B>
                                                && (is_scalar_operand_v<A> || is_scalar_operand_v<B>);
      static constexpr bool product = matrix_product_takes_over_v<A, B>;
      static constexpr bool takes_over = scalar_and_matrix || product;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

template <typename A>
struct hook_of_matrix_forms<tag_minus, A> {
      static constexpr bool takes_over = is_var_full_matrix_v<A>;
      template <typename X>
      static auto apply(const X& a);
};

//// sum closes a deferred matrix expression into one scalar node; a plain matrix of var is summed by Stan
template <typename A>
struct hook_of_matrix_forms<tag_sum, A> {
      static constexpr bool takes_over = is_chunked_matrix_v<A>;
      template <typename X>
      static auto apply(const X& a);
};

//// the functions of apply_scalar_unary on an R-row matrix of var (F: Stan's own functor, as unary_hook)
template <typename F, typename T>
struct unary_hook_of_matrix_forms<F, T, std::enable_if_t<!std::is_void<typename op_of<F>::type>::value
                                                         && is_var_full_matrix_v<T>>> {
      static constexpr bool takes_over = true;
      template <typename X>
      static auto apply(const X& a);
};

//// rows_dot_product: two column vectors (elementwise) or two full matrices of the same R rows
template <typename A, typename B>
struct hook<tag_rows_dot_product, A, B> {
      static constexpr bool vectors = (is_row_operand_v<A> || is_column_vector_of_var_or_double_v<A>)
                                      && (is_row_operand_v<B> || is_column_vector_of_var_or_double_v<B>)
                                      && (is_row_operand_v<A> || is_row_operand_v<B>);
      static constexpr bool matrices = is_full_matrix_v<A> && is_full_matrix_v<B>
                                       && (is_var_full_matrix_v<A> || is_var_full_matrix_v<B>);
      static constexpr bool takes_over = vectors || matrices;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// columns_dot_product: one sum over the R rows per column (closes the chain into K values)
template <typename A, typename B>
struct hook<tag_columns_dot_product, A, B> {
      static constexpr bool vectors = (is_row_operand_v<A> || is_column_vector_of_var_or_double_v<A>)
                                      && (is_row_operand_v<B> || is_column_vector_of_var_or_double_v<B>)
                                      && (is_row_operand_v<A> || is_row_operand_v<B>);
      static constexpr bool matrices = is_full_matrix_v<A> && is_full_matrix_v<B>
                                       && (is_var_full_matrix_v<A> || is_var_full_matrix_v<B>);
      static constexpr bool takes_over = vectors || matrices;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// diag_pre_multiply(v, M): row i of M times v[i] (v a column vector of the R rows)
template <typename A, typename B>
struct hook<tag_diag_pre_multiply, A, B> {
      static constexpr bool takes_over = (is_row_operand_v<A> || is_column_vector_of_var_or_double_v<A>)
                                         && is_full_matrix_v<B>
                                         && (is_row_operand_v<A> || is_var_full_matrix_v<B>);
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// diag_post_multiply(M, v): column j of M times v[j] (v small, one value per column)
template <typename A, typename B>
struct hook<tag_diag_post_multiply, A, B> {
      static constexpr bool takes_over = is_full_matrix_v<A>
                                         && (is_row_operand_v<B> || is_column_vector_of_var_or_double_v<B>)
                                         && (is_var_full_matrix_v<A> || is_row_operand_v<B>);
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

}  // namespace chunked_var
}  // namespace nico
