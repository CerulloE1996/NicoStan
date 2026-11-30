#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// What a patched Stan Math function asks before its own body: does auto-chunking take this call over? Only type
//// traits and declarations here (this file is included from inside Stan Math's own headers); the bodies are in
//// chunked_var.hpp, which is included before the model's code.
//// -------------------------------------------------------------------------------------------------------------

#include <type_traits>
#include <utility>

namespace stan {
template <typename T, typename>
struct is_var;
namespace math {
struct square_fun;
struct log1p_fun;
struct log1m_fun;
struct exp_fun;
struct expm1_fun;
struct log_fun;
struct sqrt_fun;
struct inv_logit_fun;
struct log_inv_logit_fun;
struct log1p_exp_fun;
struct lgamma_fun;
}  // namespace math
}  // namespace stan

namespace nico {
namespace chunked_var {

struct tag_add {};
struct tag_subtract {};
struct tag_elt_multiply {};
struct tag_elt_divide {};
struct tag_divide {};
struct tag_multiply {};
struct tag_minus {};
struct tag_sum {};

//// the matrix forms of the same tags (R-row matrices and products with the R rows on the left), specialised in
//// hooks_matrix_forms.hpp
template <typename Tag, typename... Ts>
struct hook_of_matrix_forms {
      static constexpr bool takes_over = false;
};
template <typename F, typename T, typename = void>
struct unary_hook_of_matrix_forms {
      static constexpr bool takes_over = false;
};

////
//// ---- Type traits --------------------------------------------------------------------------------------------
////
template <typename T, typename = void>
struct is_chunked : std::false_type {};
template <typename T>
struct is_chunked<T, std::void_t<typename std::decay_t<decltype(std::declval<const std::decay_t<T>&>().functor())>
                                     ::is_nico_chunked>> : std::true_type {};
template <typename T>
constexpr bool is_chunked_v = is_chunked<std::decay_t<T>>::value;

template <typename T, typename = void>
struct is_column_vector : std::false_type {};
template <typename T>
struct is_column_vector<T, std::void_t<decltype(std::decay_t<T>::ColsAtCompileTime),
                                       typename std::decay_t<T>::Scalar>>
    : std::integral_constant<bool, std::decay_t<T>::ColsAtCompileTime == 1> {};

template <typename T, typename = void>
struct scalar_of_vector {
      using type = void;
};
template <typename T>
struct scalar_of_vector<T, std::enable_if_t<is_column_vector<T>::value>> {
      using type = typename std::decay_t<T>::Scalar;
};

template <typename T>
constexpr bool is_var_scalar_v = stan::is_var<std::decay_t<T>, void>::value;

template <typename T>
constexpr bool is_var_vector_v = is_column_vector<T>::value
                                 && stan::is_var<typename scalar_of_vector<T>::type, void>::value;

template <typename T>
constexpr bool is_double_vector_v = is_column_vector<T>::value
                                    && std::is_arithmetic<typename scalar_of_vector<T>::type>::value;

template <typename T>
constexpr bool is_operand_v = is_chunked_v<T> || is_var_vector_v<T> || is_double_vector_v<T> || is_var_scalar_v<T>
                              || std::is_arithmetic<std::decay_t<T>>::value;

template <typename T>
constexpr bool is_row_operand_v = is_chunked_v<T> || is_var_vector_v<T>;

////
//// ---- Which calls are taken over -----------------------------------------------------------------------------
////
//// row-wise binary functions: both arguments operands, at least one an R-row expression of var
template <typename A, typename B>
constexpr bool binary_takes_over_v = is_operand_v<A> && is_operand_v<B>
                                     && (is_row_operand_v<A> || is_row_operand_v<B>);

template <typename Tag, typename... Ts>
struct hook {
      static constexpr bool takes_over = false;
};

template <typename A, typename B>
struct hook<tag_add, A, B> {
      static constexpr bool takes_over = binary_takes_over_v<A, B>
                                         || hook_of_matrix_forms<tag_add, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook<tag_subtract, A, B> {
      static constexpr bool takes_over = binary_takes_over_v<A, B>
                                         || hook_of_matrix_forms<tag_subtract, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook<tag_elt_multiply, A, B> {
      static constexpr bool takes_over = binary_takes_over_v<A, B>
                                         || hook_of_matrix_forms<tag_elt_multiply, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook<tag_elt_divide, A, B> {
      static constexpr bool takes_over = binary_takes_over_v<A, B>
                                         || hook_of_matrix_forms<tag_elt_divide, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};
template <typename A, typename B>
struct hook<tag_divide, A, B> {
      static constexpr bool takes_over = binary_takes_over_v<A, B>
                                         || hook_of_matrix_forms<tag_divide, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// multiply: a scalar times an R-row expression; the matrix products are in hooks_matrix_forms.hpp
template <typename T, typename = void>
struct is_double_matrix : std::false_type {};
template <typename T>
struct is_double_matrix<T, std::void_t<decltype(std::decay_t<T>::ColsAtCompileTime),
                                       typename std::decay_t<T>::Scalar>>
    : std::integral_constant<bool, std::decay_t<T>::ColsAtCompileTime != 1
                                   && std::decay_t<T>::RowsAtCompileTime != 1
                                   && std::is_arithmetic<typename std::decay_t<T>::Scalar>::value> {};

//// a row vector (one row, data or var): times a column vector it is one var, a dot product (multiply.hpp:90)
template <typename T, typename = void>
struct is_row_vector_operand : std::false_type {};
template <typename T>
struct is_row_vector_operand<T, std::void_t<decltype(std::decay_t<T>::RowsAtCompileTime),
                                            typename std::decay_t<T>::Scalar>>
    : std::integral_constant<bool, std::decay_t<T>::RowsAtCompileTime == 1
                                   && std::decay_t<T>::ColsAtCompileTime != 1> {};

template <typename A, typename B>
struct hook<tag_multiply, A, B> {
      static constexpr bool a_is_scalar = is_var_scalar_v<A> || std::is_arithmetic<std::decay_t<A>>::value;
      static constexpr bool b_is_scalar = is_var_scalar_v<B> || std::is_arithmetic<std::decay_t<B>>::value;
      static constexpr bool scalar_times_rows = (a_is_scalar && is_row_operand_v<B>)
                                                || (b_is_scalar && is_row_operand_v<A>);
      static constexpr bool row_vector_times_rows = is_row_vector_operand<A>::value && is_chunked_v<B>;
      static constexpr bool takes_over = scalar_times_rows || row_vector_times_rows
                                         || hook_of_matrix_forms<tag_multiply, A, B>::takes_over;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

template <typename A>
struct hook<tag_minus, A> {
      static constexpr bool takes_over = is_row_operand_v<A> || hook_of_matrix_forms<tag_minus, A>::takes_over;
      template <typename X>
      static auto apply(const X& a);
};

//// sum closes a chain into one scalar node; a plain vector of var is summed by Stan
template <typename A>
struct hook<tag_sum, A> {
      static constexpr bool takes_over = is_chunked_v<A> || hook_of_matrix_forms<tag_sum, A>::takes_over;
      template <typename X>
      static auto apply(const X& a);
};

//// elementwise functions reached through apply_scalar_unary: F is Stan's own functor (log1p_fun, exp_fun, ...)
template <typename F>
struct op_of {
      using type = void;
};

struct op_square;
struct op_log1p;
struct op_log1m;
struct op_exp;
struct op_expm1;
struct op_log;
struct op_sqrt;
struct op_inv_logit;
struct op_log_inv_logit;
struct op_log1p_exp;
struct op_lgamma;

template <> struct op_of<stan::math::square_fun> { using type = op_square; };
template <> struct op_of<stan::math::log1p_fun> { using type = op_log1p; };
template <> struct op_of<stan::math::log1m_fun> { using type = op_log1m; };
template <> struct op_of<stan::math::exp_fun> { using type = op_exp; };
template <> struct op_of<stan::math::expm1_fun> { using type = op_expm1; };
template <> struct op_of<stan::math::log_fun> { using type = op_log; };
template <> struct op_of<stan::math::sqrt_fun> { using type = op_sqrt; };
template <> struct op_of<stan::math::inv_logit_fun> { using type = op_inv_logit; };
template <> struct op_of<stan::math::log_inv_logit_fun> { using type = op_log_inv_logit; };
template <> struct op_of<stan::math::log1p_exp_fun> { using type = op_log1p_exp; };
template <> struct op_of<stan::math::lgamma_fun> { using type = op_lgamma; };

template <typename F, typename T>
struct unary_hook {
      static constexpr bool takes_over = (!std::is_void<typename op_of<F>::type>::value && is_row_operand_v<T>)
                                         || unary_hook_of_matrix_forms<F, T>::takes_over;
      template <typename X>
      static auto apply(const X& a);
};

//// elementwise nico_ functions: K is the whole-chunk kernel of the nico_ function (value and derivative)
struct kernel_nico_exp;
struct kernel_nico_expm1;
struct kernel_nico_log;
struct kernel_nico_log1p;
struct kernel_nico_log1m;
struct kernel_nico_log1p_exp;
struct kernel_nico_log1m_exp;
struct kernel_nico_inv_logit;
struct kernel_nico_log_inv_logit;
struct kernel_nico_log1m_inv_logit;
struct kernel_nico_logit;
struct kernel_nico_tanh;
struct kernel_nico_square;
struct kernel_nico_sqrt;
struct kernel_nico_Phi;
struct kernel_nico_log_Phi;
struct kernel_nico_inv_Phi;
struct kernel_nico_Phi_approx;
struct kernel_nico_log_Phi_approx;
struct kernel_nico_inv_Phi_approx;
struct kernel_nico_inv_Phi_approx_from_logit_prob;

template <typename K, typename T>
struct kernel_hook {
      static constexpr bool takes_over = is_row_operand_v<T>;
      template <typename X>
      static auto apply(const X& a);
};

}  // namespace chunked_var
}  // namespace nico
#include <NicoStan/auto_chunking_in_var/hooks_densities.hpp>
#include <NicoStan/auto_chunking_in_var/hooks_gathers.hpp>
#include <NicoStan/auto_chunking_in_var/hooks_reductions.hpp>
#include <NicoStan/auto_chunking_in_var/hooks_matrix_forms.hpp>
#include <NicoStan/auto_chunking_in_var/hooks_nico_kernels.hpp>
