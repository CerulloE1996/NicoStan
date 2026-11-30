#pragma once
////
//// ---- Hooks of the nico kernels: which calls auto-chunking takes over (declarations only) --------------------
////
//// The nico_ functions of NicoSIMD ask these hooks first (under NICOSTAN_AUTO_CHUNKING). One-argument functions
//// use kernel_hook (hooks.hpp); two-argument functions, the row-wise log_sum_exp of a matrix's rows and the row
//// sums (densities, GLMs, log_sum_exp, sum_log, dot_product_exp) use the hooks below. A call is taken over only
//// when every argument is of a form the node reads and at least one argument is a var; anything else runs as
//// NicoSIMD runs it.
////
#include <type_traits>
#include <utility>
#include <vector>

namespace nico {
namespace chunked_var {

////
//// ---- The kernels of the nico_ functions not declared in hooks.hpp -------------------------------------------
//// (defined in NicoSIMD/auto_chunking_kernels.hpp)
////
struct kernel_nico_sinh;
struct kernel_nico_cosh;
struct kernel_nico_asinh;
struct kernel_nico_acosh;
struct kernel_nico_atanh;
struct kernel_nico_erfc;
struct kernel_nico_lgamma;
struct kernel_nico_std_normal_log_qf;
struct kernel_nico_log_sum_exp_pair;
struct kernel_nico_log_diff_exp;
struct kernel_nico_inv_Phi_from_log_p;
struct kernel_nico_log_sum_exp_2d;
struct kernel_nico_normal_lpdf;
struct kernel_nico_beta_lpdf;
struct kernel_nico_student_t_id_glm_lpdf;
struct kernel_nico_normal_id_glm_lpdf;
struct kernel_nico_weibull_log_glm_lpdf;
struct kernel_nico_weibull_log_glm_lccdf;
struct kernel_nico_ordered_logistic_glm_lpmf;
struct kernel_nico_log_sum_exp;
struct kernel_nico_sum_log;
struct kernel_nico_dot_product_exp;

////
//// ---- Tags of the nico_ functions with more than one argument, or with a scalar result -----------------------
////
struct tag_nico_log_sum_exp_pair {};
struct tag_nico_log_diff_exp {};
struct tag_nico_inv_Phi_from_log_p {};
struct tag_nico_log_sum_exp_2d {};
struct tag_nico_normal_lpdf {};
struct tag_nico_beta_lpdf {};
struct tag_nico_student_t_id_glm_lpdf {};
struct tag_nico_normal_id_glm_lpdf {};
struct tag_nico_weibull_log_glm_lpdf {};
struct tag_nico_weibull_log_glm_lccdf {};
struct tag_nico_ordered_logistic_glm_lpmf {};
struct tag_nico_log_sum_exp {};
struct tag_nico_sum_log {};
struct tag_nico_dot_product_exp {};

////
//// ---- Forms of the arguments ---------------------------------------------------------------------------------
////
template <typename T>
struct nico_std_vector_of {
      static constexpr bool value = false;
      using scalar = void;
};
template <typename S, typename A>
struct nico_std_vector_of<std::vector<S, A>> {
      static constexpr bool value = true;
      using scalar = S;
};

template <typename T>
constexpr bool nico_is_std_vector_v = nico_std_vector_of<std::decay_t<T>>::value;

template <typename T>
using nico_std_vector_scalar_t = typename nico_std_vector_of<std::decay_t<T>>::scalar;

//// an int, a double or a var
template <typename T>
constexpr bool nico_is_scalar_operand_v = std::is_arithmetic<std::decay_t<T>>::value || is_var_scalar_v<T>;

//// an array of ints, doubles or vars
template <typename T>
constexpr bool nico_is_std_vector_operand_v = nico_is_std_vector_v<T>
                                              && (std::is_arithmetic<nico_std_vector_scalar_t<T>>::value
                                                  || is_var_scalar_v<nico_std_vector_scalar_t<T>>);

//// a column vector: an R-row expression, a vector of double or var, or an array
template <typename T>
constexpr bool nico_is_vector_operand_v = is_chunked_v<T> || is_var_vector_v<T> || is_double_vector_v<T>
                                          || nico_is_std_vector_operand_v<T>;

//// an argument with var values
template <typename T>
constexpr bool nico_is_var_operand_v = is_var_scalar_v<T> || is_chunked_v<T> || is_var_vector_v<T>
                                       || (nico_is_std_vector_operand_v<T>
                                           && is_var_scalar_v<nico_std_vector_scalar_t<T>>);

//// a data column vector or array (no var)
template <typename T>
constexpr bool nico_is_data_vector_v = is_double_vector_v<T>
                                       || (nico_is_std_vector_operand_v<T>
                                           && std::is_arithmetic<nico_std_vector_scalar_t<T>>::value);

//// a matrix with a dynamic number of rows and of columns (never a row vector or a column vector)
template <typename T, typename = void>
struct nico_is_dynamic_matrix : std::false_type {};
template <typename T>
struct nico_is_dynamic_matrix<T, std::void_t<decltype(std::decay_t<T>::ColsAtCompileTime),
                                             decltype(std::decay_t<T>::RowsAtCompileTime),
                                             typename std::decay_t<T>::Scalar>>
    : std::integral_constant<bool, std::decay_t<T>::ColsAtCompileTime == -1
                                   && std::decay_t<T>::RowsAtCompileTime == -1> {};

template <typename T, typename = void>
struct nico_scalar_of_matrix {
      using type = void;
};
template <typename T>
struct nico_scalar_of_matrix<T, std::enable_if_t<nico_is_dynamic_matrix<T>::value>> {
      using type = typename std::decay_t<T>::Scalar;
};

template <typename T>
constexpr bool nico_is_data_matrix_v = nico_is_dynamic_matrix<T>::value
                                       && std::is_arithmetic<typename nico_scalar_of_matrix<T>::type>::value;

template <typename T>
constexpr bool nico_is_var_matrix_v = nico_is_dynamic_matrix<T>::value
                                      && is_var_scalar_v<typename nico_scalar_of_matrix<T>::type>;

template <typename... Ts>
constexpr bool nico_any_var_v = (nico_is_var_operand_v<Ts> || ...);

template <typename... Ts>
constexpr bool nico_any_vector_v = (nico_is_vector_operand_v<Ts> || ...);

template <typename... Ts>
constexpr bool nico_all_scalar_or_vector_v = ((nico_is_scalar_operand_v<Ts> || nico_is_vector_operand_v<Ts>)
                                              && ...);

//// an Eigen column vector or an R-row expression (no array)
template <typename T>
constexpr bool nico_is_eigen_vector_operand_v = is_chunked_v<T> || is_var_vector_v<T> || is_double_vector_v<T>;

////
//// ---- Two-argument row-wise functions ------------------------------------------------------------------------
//// (every argument a scalar or a vector, at least one vector, at least one var)
////
template <typename A, typename B>
constexpr bool nico_pair_takes_over_v = nico_all_scalar_or_vector_v<A, B> && !nico_is_std_vector_v<A>
                                        && !nico_is_std_vector_v<B> && nico_any_vector_v<A, B>
                                        && nico_any_var_v<A, B>;

template <typename A, typename B>
struct hook<tag_nico_log_sum_exp_pair, A, B> {
      static constexpr bool takes_over = nico_pair_takes_over_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

template <typename A, typename B>
struct hook<tag_nico_log_diff_exp, A, B> {
      static constexpr bool takes_over = nico_is_eigen_vector_operand_v<A> && nico_is_eigen_vector_operand_v<B>
                                         && nico_any_var_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

template <typename A, typename B>
struct hook<tag_nico_inv_Phi_from_log_p, A, B> {
      static constexpr bool takes_over = nico_is_eigen_vector_operand_v<A> && nico_is_eigen_vector_operand_v<B>
                                         && nico_any_var_v<A, B>;
      template <typename X, typename Y>
      static auto apply(const X& a, const Y& b);
};

//// the log_sum_exp of each row of a matrix of var (R rows, any number of columns)
template <typename A>
struct hook<tag_nico_log_sum_exp_2d, A> {
      static constexpr bool takes_over = nico_is_var_matrix_v<A>;
      template <typename X>
      static auto apply(const X& a);
};

////
//// ---- Row sums: densities over vectors (propto given as std::integral_constant<bool, propto>) ----------------
////
template <typename P, typename Y, typename Mu, typename Sigma>
struct hook<tag_nico_normal_lpdf, P, Y, Mu, Sigma> {
      static constexpr bool takes_over = nico_all_scalar_or_vector_v<Y, Mu, Sigma>
                                         && nico_any_vector_v<Y, Mu, Sigma>
                                         && nico_any_var_v<Y, Mu, Sigma>;
      template <typename X1, typename X2, typename X3>
      static auto apply(const X1& y, const X2& mu, const X3& sigma);
};

template <typename P, typename Y, typename A, typename B>
struct hook<tag_nico_beta_lpdf, P, Y, A, B> {
      static constexpr bool takes_over = nico_is_eigen_vector_operand_v<Y> && nico_is_eigen_vector_operand_v<A>
                                         && nico_is_eigen_vector_operand_v<B> && nico_any_var_v<Y, A, B>;
      template <typename X1, typename X2, typename X3>
      static auto apply(const X1& y, const X2& a, const X3& b);
};

//// GLMs: y data, x a data matrix of R rows, alpha a scalar or a vector, beta a vector, the rest scalars
template <typename Y, typename X, typename Alpha, typename Beta>
constexpr bool nico_glm_takes_over_v = nico_is_data_vector_v<Y> && nico_is_data_matrix_v<X>
                                       && (nico_is_scalar_operand_v<Alpha>
                                           || nico_is_eigen_vector_operand_v<Alpha>)
                                       && (is_var_vector_v<Beta> || is_double_vector_v<Beta>);

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Nu, typename Sigma>
struct hook<tag_nico_student_t_id_glm_lpdf, P, Y, X, Alpha, Beta, Nu, Sigma> {
      static constexpr bool takes_over = nico_glm_takes_over_v<Y, X, Alpha, Beta>
                                         && nico_is_scalar_operand_v<Nu> && nico_is_scalar_operand_v<Sigma>
                                         && nico_any_var_v<Alpha, Beta, Nu, Sigma>;
      template <typename X1, typename X2, typename X3, typename X4, typename X5, typename X6>
      static auto apply(const X1& y, const X2& x, const X3& alpha, const X4& beta, const X5& nu, const X6& sigma);
};

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Sigma>
struct hook<tag_nico_normal_id_glm_lpdf, P, Y, X, Alpha, Beta, Sigma> {
      static constexpr bool takes_over = nico_glm_takes_over_v<Y, X, Alpha, Beta>
                                         && nico_is_scalar_operand_v<Sigma>
                                         && nico_any_var_v<Alpha, Beta, Sigma>;
      template <typename X1, typename X2, typename X3, typename X4, typename X5>
      static auto apply(const X1& y, const X2& x, const X3& alpha, const X4& beta, const X5& sigma);
};

template <typename P, typename Y, typename X, typename Alpha, typename Beta, typename Shape>
struct hook<tag_nico_weibull_log_glm_lpdf, P, Y, X, Alpha, Beta, Shape> {
      static constexpr bool takes_over = nico_glm_takes_over_v<Y, X, Alpha, Beta>
                                         && nico_is_scalar_operand_v<Shape>
                                         && nico_any_var_v<Alpha, Beta, Shape>;
      template <typename X1, typename X2, typename X3, typename X4, typename X5>
      static auto apply(const X1& y, const X2& x, const X3& alpha, const X4& beta, const X5& shape);
};

template <typename Y, typename X, typename Alpha, typename Beta, typename Shape>
struct hook<tag_nico_weibull_log_glm_lccdf, Y, X, Alpha, Beta, Shape> {
      static constexpr bool takes_over = nico_glm_takes_over_v<Y, X, Alpha, Beta>
                                         && nico_is_scalar_operand_v<Shape>
                                         && nico_any_var_v<Alpha, Beta, Shape>;
      template <typename X1, typename X2, typename X3, typename X4, typename X5>
      static auto apply(const X1& y, const X2& x, const X3& alpha, const X4& beta, const X5& shape);
};

//// ordered logistic GLM: y an array of ints, x a data or var matrix of R rows, beta and cuts vectors
template <typename P, typename Y, typename X, typename Beta, typename Cuts>
struct hook<tag_nico_ordered_logistic_glm_lpmf, P, Y, X, Beta, Cuts> {
      static constexpr bool takes_over = nico_is_std_vector_v<Y>
                                         && std::is_integral<nico_std_vector_scalar_t<Y>>::value
                                         && (nico_is_data_matrix_v<X> || nico_is_var_matrix_v<X>)
                                         && (is_var_vector_v<Beta> || is_double_vector_v<Beta>)
                                         && (is_var_vector_v<Cuts> || is_double_vector_v<Cuts>)
                                         && (nico_is_var_matrix_v<X> || nico_any_var_v<Beta, Cuts>);
      template <typename X1, typename X2, typename X3, typename X4>
      static auto apply(const X1& y, const X2& x, const X3& beta, const X4& cuts);
};

//// reductions of one R-row vector of var, and the weighted sum of exponentials
template <typename A>
struct hook<tag_nico_log_sum_exp, A> {
      static constexpr bool takes_over = is_row_operand_v<A>;
      template <typename X>
      static auto apply(const X& a);
};

template <typename A>
struct hook<tag_nico_sum_log, A> {
      static constexpr bool takes_over = is_row_operand_v<A>;
      template <typename X>
      static auto apply(const X& a);
};

template <typename W, typename A>
struct hook<tag_nico_dot_product_exp, W, A> {
      static constexpr bool takes_over = nico_is_eigen_vector_operand_v<W> && nico_is_eigen_vector_operand_v<A>
                                         && nico_any_var_v<W, A>;
      template <typename X, typename Y>
      static auto apply(const X& w, const Y& a);
};

}  // namespace chunked_var
}  // namespace nico
