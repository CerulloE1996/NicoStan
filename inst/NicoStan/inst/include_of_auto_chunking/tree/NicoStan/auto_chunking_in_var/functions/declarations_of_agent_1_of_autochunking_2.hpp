#pragma once
//// The densities of agent 1 of Autochunking #2 that run chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by each density's own file after Stan's includes,
//// beside the shared declarations; each defined in functions/<name>.hpp, all of them included after the engine by
//// functions/included_by_agent_1_of_autochunking_2.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma);
template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_cdf_by_chunks(const T_y& y,
                                                              const T_loc& mu,
                                                              const T_scale& sigma);
template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lccdf_by_chunks(const T_y& y,
                                                                const T_loc& mu,
                                                                const T_scale& sigma);
template <typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lcdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma);
template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_cdf_by_chunks(const T_y& y,
                                                                const T_scale& y_min,
                                                                const T_shape& alpha);
template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lccdf_by_chunks(const T_y& y,
                                                                  const T_scale& y_min,
                                                                  const T_shape& alpha);

//// (an integer operand of a lpmf or cdf (the counts n), read in place by the chunks as data: one int or a plain
////  std::vector of them, as the Stan language passes an array of int; it holds no var, so it has no place in the
////  operands of the node)
template <typename T_v>
stan::math::var prod_by_chunks(const T_v& v);

template <typename T>
struct is_plain_integers_read_in_place {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, int>::value || std::is_same<D, std::vector<int>>::value;

};
template <bool propto, typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lpmf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi);
template <bool propto, typename T_n, typename T_log_location, typename T_precision>
stan::return_type_t<T_log_location, T_precision> neg_binomial_2_log_lpmf_by_chunks(const T_n& n,
                                                                                   const T_log_location& eta,
                                                                                   const T_precision& phi);
template <bool propto, typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                      const T_shape& alpha,
                                                                      const T_inv_scale& beta);
template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_cdf_by_chunks(const T_n& n,
                                                                          const T_location& mu,
                                                                          const T_precision& phi);
template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lccdf_by_chunks(const T_n& n,
                                                                            const T_location& mu,
                                                                            const T_precision& phi);
template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lcdf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi);
template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_cdf_by_chunks(const T_n& n,
                                                                     const T_shape& alpha,
                                                                     const T_inv_scale& beta);
template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lccdf_by_chunks(const T_n& n,
                                                                       const T_shape& alpha,
                                                                       const T_inv_scale& beta_param);
template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lcdf_by_chunks(const T_n& n,
                                                                      const T_shape& alpha,
                                                                      const T_inv_scale& beta_param);
template <bool propto, typename T_y, typename T_s, typename T_n, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_s, T_loc, T_scale> normal_sufficient_lpdf_by_chunks(const T_y& y_bar,
                                                                               const T_s& s_squared,
                                                                               const T_n& n_obs,
                                                                               const T_loc& mu,
                                                                               const T_scale& sigma);
template <bool propto, typename T_prob>
stan::return_type_t<T_prob> multinomial_lpmf_by_chunks(const std::vector<int>& ns,
                                                       const T_prob& theta);

//// (the operands of an ordered density: the categories plain integers read in place, the locations a plain operand,
////  the cutpoints one plain column or a std::vector of plain columns of numbers or of vars, and at least one var)
template <typename E, typename = void>
struct is_a_plain_column_of_numbers_or_vars : std::false_type {};
template <typename E>
struct is_a_plain_column_of_numbers_or_vars<E, std::enable_if_t<stan::is_eigen_col_vector<std::decay_t<E>>::value>> {

      //// (a column made of its own numbers or vars, whatever its size at compile time: a plain Eigen object, never an
      ////  expression or a map)
      using F = std::decay_t<E>;
      using S = typename F::Scalar;
      //// (Eigen::Matrix<var, -1, 1> is NicoStan's own column of vars, the engine's var_vector, which is not an Eigen
      ////  PlainObjectBase: it is taken by its own name, as is_a_plain_operand does)
      static constexpr bool value = (std::is_same<S, double>::value || stan::is_var<S>::value)
                                    && (std::is_base_of<Eigen::PlainObjectBase<F>, F>::value
                                        || std::is_same<F, Eigen::Matrix<S, -1, 1>>::value
                                        || std::is_same<F, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                                        || std::is_same<F, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                                    && F::ColsAtCompileTime == 1;

};
//// (NicoStan's own column of vars, the engine's var_vector, by its own name, as is_a_plain_operand takes it: the
////  partial specialization above needs Stan's is_eigen_col_vector, which the gdb of round 12 showed is not met for it,
////  as every gate on an array of them was compiled out)
template <>
struct is_a_plain_column_of_numbers_or_vars<Eigen::Matrix<stan::math::var, -1, 1>, void> : std::true_type {};
template <typename T, typename = void>
struct is_plain_cutpoints : is_a_plain_column_of_numbers_or_vars<T> {};
template <typename T>
struct is_plain_cutpoints<T, std::enable_if_t<stan::is_std_vector<std::decay_t<T>>::value>>
    : is_a_plain_column_of_numbers_or_vars<typename std::decay_t<T>::value_type> {};
template <typename T_y, typename T_loc, typename T_cut>
struct takes_plain_ordered_operands {

      static constexpr bool value = is_plain_integers_read_in_place<T_y>::value && is_a_plain_operand<T_loc>::value
                                    && is_plain_cutpoints<T_cut>::value && !stan::is_constant_all<T_loc, T_cut>::value;

};
template <typename T_cut>
inline bool every_vector_is_a_plain_buffer(const T_cut& c);
template <bool propto, typename T_y, typename T_loc, typename T_cut>
stan::return_type_t<T_loc, T_cut> ordered_logistic_lpmf_by_chunks(const T_y& y,
                                                                  const T_loc& lambda,
                                                                  const T_cut& c);
template <bool propto, typename T_y, typename T_loc, typename T_cut>
stan::return_type_t<T_loc, T_cut> ordered_probit_lpmf_by_chunks(const T_y& y,
                                                                const T_loc& lambda,
                                                                const T_cut& c);

//// (the operands of a GLM run by chunks: x a plain matrix of numbers read in place (a matrix of vars is left to the
////  engine), the counts or categories plain integers read in place, beta and the cuts plain columns, alpha and phi
////  plain operands, and at least one var)
template <typename T>
struct is_a_matrix_of_numbers_read_in_place {

      //// (a matrix or a map whose numbers are in memory, read in place: never an expression to be evaluated)
      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<typename D::Scalar, double>::value
                                    && (static_cast<unsigned int>(D::Flags) & Eigen::DirectAccessBit) != 0
                                    && D::RowsAtCompileTime == -1 && D::ColsAtCompileTime == -1;

};
template <typename T_y, typename T_x, typename T_alpha, typename T_beta, typename T_precision>
struct takes_plain_glm_operands {

      static constexpr bool value = is_plain_integers_read_in_place<T_y>::value
                                    && is_a_matrix_of_numbers_read_in_place<T_x>::value
                                    && is_a_plain_operand<T_alpha>::value
                                    && is_a_plain_column_of_numbers_or_vars<T_beta>::value
                                    && is_a_plain_operand<T_precision>::value
                                    && !stan::is_constant_all<T_alpha, T_beta, T_precision>::value;

};
template <typename T_y, typename T_x, typename T_beta, typename T_cuts>
struct takes_plain_ordered_glm_operands {

      static constexpr bool value = is_plain_integers_read_in_place<T_y>::value
                                    && is_a_matrix_of_numbers_read_in_place<T_x>::value
                                    && is_a_plain_column_of_numbers_or_vars<T_beta>::value
                                    && is_a_plain_column_of_numbers_or_vars<T_cuts>::value
                                    && !stan::is_constant_all<T_beta, T_cuts>::value;

};
template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta, typename T_precision>
stan::return_type_t<T_x, T_alpha, T_beta, T_precision> neg_binomial_2_log_glm_lpmf_by_chunks(const T_y& y,
                                                                                            const T_x& x,
                                                                                            const T_alpha& alpha,
                                                                                            const T_beta& beta,
                                                                                            const T_precision& phi);
template <bool propto, typename T_y, typename T_x, typename T_beta, typename T_cuts>
stan::return_type_t<T_x, T_beta, T_cuts> ordered_logistic_glm_lpmf_by_chunks(const T_y& y,
                                                                             const T_x& x,
                                                                             const T_beta& beta,
                                                                             const T_cuts& cuts);

//// (the operands of a multivariate density run by chunks over its observations: y and mu each one plain column or
////  a std::vector of them, at least one of them a std::vector (the observations), the K x K matrix a plain matrix of
////  numbers or of vars, and at least one var)
template <typename T, typename = void>
struct is_a_plain_matrix_of_numbers_or_vars : std::false_type {};
template <typename T>
struct is_a_plain_matrix_of_numbers_or_vars<T, std::enable_if_t<stan::is_eigen<std::decay_t<T>>::value>> {

      using D = std::decay_t<T>;
      using S = typename D::Scalar;
      //// (Eigen::Matrix<var, -1, -1> is NicoStan's own matrix of vars, the engine's var_matrix, which is not an Eigen
      ////  PlainObjectBase: it is taken by its own name)
      static constexpr bool value = (std::is_same<S, double>::value || stan::is_var<S>::value)
                                    && (std::is_base_of<Eigen::PlainObjectBase<D>, D>::value
                                        || std::is_same<D, Eigen::Matrix<S, -1, -1>>::value
                                        || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                        || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value);

};
template <typename T_y, typename T_loc, typename T_covar>
struct takes_plain_multivariate_operands {

      static constexpr bool value = is_plain_cutpoints<T_y>::value && is_plain_cutpoints<T_loc>::value
                                    && is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                                    && (stan::is_std_vector<std::decay_t<T_y>>::value
                                        || stan::is_std_vector<std::decay_t<T_loc>>::value)
                                    && !stan::is_constant_all<T_y, T_loc, T_covar>::value;

};
template <typename T>
inline bool every_column_is_a_plain_buffer(const T& x);
template <typename T>
inline bool a_matrix_is_a_plain_buffer(const T& m);
template <typename T>
inline bool columns_are_read_by_the_body(const T& x);
template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_cholesky_lpdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_covar& L);
template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_lpdf_by_chunks(const T_y& y,
                                                                     const T_loc& mu,
                                                                     const T_covar& Sigma);
template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_prec_lpdf_by_chunks(const T_y& y,
                                                                          const T_loc& mu,
                                                                          const T_covar& Sigma);
//// (the student t densities: y, mu and the K x K matrix as above, and nu one number or one var)
template <typename T_y, typename T_dof, typename T_loc, typename T_covar>
struct takes_plain_multivariate_operands_and_one_nu {

      static constexpr bool value = is_plain_cutpoints<T_y>::value && is_plain_cutpoints<T_loc>::value
                                    && is_a_plain_matrix_of_numbers_or_vars<T_covar>::value
                                    && (std::is_arithmetic<std::decay_t<T_dof>>::value
                                        || std::is_same<std::decay_t<T_dof>, stan::math::var>::value)
                                    && (stan::is_std_vector<std::decay_t<T_y>>::value
                                        || stan::is_std_vector<std::decay_t<T_loc>>::value)
                                    && !stan::is_constant_all<T_y, T_dof, T_loc, T_covar>::value;

};
//// (the matrix densities: every operand a plain matrix or a plain column, of numbers or vars, and at least one of vars)
template <typename... Ts>
struct every_operand_is_a_plain_matrix_or_column {

      static constexpr bool value = ((is_a_plain_matrix_of_numbers_or_vars<Ts>::value
                                      || is_a_plain_column_of_numbers_or_vars<Ts>::value)
                                     && ...)
                                    && !stan::is_constant_all<Ts...>::value;

};
template <bool propto, typename T_y, typename T_covar, typename T_w>
stan::return_type_t<T_y, T_covar, T_w> multi_gp_lpdf_by_chunks(const T_y& y, const T_covar& Sigma, const T_w& w);
template <bool propto, typename T_y, typename T_covar, typename T_w>
stan::return_type_t<T_y, T_covar, T_w> multi_gp_cholesky_lpdf_by_chunks(const T_y& y,
                                                                        const T_covar& L,
                                                                        const T_w& w);
template <bool propto, typename T_y, typename T_Mu, typename T_Sigma, typename T_D>
stan::return_type_t<T_y, T_Mu, T_Sigma, T_D> matrix_normal_prec_lpdf_by_chunks(const T_y& y,
                                                                                const T_Mu& Mu,
                                                                                const T_Sigma& Sigma,
                                                                                const T_D& D);
template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> multi_student_t_lpdf_by_chunks(const T_y& y,
                                                                               const T_dof& nu,
                                                                               const T_loc& mu,
                                                                               const T_scale& Sigma);
template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_dof, T_loc, T_covar> multi_student_t_cholesky_lpdf_by_chunks(const T_y& y,
                                                                                        const T_dof& nu,
                                                                                        const T_loc& mu,
                                                                                        const T_covar& L);

//// (part 0 of the fixed-width removal, 25 Nov: the containers, each defined in its own functions/<name>.hpp;
////  ValueOfTheResult the plain matrix of numbers of the var_value Stan's own overload returns)
template <typename T>
struct is_a_matrix_operand_read_by_chunks;
template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> append_row_of_matrices_by_chunks(const T1& A,
                                                                        const T2& B);
template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> append_col_of_matrices_by_chunks(const T1& A,
                                                                        const T2& B);
template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> diag_pre_multiply_by_chunks(const T1& m1,
                                                                   const T2& m2);
template <typename ValueOfTheResult, typename T1, typename T2>
stan::math::var_value<ValueOfTheResult> diag_post_multiply_by_chunks(const T1& m1,
                                                                    const T2& m2);
//// (cut CDS2 + CDP2: the result's type itself, a var_value or a plain row of vars)
template <typename Result, typename T1, typename T2>
Result columns_dot_product_by_chunks(const T1& v1,
                                     const T2& v2);
template <typename Result, typename T>
Result columns_dot_self_by_chunks(const T& x);
template <typename T>
stan::math::var determinant_by_chunks(const T& m);

}  // namespace chunked_functions
}  // namespace nico
