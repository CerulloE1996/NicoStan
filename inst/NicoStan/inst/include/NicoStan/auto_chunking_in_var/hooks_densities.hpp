#pragma once
////
//// ---- Hooks of the densities: which calls auto-chunking takes over (declarations only) ----
////
//// The hook of a Stan Math density reads propto from the density's own template (its first template parameter,
//// named propto in every prim/prob density). The density's overload without propto finds the value below
//// instead (2: not known), so its hook never takes the call; that overload calls the density's own template,
//// whose hook does.
////
#include <type_traits>
#include <vector>

namespace stan {
namespace math {

constexpr int propto = 2;

}  // namespace math
}  // namespace stan

namespace nico {
namespace chunked_var {

////
//// ---- The tag of a density: its kernel and its propto (0 or 1; 2 = not known) --------------------------------
////
template <typename K, int P>
struct tag_density {};

//// elementwise densities: every argument a scalar or R rows
struct kernel_normal_lpdf;
struct kernel_std_normal_lpdf;
struct kernel_student_t_lpdf;
struct kernel_cauchy_lpdf;
struct kernel_logistic_lpdf;
struct kernel_double_exponential_lpdf;
struct kernel_gumbel_lpdf;
struct kernel_lognormal_lpdf;
struct kernel_exponential_lpdf;
struct kernel_gamma_lpdf;
struct kernel_inv_gamma_lpdf;
struct kernel_weibull_lpdf;
struct kernel_rayleigh_lpdf;
struct kernel_chi_square_lpdf;
struct kernel_inv_chi_square_lpdf;
struct kernel_scaled_inv_chi_square_lpdf;
struct kernel_pareto_lpdf;
struct kernel_pareto_type_2_lpdf;
struct kernel_frechet_lpdf;
struct kernel_uniform_lpdf;
struct kernel_beta_lpdf;
struct kernel_beta_proportion_lpdf;
struct kernel_skew_normal_lpdf;
struct kernel_exp_mod_normal_lpdf;
struct kernel_bernoulli_lpmf;
struct kernel_bernoulli_logit_lpmf;
struct kernel_binomial_lpmf;
struct kernel_binomial_logit_lpmf;
struct kernel_poisson_lpmf;
struct kernel_poisson_log_lpmf;
struct kernel_neg_binomial_2_lpmf;
struct kernel_neg_binomial_2_log_lpmf;

//// densities with a shared cut-point vector, and the GLMs (rows of x, a shared coefficient vector)
struct kernel_ordered_logistic_lpmf;
struct kernel_ordered_logistic_glm_lpmf;
struct kernel_poisson_log_glm_lpmf;
struct kernel_bernoulli_logit_glm_lpmf;
struct kernel_normal_id_glm_lpdf;

////
//// ---- What each argument of a density is: a scalar or R rows, data or var -----------------------------------
////
enum density_kind : int {
      density_not_taken = 0,
      density_data_scalar = 1,
      density_var_scalar = 2,
      density_data_rows = 3,
      density_var_rows = 4
};

template <typename T, typename = void>
struct nico_density_value_type_is_arithmetic : std::false_type {};
template <typename T>
struct nico_density_value_type_is_arithmetic<T, std::void_t<typename T::value_type>>
    : std::is_arithmetic<typename T::value_type> {};

//// a var of one double (never a var of a matrix)
template <typename T>
constexpr bool nico_density_is_var_double_v = stan::is_var<std::decay_t<T>, void>::value
                                              && nico_density_value_type_is_arithmetic<std::decay_t<T>>::value;

template <typename T, typename = void>
struct nico_density_eigen_shape {
      static constexpr bool is_eigen = false;
      static constexpr bool is_one_dimensional = false;
      using scalar = void;
};
template <typename T>
struct nico_density_eigen_shape<T, std::void_t<decltype(T::RowsAtCompileTime), decltype(T::ColsAtCompileTime),
                                               typename T::Scalar>> {
      static constexpr bool is_eigen = !stan::is_var<T, void>::value;
      static constexpr bool is_one_dimensional = T::RowsAtCompileTime == 1 || T::ColsAtCompileTime == 1;
      static constexpr bool has_dynamic_rows = T::RowsAtCompileTime != 1;
      using scalar = typename T::Scalar;
};

template <typename T>
struct nico_density_std_vector {
      static constexpr bool value = false;
      using scalar = void;
};
template <typename S, typename A>
struct nico_density_std_vector<std::vector<S, A>> {
      static constexpr bool value = true;
      using scalar = S;
};

template <typename S>
constexpr int nico_density_kind_of_rows() {

      if constexpr (std::is_arithmetic<S>::value) {
            return density_data_rows;
      } else if constexpr (nico_density_is_var_double_v<S>) {
            return density_var_rows;
      } else {
            return density_not_taken;
      }

}

template <typename T>
constexpr int nico_density_kind() {

      using D = std::decay_t<T>;
      using E = nico_density_eigen_shape<D>;
      if constexpr (is_chunked_v<D>) {
            return density_var_rows;
      } else if constexpr (std::is_arithmetic<D>::value) {
            return density_data_scalar;
      } else if constexpr (nico_density_is_var_double_v<D>) {
            return density_var_scalar;
      } else if constexpr (nico_density_std_vector<D>::value) {
            return nico_density_kind_of_rows<typename nico_density_std_vector<D>::scalar>();
      } else if constexpr (E::is_eigen && E::is_one_dimensional) {
            return nico_density_kind_of_rows<typename E::scalar>();
      } else {
            return density_not_taken;
      }

}

template <typename T>
constexpr bool nico_density_is_var_v = nico_density_kind<T>() == density_var_scalar
                                       || nico_density_kind<T>() == density_var_rows;

//// a matrix of R rows (a GLM's x): data or var, its rows not fixed at one
template <typename T>
constexpr int nico_density_matrix_kind() {

      using D = std::decay_t<T>;
      using E = nico_density_eigen_shape<D>;
      if constexpr (!E::is_eigen || is_chunked_v<D>) {
            return density_not_taken;
      } else if constexpr (E::is_one_dimensional || !E::has_dynamic_rows) {
            return density_not_taken;
      } else {
            return nico_density_kind_of_rows<typename E::scalar>();
      }

}

//// a shared column vector (a GLM's coefficients, the cut-points): data or var
template <typename T>
constexpr int nico_density_shared_vector_kind() {

      using D = std::decay_t<T>;
      using E = nico_density_eigen_shape<D>;
      if constexpr (!E::is_eigen || is_chunked_v<D>) {
            return density_not_taken;
      } else if constexpr (std::decay_t<D>::ColsAtCompileTime != 1) {
            return density_not_taken;
      } else {
            return nico_density_kind_of_rows<typename E::scalar>();
      }

}

////
//// ---- Which calls each kind of density takes over ----------------------------------------------------------
////
//// elementwise: every argument a scalar or R rows, at least one argument R rows of var
template <typename... Ts>
constexpr bool nico_density_elementwise_takes_over() {

      constexpr bool all_taken = ((nico_density_kind<Ts>() != density_not_taken) && ...);
      constexpr bool any_var_rows = ((nico_density_kind<Ts>() == density_var_rows) || ...);
      return all_taken && any_var_rows;

}

template <typename K>
struct nico_density_rule {
      template <typename... Ts>
      static constexpr bool takes_over() {
            return nico_density_elementwise_takes_over<Ts...>();
      }
};

//// ordered_logistic(y | lambda, c): y integers, lambda R rows of var, c one cut-point vector
template <>
struct nico_density_rule<kernel_ordered_logistic_lpmf> {
      template <typename Y, typename L, typename C>
      static constexpr bool takes_over() {
            using SY = typename nico_density_std_vector<std::decay_t<Y>>::scalar;
            constexpr bool y_integer = std::is_integral<std::decay_t<Y>>::value
                                       || std::is_integral<SY>::value;
            return y_integer && nico_density_kind<L>() == density_var_rows
                   && nico_density_shared_vector_kind<C>() != density_not_taken;
      }
};

//// the GLMs: x a matrix of R rows; R rows of var among x, alpha (and y and sigma for normal_id_glm)
template <>
struct nico_density_rule<kernel_poisson_log_glm_lpmf> {
      template <typename Y, typename X, typename A, typename B>
      static constexpr bool takes_over() {
            return nico_density_kind<Y>() != density_not_taken && !nico_density_is_var_v<Y>
                   && nico_density_matrix_kind<X>() != density_not_taken
                   && nico_density_kind<A>() != density_not_taken
                   && nico_density_shared_vector_kind<B>() != density_not_taken
                   && (nico_density_matrix_kind<X>() == density_var_rows
                       || nico_density_kind<A>() == density_var_rows);
      }
};

template <>
struct nico_density_rule<kernel_bernoulli_logit_glm_lpmf> : nico_density_rule<kernel_poisson_log_glm_lpmf> {};

template <>
struct nico_density_rule<kernel_ordered_logistic_glm_lpmf> {
      template <typename Y, typename X, typename B, typename C>
      static constexpr bool takes_over() {
            return nico_density_kind<Y>() != density_not_taken && !nico_density_is_var_v<Y>
                   && nico_density_matrix_kind<X>() == density_var_rows
                   && nico_density_shared_vector_kind<B>() != density_not_taken
                   && nico_density_shared_vector_kind<C>() != density_not_taken;
      }
};

template <>
struct nico_density_rule<kernel_normal_id_glm_lpdf> {
      template <typename Y, typename X, typename A, typename B, typename S>
      static constexpr bool takes_over() {
            return nico_density_kind<Y>() != density_not_taken
                   && nico_density_matrix_kind<X>() != density_not_taken
                   && nico_density_kind<A>() != density_not_taken
                   && nico_density_shared_vector_kind<B>() != density_not_taken
                   && nico_density_kind<S>() != density_not_taken
                   && (nico_density_kind<Y>() == density_var_rows
                       || nico_density_matrix_kind<X>() == density_var_rows
                       || nico_density_kind<A>() == density_var_rows
                       || nico_density_kind<S>() == density_var_rows);
      }
};

////
//// ---- The tag of each density, by its own name (the name the overlay plan gives) -----------------------------
////
template <int P> using tag_normal_lpdf = tag_density<kernel_normal_lpdf, P>;
template <int P> using tag_std_normal_lpdf = tag_density<kernel_std_normal_lpdf, P>;
template <int P> using tag_student_t_lpdf = tag_density<kernel_student_t_lpdf, P>;
template <int P> using tag_exponential_lpdf = tag_density<kernel_exponential_lpdf, P>;
template <int P> using tag_lognormal_lpdf = tag_density<kernel_lognormal_lpdf, P>;
template <int P> using tag_weibull_lpdf = tag_density<kernel_weibull_lpdf, P>;
template <int P> using tag_inv_gamma_lpdf = tag_density<kernel_inv_gamma_lpdf, P>;
template <int P> using tag_uniform_lpdf = tag_density<kernel_uniform_lpdf, P>;
template <int P> using tag_beta_lpdf = tag_density<kernel_beta_lpdf, P>;
template <int P> using tag_bernoulli_logit_lpmf = tag_density<kernel_bernoulli_logit_lpmf, P>;
template <int P> using tag_ordered_logistic_lpmf = tag_density<kernel_ordered_logistic_lpmf, P>;
template <int P> using tag_poisson_log_glm_lpmf = tag_density<kernel_poisson_log_glm_lpmf, P>;
template <int P> using tag_bernoulli_logit_glm_lpmf = tag_density<kernel_bernoulli_logit_glm_lpmf, P>;
template <int P> using tag_ordered_logistic_glm_lpmf = tag_density<kernel_ordered_logistic_glm_lpmf, P>;

////
//// ---- The hook: propto known (0 or 1) and the call's arguments taken by the density's rule -------------------
////
template <typename K, int P, typename... Ts>
struct hook<tag_density<K, P>, Ts...> {
      static constexpr bool takes_over = (P == 0 || P == 1)
                                         && nico_density_rule<K>::template takes_over<Ts...>();
      template <typename... X>
      static auto apply(const X&... x);
};

}  // namespace chunked_var
}  // namespace nico
