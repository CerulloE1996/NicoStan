#pragma once
//// The densities of this list run chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by each density's file after Stan's own includes;
//// each defined in functions/<name>.hpp, all of them included by functions/included_by_agent_2_of_autochunking_2.hpp
//// after the engine (operations.hpp). The one helper they read is declarations_of_the_functions_run_by_chunks.hpp.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lcdf_by_chunks(const T_y& y,
                                                                 const T_scale& y_min,
                                                                 const T_shape& alpha);

template <bool propto, typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lpdf_by_chunks(const T_y& y,
                                                                 const T_scale& y_min,
                                                                 const T_shape& alpha);

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_cdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& lambda,
                                                                              const T_shape& alpha);

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lccdf_by_chunks(const T_y& y,
                                                                                const T_loc& mu,
                                                                                const T_scale& lambda,
                                                                                const T_shape& alpha);

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lcdf_by_chunks(const T_y& y,
                                                                               const T_loc& mu,
                                                                               const T_scale& lambda,
                                                                               const T_shape& alpha);

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lpdf_by_chunks(const T_y& y,
                                                                               const T_loc& mu,
                                                                               const T_scale& lambda,
                                                                               const T_shape& alpha);

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_cdf_by_chunks(const T_y& y, const T_scale& sigma);

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lccdf_by_chunks(const T_y& y, const T_scale& sigma);

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lcdf_by_chunks(const T_y& y, const T_scale& sigma);

template <bool propto, typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_lpdf_by_chunks(const T_y& y, const T_scale& sigma);

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lpdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau);

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_cdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau);

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lccdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau);

template <typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lcdf_by_chunks(
    const T_y& y, const T_loc& mu, const T_scale& sigma, const T_skewness& tau);

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lpdf_by_chunks(const T_y& y,
                                                                               const T_dof& nu,
                                                                               const T_scale& s);

template <typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_cdf_by_chunks(const T_y& y, const T_dof& nu,
                                                                              const T_scale& s);

template <typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lccdf_by_chunks(const T_y& y, const T_dof& nu,
                                                                                const T_scale& s);

template <typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lcdf_by_chunks(const T_y& y, const T_dof& nu,
                                                                               const T_scale& s);

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_cdf_by_chunks(const T_y& y, const T_loc& mu,
                                                                            const T_scale& sigma,
                                                                            const T_shape& alpha);

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lccdf_by_chunks(const T_y& y, const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha);

//// (the proof of entry: a build with -DNICO_AGENT_2_TRACE prints one line each time a body of this list runs; every
////  other build compiles it to nothing)
#ifdef NICO_AGENT_2_TRACE
#include <cstdio>
#define NICO_AGENT_2_ENTERED(name_of_the_function) std::fprintf(stderr, "ENTERED\t%s\n", name_of_the_function)
#else
#define NICO_AGENT_2_ENTERED(name_of_the_function) ((void)0)
#endif
//// (counts a function run by chunks reads in place, row by row: a number or a std::vector<int>; the same test as
////  agent 1's is_plain_integers_read_in_place, named apart so the two declarations files can be included together,
////  until the one helper takes it)
template <typename T>
struct counts_read_in_place {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, int>::value || std::is_same<D, std::vector<int>>::value;

};

template <bool propto, typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lpmf_by_chunks(const T_n& n, const T_rate& lambda);

template <bool propto, typename T_n, typename T_log_rate>
stan::return_type_t<T_log_rate> poisson_log_lpmf_by_chunks(const T_n& n, const T_log_rate& alpha);

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_cdf_by_chunks(const T_n& n, const T_rate& lambda);

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lccdf_by_chunks(const T_n& n, const T_rate& lambda);

template <typename T_n, typename T_rate>
stan::return_type_t<T_rate> poisson_lcdf_by_chunks(const T_n& n, const T_rate& lambda);

//// (a matrix of numbers read in place, chunk of rows by chunk of rows: its numbers in memory (a Matrix, a Map, a Ref),
////  rows not fixed at compile time (-1); never an expression, which each chunk would make again)
template <typename T>
struct matrix_read_in_place {

      using D = std::decay_t<T>;
      static constexpr bool value = stan::is_eigen<D>::value && std::is_same<stan::value_type_t<D>, double>::value
          && D::RowsAtCompileTime == -1
          && (static_cast<unsigned int>(Eigen::internal::traits<D>::Flags) & Eigen::DirectAccessBit) != 0;

};

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> poisson_log_glm_lpmf_by_chunks(const T_y& y, const T_x& x,
                                                                         const T_alpha& alpha, const T_beta& beta);

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_cdf_by_chunks(const T_y& y, const T_theta& theta);

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lccdf_by_chunks(const T_y& y, const T_theta& theta);

template <bool propto, typename T_y, typename T_theta>
stan::return_type_t<T_theta> poisson_binomial_lcdf_by_chunks(const T_y& y, const T_theta& theta);

}  // namespace chunked_functions
}  // namespace nico
