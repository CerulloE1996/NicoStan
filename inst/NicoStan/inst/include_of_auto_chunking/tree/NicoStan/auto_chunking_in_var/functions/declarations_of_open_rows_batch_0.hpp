#pragma once
//// The functions of the open rows, batch 0 (Autochunking #2, 25 Nov), that run chunk by chunk in a file of their own
//// (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by each
//// function's own prim/fun file before Stan's includes; each defined in functions/<name>.hpp, all of them included
//// after the engine by functions/included_by_open_rows_batch_0.hpp. Every result is the caller's, filled in by
//// reference with handles onto two stores of the evaluation made once (its values and its adjoints); no result holds
//// elements of its own.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/meta.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

////
//// ---- A gather: element k of the result is element index(k) of one source (rep_vector, rep_row_vector,
//// ---- rep_matrix, rep_array, reverse, row, segment, promote_scalar, promote_elements); functions/gather_of_a_
//// ---- container_run_by_chunks.hpp
////
//// (the sources a gather reads by chunks: a number, a var, a plain column / row / matrix / std::vector of numbers or
////  of vars, or a var_value of a plain column / row / matrix)
template <typename T>
struct is_a_source_of_a_gather {

      using D = std::decay_t<T>;
      template <typename E>
      static constexpr bool plain_eigen_of_numbers_or_vars() {
            if constexpr (stan::is_eigen<E>::value) {
                  return std::is_same<E, Eigen::Matrix<double, -1, 1>>::value
                         || std::is_same<E, Eigen::Matrix<double, 1, -1>>::value
                         || std::is_same<E, Eigen::Matrix<double, -1, -1>>::value
                         || std::is_same<E, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                         || std::is_same<E, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
                         || std::is_same<E, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                         || std::is_same<E, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
                         || std::is_same<E, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                         || std::is_same<E, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                         || std::is_same<E, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                         || std::is_same<E, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                         || std::is_same<E, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value;
            } else {
                  return false;
            }
      }
      template <typename E>
      static constexpr bool std_vector_of_numbers_or_vars() {
            if constexpr (stan::is_std_vector<E>::value) {
                  using S = typename E::value_type;
                  return std::is_same<S, double>::value || std::is_same<S, stan::math::var_value<double>>::value;
            } else {
                  return false;
            }
      }
      template <typename E>
      static constexpr bool var_value_of_a_plain_matrix() {
            if constexpr (stan::is_var_matrix<E>::value) {
                  using M = typename E::value_type;
                  return std::is_same<M, Eigen::Matrix<double, -1, 1>>::value
                         || std::is_same<M, Eigen::Matrix<double, 1, -1>>::value
                         || std::is_same<M, Eigen::Matrix<double, -1, -1>>::value;
            } else {
                  return false;
            }
      }
      static constexpr bool value = std::is_arithmetic<D>::value || std::is_same<D, stan::math::var_value<double>>::value
                                    || plain_eigen_of_numbers_or_vars<D>() || std_vector_of_numbers_or_vars<D>()
                                    || var_value_of_a_plain_matrix<D>();

};
//// (the results a gather gives, each held over two stores of the evaluation: a plain column, row or matrix of vars,
////  or a std::vector of vars)
template <typename R>
struct is_a_result_of_a_gather
    : std::integral_constant<bool, std::is_same<R, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                       || std::is_same<R, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                                       || std::is_same<R, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                                       || std::is_same<R, std::vector<stan::math::var_value<double>>>::value> {};
template <typename R, typename T>
struct gather_has_a_chunked_route
    : std::integral_constant<bool, is_a_result_of_a_gather<std::decay_t<R>>::value
                                       && is_a_source_of_a_gather<T>::value> {};

//// (the maps of the gathers, element k of the result to the element of the source, in column-major order)
struct index_of_the_same_element {
      long operator()(const long k) const { return k; }
};
struct index_of_the_one_element {
      long operator()(const long) const { return 0; }
};
struct index_of_the_reversed_element {
      long n;
      long operator()(const long k) const { return n - 1 - k; }
      //// (cut GV2a: element k is n - 1 - k, the affine form j = offset + k step with offset n - 1 and step -1, so a held
      ////  source can be read as GV2's affine view; RA3's affine path, rearrangement_run_by_chunks.hpp:497-519, already
      ////  steps by the signed k * stride)
      static constexpr bool is_an_affine_copy = true;
      long offset_of_the_copy() const { return n - 1; }
      long step_of_the_copy() const { return -1; }
};
struct index_of_an_element_of_a_segment {
      long first;
      long operator()(const long k) const { return first + k; }
};
//// (row i of a matrix of R rows: its element k is the matrix's (i, k), at i + k R)
struct index_of_an_element_of_a_row {
      long i;
      long rows;
      long operator()(const long k) const { return i + k * rows; }
};
//// (a column of R rows replicated into n columns, R x n: element k is the column's k mod R)
struct index_of_a_replicated_column {
      long rows;
      long operator()(const long k) const { return k % rows; }
};
//// (a row of C columns replicated into n rows, n x C: element k = i + j n is the row's j = k / n)
struct index_of_a_replicated_row {
      long n;
      long operator()(const long k) const { return k / n; }
};

//// (true when the source x is read by chunks and the gather of n elements, or x, is bigger than min(50, chunk_size))
template <typename T>
inline bool gather_runs_by_chunks(const T& x,
                                  const long n);
//// (the gather of rows x cols elements into the caller's result, element k = x's index(k))
template <typename R, typename T, typename I>
inline void gather_by_chunks(R& result,
                             const T& x,
                             const long rows,
                             const long cols,
                             const I& index);
//// (kept as comments, 25 Nov: rep_array(x, m, n), rep_array(x, k, m, n) and rep_array(v, n) give a std::vector of m
////  inner arrays, and that outer array of m handles is itself a container made during sampling (the Rule 0 hook
////  refused its resize); they need a held array of arrays from the engine first, so no route is written for them)
// template <typename A, typename T>
// inline void rep_array_2d_by_chunks(A& result,
//                                    const T& x,
//                                    const long m,
//                                    const long n);
// template <typename A, typename T>
// inline void rep_array_3d_by_chunks(A& result,
//                                    const T& x,
//                                    const long k,
//                                    const long m,
//                                    const long n);
// template <typename A, typename T>
// inline void rep_array_of_a_column_by_chunks(A& result,
//                                             const T& v,
//                                             const long n);

////
//// ---- cumulative_sum of a std::vector of vars (functions/cumulative_sum_of_an_array.hpp)
////
template <typename A>
inline void cumulative_sum_of_an_array_by_chunks(A& result,
                                                 const A& x);

////
//// ---- quad_form_diag of a K x K matrix and a vector of K, either of vars (functions/quad_form_diag.hpp)
////
template <typename M, typename V>
struct quad_form_diag_has_a_chunked_route
    : std::integral_constant<bool, is_a_source_of_a_gather<M>::value && is_a_source_of_a_gather<V>::value
                                       && stan::is_eigen_matrix_dynamic<std::decay_t<M>>::value
                                       && stan::is_eigen_vector<std::decay_t<V>>::value
                                       && !stan::is_constant_all<M, V>::value> {};
template <typename M, typename V>
inline bool quad_form_diag_runs_by_chunks(const M& m,
                                          const V& v);
template <typename R, typename M, typename V>
inline void quad_form_diag_by_chunks(R& result,
                                     const M& m,
                                     const V& v);

////
//// ---- log_mix(theta, lambda) of two plain vectors, or a plain vector and a scalar (functions/log_mix.hpp)
////
template <typename T_theta, typename T_lam>
struct log_mix_has_a_chunked_route
    : std::integral_constant<bool, is_a_plain_operand<T_theta>::value && is_a_plain_operand<T_lam>::value
                                       && (!stan::is_stan_scalar<std::decay_t<T_theta>>::value
                                           || !stan::is_stan_scalar<std::decay_t<T_lam>>::value)
                                       && !stan::is_constant_all<T_theta, T_lam>::value> {};
template <typename T_theta, typename T_lam>
inline bool log_mix_runs_by_chunks(const T_theta& theta,
                                   const T_lam& lambda);
template <typename T_theta, typename T_lam>
inline stan::math::var_value<double> log_mix_by_chunks(const T_theta& theta,
                                                       const T_lam& lambda);

////
//// ---- poisson_binomial_log_probs(y, theta) of one count and a plain column of vars (functions/
//// ---- poisson_binomial_log_probs.hpp)
////
template <typename T_theta>
struct poisson_binomial_log_probs_has_a_chunked_route
    : std::is_same<std::decay_t<T_theta>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>> {};
template <typename T_theta>
inline bool poisson_binomial_log_probs_runs_by_chunks(const int y,
                                                      const T_theta& theta);
template <typename R, typename T_theta>
inline void poisson_binomial_log_probs_by_chunks(R& result,
                                                 const int y,
                                                 const T_theta& theta);

////
//// ---- read_corr_L, read_corr_matrix, read_cov_L, read_cov_matrix of a plain column of CPCs (and a plain column of
//// ---- sds), either of vars (functions/read_corr_L.hpp); with no sds the type of the sds is the CPCs' and nullptr given
////
template <typename T_cpcs, typename T_sds>
struct read_of_a_correlation_has_a_chunked_route
    : std::integral_constant<bool, (std::is_same<std::decay_t<T_cpcs>, Eigen::Matrix<double, -1, 1>>::value
                                    || std::is_same<std::decay_t<T_cpcs>,
                                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                    || std::is_same<std::decay_t<T_cpcs>,
                                                    stan::math::var_value<Eigen::Matrix<double, -1, 1>>>::value)
                                       && (std::is_same<std::decay_t<T_sds>, Eigen::Matrix<double, -1, 1>>::value
                                           || std::is_same<std::decay_t<T_sds>,
                                                           Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                                           || std::is_same<std::decay_t<T_sds>,
                                                           stan::math::var_value<Eigen::Matrix<double, -1, 1>>>::value)
                                       && !stan::is_constant_all<T_cpcs, T_sds>::value> {};
template <typename T_cpcs, typename T_sds>
inline bool read_of_a_correlation_runs_by_chunks(const T_cpcs& CPCs,
                                                 const T_sds* sds,
                                                 const long K);
template <typename R, typename T_cpcs, typename T_sds>
inline void read_of_a_correlation_by_chunks(R& result,
                                            const T_cpcs& CPCs,
                                            const T_sds* sds,
                                            const long K,
                                            const bool has_the_product,
                                            stan::math::var_value<double>* log_prob);
template <typename Result, typename T_cpcs, typename T_sds>
inline Result read_of_a_correlation_as_var_matrix_by_chunks(const T_cpcs& CPCs,
                                                            const T_sds* sds,
                                                            const long K,
                                                            const bool has_the_product,
                                                            stan::math::var_value<double>* log_prob);

}  // namespace chunked_functions
}  // namespace nico
