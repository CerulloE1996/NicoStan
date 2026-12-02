#pragma once
//// gp_matern32_cov(x, sigma, l) of data points x, chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/fun/gp_matern32_cov.hpp:36-104 (its checks, sigma_sq = square(sigma),
//// root_3_inv_l = sqrt(3.0) / l, cov(j, j) = sigma_sq, cov(i, j) = cov(j, i) = sigma_sq * (1.0 + root_3_inv_l * dist)
//// * exp(-root_3_inv_l * dist) with dist = distance(x[i], x[j])). The n x n elements are cut by the calculator
//// (chunk_size_of) in column-major order; each element's value, adjoint and the partials of the parameters that are
//// vars sit in the store of the evaluation made once (numbers_of_the_evaluation); the element above the diagonal is
//// the one below it (stock's cov(j, i) = cov(i, j)), whose column came first. One node: its reverse adds, chunk by
//// chunk, each element's adjoint times its partials into each parameter. The result holds no element of its own: a
//// handle onto the two stores (rearrangement_run_by_chunks.hpp result_held_over_the_two_stores). Nothing bigger
//// than min(50, chunk_size) is made. The route and node here are shared by functions/gp_matern52_cov.hpp and
//// functions/gp_periodic_cov.hpp, which give only their own element (kernel) and checks.
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <tuple>
#include <utility>
//// (agent 087, 25 Nov: the chunked routes of the Stan functions the gp elements call)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exp.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sin.hpp>
#include <NicoStan/auto_chunking_in_var/functions/square.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elt_multiply_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_addition_declared.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/distance.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

//// (the node of a parameter that is a var, none for a number)
template <typename T>
inline stan::math::vari* node_of_a_parameter_of_a_gp_covariance(const T& theta) {

      if constexpr (std::is_same<std::decay_t<T>, stan::math::var>::value) {
            return theta.vi_;
      } else {
            (void)theta;
            return nullptr;
      }

}

//// The one node of a covariance of data points: up to 3 parameters (sigma, l, p)
class node_of_a_gp_covariance_run_by_chunks final : public stan::math::vari {

public:
      stan::math::vari* parameters_[3];
      const double* partials_[3];
      const double* result_adjoints_;
      const long elements_;
      const long elements_of_a_chunk_;

      node_of_a_gp_covariance_run_by_chunks(stan::math::vari* const* parameters,
                                            double* const* partials,
                                            const double* result_adjoints,
                                            const long elements,
                                            const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            parameters_{parameters[0], parameters[1], parameters[2]},
            partials_{partials[0], partials[1], partials[2]},
            result_adjoints_(result_adjoints),
            elements_(elements),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            double sums[3] = {0.0, 0.0, 0.0};
            for (long s = 0; s < elements_; s += elements_of_a_chunk_) {
                  const long e = std::min(elements_, s + elements_of_a_chunk_);
                  for (int q = 0; q < 3; q++) {
                        if (parameters_[q] == nullptr) continue;
                        const double* const partial = partials_[q];
                        double sum = 0.0;
                        for (long k = s; k < e; k++) sum += result_adjoints_[k] * partial[k];
                        sums[q] += sum;
                  }
            }
            for (int q = 0; q < 3; q++) {
                  if (parameters_[q] != nullptr) parameters_[q]->adj_ += sums[q];
            }

      }

};

//// The route: Kernel::of_a_pair(x[i], x[j], theta, sigma_sq, value, partials) gives stock's element below the
//// diagonal and its partials in (sigma, l, p); the diagonal is stock's sigma_sq, its partial in sigma 2 sigma.
//// R: the plain matrix of vars stock returns, held over the two stores.
template <typename R, typename Kernel, typename T_x, typename T_s, typename T_l, typename T_p>
R gp_covariance_of_data_points_by_chunks(const std::vector<T_x>& x,
                                         const T_s& sigma,
                                         const T_l& l,
                                         const T_p& p) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      const long elements = n * n;
      //// (the bytes of one element: its value and adjoint, 16, and up to 3 partials, 24)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 40);
      const double theta[3] = {stan::math::value_of(sigma), stan::math::value_of(l), stan::math::value_of(p)};
      stan::math::vari* const parameters[3] = {node_of_a_parameter_of_a_gp_covariance(sigma),
                                               node_of_a_parameter_of_a_gp_covariance(l),
                                               node_of_a_parameter_of_a_gp_covariance(p)};
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      double* partials[3] = {nullptr, nullptr, nullptr};
      for (int q = 0; q < 3; q++) {
            if (parameters[q] != nullptr) partials[q] = ac::numbers_of_the_evaluation(elements);
      }
      //// (stock's T_s sigma_sq = square(sigma))
      const double sigma_sq = stan::math::square(theta[0]);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            //// (cut GW2: i and j once a chunk, then stepped with k, never two divisions an element)
            long i = s % n;
            long j = s / n;
            for (long k = s; k < e; k++, i = (i + 1 == n ? 0 : i + 1), j += (i == 0 ? 1 : 0)) {
                  if (i == j) {
                        values[k] = sigma_sq;
                        if (partials[0] != nullptr) partials[0][k] = 2.0 * theta[0];
                        if (partials[1] != nullptr) partials[1][k] = 0.0;
                        if (partials[2] != nullptr) partials[2][k] = 0.0;
                  } else if (i > j) {
                        double partial[3] = {0.0, 0.0, 0.0};
                        Kernel::of_a_pair(x[i], x[j], theta, sigma_sq, values[k], partial);
                        for (int q = 0; q < 3; q++) {
                              if (partials[q] != nullptr) partials[q][k] = partial[q];
                        }
                  } else {
                        //// (stock's cov(j, i) = cov(i, j): element (j, i) sits in column i < j, already filled)
                        const long t = j + i * n;
                        values[k] = values[t];
                        for (int q = 0; q < 3; q++) {
                              if (partials[q] != nullptr) partials[q][k] = partials[q][t];
                        }
                  }
                  adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_a_gp_covariance_run_by_chunks(parameters, partials, adjoints, elements, elements_of_a_chunk));
      return result_held_over_the_two_stores<R>(values, adjoints, n, n);

}

//// (agent 087, 25 Nov, #2's ruling 1: the hand partials of this kernel go, as real stock has no rev/fun file for
////  gp_matern32_cov; the kernel is kept here commented out. The route above, gp_covariance_of_data_points_by_chunks,
////  stays only for rev/fun/gp_periodic_cov.hpp, where stock has its own vari)
// //// Stock's element of gp_matern32_cov.hpp:84-87, and its partials: with r = root_3_inv_l * dist and
// //// e = exp(-root_3_inv_l * dist), value = sigma_sq (1 + r) e, d/dsigma = 2 sigma (1 + r) e, d/dl = sigma_sq r^2 e / l
// struct kernel_of_gp_matern32_cov {
//
//       template <typename T_x>
//       static inline void of_a_pair(const T_x& x_i,
//                                    const T_x& x_j,
//                                    const double* theta,
//                                    const double sigma_sq,
//                                    double& value,
//                                    double* partial) {
//
//             const double root_3_inv_l = stan::math::sqrt(3.0) / theta[1];
//             const double dist = stan::math::distance(x_i, x_j);
//             const double r = root_3_inv_l * dist;
//             const double e = stan::math::exp(-root_3_inv_l * dist);
//             value = sigma_sq * (1.0 + root_3_inv_l * dist) * e;
//             partial[0] = 2.0 * theta[0] * (1.0 + r) * e;
//             partial[1] = sigma_sq * r * r * e / theta[1];
//             partial[2] = 0.0;
//
//       }
//
// };

//// (agent 087, 22:1x, Enzo's words "it doesnt grow with N ... the worst of both worlds": the composed routes below
////  kept several K*K stores per call on the main tape; replaced by gp_covariance_by_nested_chunks further down; kept
////  as dead code under a macro that is never defined)
#ifdef NICOSTAN_THE_GP_ROUTES_COMPOSED_ON_THE_MAIN_TAPE_OF_25_NOV
//// (agent 087, 25 Nov, #2's ruling 1) The covariances of data points as Stan's own element expression, run through
//// the chunked routes of the Stan functions stock's element calls (functions/elementwise_function_run_by_chunks.hpp:
//// var_matrix_elementwise_by_chunks and var_matrix_elementwise_of_a_pair_by_chunks with the structs of exp, sin,
//// square, multiply, elt_multiply and operator_addition), so the gradient is Stan's own autodiff of each call. The
//// numbers of the points (distances, squared distances, dot products) are one column in the store of the evaluation,
//// held as a var_value (its adjoint, the place a function of a pair adds to, is read by nothing). Every step's values
//// and adjoints sit in the store of the evaluation made once; nothing bigger than min(50, chunk_size) is made.
//// The square form keeps stock's structure: the elements below the diagonal, column by column, are one column of
//// vars; element (j, i) above the diagonal is the same var as (i, j) (stock's cov(j, i) = cov(i, j)), and the diagonal
//// is stock's own diagonal operand (sigma_sq itself, or gp_dot_prod_cov's sigma_sq + dot_self(x[j])), all three put
//// in place by functions/rearrangement_run_by_chunks.hpp. The cross form is its column of x1.size() x x2.size()
//// elements in column-major order, held as the matrix.

//// (Number(x1[i], x2[j]) for each pair: below the diagonal of the square form, (i, j) with i > j, column by column;
////  or every (i, j) of the cross form, i + j x1.size(); a chunk of columns at a time)
template <typename X1, typename X2, typename Number>
stan::math::var_value<Eigen::Matrix<double, -1, 1>> numbers_of_the_pairs_of_a_gp_by_chunks(const std::vector<X1>& x1,
                                                                                            const std::vector<X2>& x2,
                                                                                            const bool below_the_diagonal,
                                                                                            const Number& number_of) {

      namespace ac = ::nico::auto_chunking;
      const long n1 = static_cast<long>(x1.size());
      const long n2 = static_cast<long>(x2.size());
      const long n = below_the_diagonal ? n1 * (n1 - 1) / 2 : n1 * n2;
      double* values = nullptr;
      double* adjoints = nullptr;
      stan::math::var_value<Eigen::Matrix<double, -1, 1>> column
          = var_matrix_in_the_store_of_the_evaluation<Eigen::Matrix<double, -1, 1>>(n, 1, values, adjoints);
      ac::for_each_chunk(n2, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  long p = below_the_diagonal ? j * n1 - j * (j + 1) / 2 : j * n1;
                  for (long i = below_the_diagonal ? j + 1 : 0; i < n1; i++) {
                        values[p++] = number_of(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]);
                  }
            }
      });
      return column;

}
//// (the numbers of the diagonal, Number(x[j]) for each j, a chunk at a time)
template <typename X, typename Number>
stan::math::var_value<Eigen::Matrix<double, -1, 1>> numbers_of_the_diagonal_of_a_gp_by_chunks(const std::vector<X>& x,
                                                                                               const Number& number_of) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      double* values = nullptr;
      double* adjoints = nullptr;
      stan::math::var_value<Eigen::Matrix<double, -1, 1>> column
          = var_matrix_in_the_store_of_the_evaluation<Eigen::Matrix<double, -1, 1>>(n, 1, values, adjoints);
      ac::for_each_chunk(n, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) values[j] = number_of(x[static_cast<std::size_t>(j)]);
      });
      return column;

}
//// (element k of the K x K result, (r, c) = (k % K, k / K): below or above the diagonal the var of the pair (max, min)
////  in the column of the elements below the diagonal; on it, the diagonal operand's element c, or the scalar's)
struct index_of_a_gp_square_covariance {

      operand_of_a_rearrangement below;
      operand_of_a_rearrangement diagonal;
      long K;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            const long r = k % K;
            const long c = k / K;
            if (r == c) {
                  j = diagonal.is_a_scalar ? 0 : c;
                  return diagonal;
            }
            const long hi = r > c ? r : c;
            const long lo = r > c ? c : r;
            j = lo * K - lo * (lo + 1) / 2 + (hi - lo - 1);
            return below;

      }

};
template <typename R, typename Below, typename Diagonal>
R square_gp_covariance_from_its_pairs_by_chunks(const long K,
                                                const Below& below,
                                                const Diagonal& diagonal) {

      bool read = false;
      const index_of_a_gp_square_covariance index_of{operand_of_a_rearrangement_of(below, read),
                                                     operand_of_a_rearrangement_of(diagonal, read), K};
      return rearrangement_by_chunks<R>(K, K, true, index_of);

}
template <typename R, typename Every>
R cross_gp_covariance_from_its_pairs(const long n1,
                                     const long n2,
                                     const Every& every_pair) {

      return result_held_over_the_two_stores<R>(const_cast<double*>(every_pair.val().data()), every_pair.adj().data(),
                                                n1, n2);

}
//// (stock's own distance(x_i, x_j) and squared_distance(x_i, x_j) of two points, numbers or columns)
struct distance_of_two_points {

      template <typename A, typename B>
      double operator()(const A& a, const B& b) const { return stan::math::distance(a, b); }

};
struct squared_distance_of_two_points {

      template <typename A, typename B>
      double operator()(const A& a, const B& b) const { return stan::math::squared_distance(a, b); }

};

//// Stock's element of gp_matern32_cov.hpp:68-80: sigma_sq * (1.0 + root_3_inv_l * dist) * exp(-root_3_inv_l * dist),
//// with sigma_sq = square(sigma), root_3_inv_l = std::sqrt(3.0) / length_scale; each call in stock's order
template <typename Dist, typename T_s, typename T_l>
auto elements_of_gp_matern32_cov_by_chunks(const Dist& dist,
                                           const T_s& sigma_sq,
                                           const T_l& length_scale) {

      const auto root_3_inv_l = std::sqrt(3.0) / length_scale;
      const auto r_dist = var_matrix_elementwise_of_a_pair_by_chunks<multiply_run_by_chunks>(root_3_inv_l, dist);
      const auto one_plus = var_matrix_elementwise_of_a_pair_by_chunks<operator_addition_run_by_chunks>(1.0, r_dist);
      const auto scaled = var_matrix_elementwise_of_a_pair_by_chunks<multiply_run_by_chunks>(sigma_sq, one_plus);
      const auto minus_r = -root_3_inv_l;
      const auto minus_r_dist = var_matrix_elementwise_of_a_pair_by_chunks<multiply_run_by_chunks>(minus_r, dist);
      const auto e = var_matrix_elementwise_by_chunks<exp_run_by_chunks>(minus_r_dist);
      return var_matrix_elementwise_of_a_pair_by_chunks<elt_multiply_run_by_chunks>(scaled, e);

}
#endif

//// (agent 087, 25 Nov, #2's ruling of 22:08 and Enzo's 22:1x words: no chunk leaves vars of its own on the main tape)
//// The one route of a covariance of data points with Stan's own autodiff: the forward fills the result's values with
//// Stan's own element expression on numbers (Element::of_a_pair / of_the_diagonal, each kernel's stock expression)
//// and keeps each pair's number (distance, squared distance or dot product) in the store of the evaluation; the one
//// node on the main tape, a chunk of the result's columns at a time, takes the ::nico::auto_chunking::inside_the_engine
//// guard, puts the parameters that are vars into a stan::math::nested_rev_autodiff, runs Stan's own element
//// expression on them through ::nico::chunked_var::stans_own_body, weighted by the result's adjoints (for the square
//// form the pair (i, j) is one var of stock's, so its weight is adj(i, j) + adj(j, i)), calls grad() and adds each
//// nested parameter's adj into the parameter (the pattern of operations_piece_09.hpp:2040-2052); the nested tape is
//// freed before the next chunk. The result holds no element of its own: a handle onto the two stores
//// (result_held_over_the_two_stores). Nothing bigger than min(50, chunk_size) is made.
template <typename T>
inline auto parameter_of_a_nested_chunk(const double value) {

      if constexpr (stan::is_var<std::decay_t<T>>::value) {
            return stan::math::var(value);
      } else {
            return value;
      }

}
template <typename T>
inline void add_the_adjoint_of_a_nested_parameter(stan::math::vari* outer,
                                                  const T& nested) {

      if constexpr (stan::is_var<std::decay_t<T>>::value) {
            if (outer != nullptr) outer->adj_ += nested.adj();
      } else {
            (void)outer;
            (void)nested;
      }

}
template <typename Element, typename T_s, typename T_l, typename T_p>
class node_of_a_gp_covariance_by_nested_chunks final : public stan::math::vari {

public:
      stan::math::vari* parameters_[3];
      const double theta_[3];
      const double* numbers_;
      const double* diagonal_numbers_;
      const double* result_adjoints_;
      const long n1_;
      const long n2_;
      const bool square_;

      node_of_a_gp_covariance_by_nested_chunks(stan::math::vari* const* parameters,
                                               const double* theta,
                                               const double* numbers,
                                               const double* diagonal_numbers,
                                               const double* result_adjoints,
                                               const long n1,
                                               const long n2,
                                               const bool square)
          : stan::math::vari(0.0),
            parameters_{parameters[0], parameters[1], parameters[2]},
            theta_{theta[0], theta[1], theta[2]},
            numbers_(numbers),
            diagonal_numbers_(diagonal_numbers),
            result_adjoints_(result_adjoints),
            n1_(n1),
            n2_(n2),
            square_(square) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const long n1 = n1_;
            const bool square = square_;
            const double* const numbers = numbers_;
            const double* const diagonal_numbers = diagonal_numbers_;
            const double* const adj = result_adjoints_;
            const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(n2_, std::max(1L, n1) * 40L));
            ac::for_each_chunk_of(n2_, cols_of_a_chunk, [&](const long s, const long len) {
                  //// (Stan's own body on the nested tape: stock's hoisted terms of the parameters alone, once a nested
                  ////  scope (Element::parameters_of_the_kernel, e.g. prim/fun/gp_exponential_cov.hpp:64-65), then
                  ////  stock's own line of each element from them; each element's vari is given its weight as its
                  ////  adjoint, adj(i, j) + adj(j, i) for the square form (the pair is one element of stock's), adj(i, j)
                  ////  for the cross form, none where it is 0, so no node is made for a weight or a sum)
                  //// (cut GP1b: the chunk's diagonal in its own nested scope, then its pairs in blocks of block_step rows,
                  ////  each block its own nested scope, as the forward's GP1 (c), so a scope's tape is at most len x
                  ////  block_step pairs whatever n1; before, one scope a chunk of columns over all n1 rows)
                  if (square) {
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        const auto sigma = parameter_of_a_nested_chunk<T_s>(theta_[0]);
                        const auto l = parameter_of_a_nested_chunk<T_l>(theta_[1]);
                        const auto p = parameter_of_a_nested_chunk<T_p>(theta_[2]);
                        {
                              ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                              const auto kernel = Element::parameters_of_the_kernel(sigma, l, p);
                              for (long j = s; j < s + len; j++) {
                                    const double w = adj[j + j * n1];
                                    if (w != 0.0) {
                                          const double d = diagonal_numbers == nullptr ? 0.0 : diagonal_numbers[j];
                                          const auto element = Element::of_the_diagonal(d, kernel);
                                          if constexpr (stan::is_var<std::decay_t<decltype(element)>>::value) {
                                                element.vi_->adj_ += w;
                                          }
                                    }
                              }
                        }
                        //// (the nested tape's own reverse sweep, from its start only: stan/math/rev/core/grad.hpp:26-32)
                        stan::math::grad();
                        add_the_adjoint_of_a_nested_parameter(parameters_[0], sigma);
                        add_the_adjoint_of_a_nested_parameter(parameters_[1], l);
                        add_the_adjoint_of_a_nested_parameter(parameters_[2], p);
                  }
                  const long block_start = square ? (s + 1) : 0;
                  const long block_step = std::max(1L, rows_of_a_chunk_by_the_calculator(n1, std::max(1L, len) * 40L));
                  for (long block = block_start; block < n1; block += block_step) {
                        const long block_end = std::min(n1, block + block_step);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        const auto sigma = parameter_of_a_nested_chunk<T_s>(theta_[0]);
                        const auto l = parameter_of_a_nested_chunk<T_l>(theta_[1]);
                        const auto p = parameter_of_a_nested_chunk<T_p>(theta_[2]);
                        {
                              ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                              const auto kernel = Element::parameters_of_the_kernel(sigma, l, p);
                              for (long j = s; j < s + len; j++) {
                                    const long i0 = square ? std::max(block, j + 1) : block;
                                    if (i0 >= block_end) continue;
                                    long q = square ? (j * n1 - j * (j + 1) / 2 + (i0 - j - 1)) : (j * n1 + i0);
                                    for (long i = i0; i < block_end; i++, q++) {
                                          const double w = square ? adj[i + j * n1] + adj[j + i * n1] : adj[i + j * n1];
                                          if (w != 0.0) {
                                                const auto element = Element::of_a_pair(numbers[q], kernel);
                                                if constexpr (stan::is_var<std::decay_t<decltype(element)>>::value) {
                                                      element.vi_->adj_ += w;
                                                }
                                          }
                                    }
                              }
                        }
                        //// (the nested tape's own reverse sweep, from its start only: stan/math/rev/core/grad.hpp:26-32)
                        stan::math::grad();
                        add_the_adjoint_of_a_nested_parameter(parameters_[0], sigma);
                        add_the_adjoint_of_a_nested_parameter(parameters_[1], l);
                        add_the_adjoint_of_a_nested_parameter(parameters_[2], p);
                  }
            });

      }

};
//// (the route: x1 = x2 = x for the square form, its diagonal Element::of_the_diagonal; else the cross form)
template <typename R, typename Element, typename X1, typename X2, typename T_s, typename T_l, typename T_p>
R gp_covariance_by_nested_chunks(const std::vector<X1>& x1,
                                 const std::vector<X2>& x2,
                                 const bool square,
                                 const T_s& sigma,
                                 const T_l& l,
                                 const T_p& p) {

      namespace ac = ::nico::auto_chunking;
      const long n1 = static_cast<long>(x1.size());
      const long n2 = static_cast<long>(x2.size());
      const long pairs = square ? n1 * (n1 - 1) / 2 : n1 * n2;
      const double theta[3] = {stan::math::value_of(sigma), stan::math::value_of(l), stan::math::value_of(p)};
      stan::math::vari* const parameters[3] = {node_of_a_parameter_of_a_gp_covariance(sigma),
                                               node_of_a_parameter_of_a_gp_covariance(l),
                                               node_of_a_parameter_of_a_gp_covariance(p)};
      double* const numbers = ac::numbers_of_the_evaluation(pairs > 0 ? pairs : 1);
      double* const diagonal_numbers = square ? ac::numbers_of_the_evaluation(n1) : nullptr;
      double* const values = ac::numbers_of_the_evaluation(n1 * n2);
      double* const adjoints = ac::numbers_of_the_evaluation(n1 * n2);
      //// (stock's hoisted terms on numbers, once: the same Element::parameters_of_the_kernel as the reverse)
      const auto kernel_of_the_numbers = Element::parameters_of_the_kernel(theta[0], theta[1], theta[2]);
      ac::for_each_chunk(n2, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  long q = square ? j * n1 - j * (j + 1) / 2 : j * n1;
                  if (square) {
                        const double d = Element::number_of_the_diagonal(x1[static_cast<std::size_t>(j)]);
                        diagonal_numbers[j] = d;
                        values[j + j * n1] = Element::of_the_diagonal(d, kernel_of_the_numbers);
                  }
                  for (long i = square ? j + 1 : 0; i < n1; i++, q++) {
                        const double number = Element::number_of_a_pair(x1[static_cast<std::size_t>(i)],
                                                                        x2[static_cast<std::size_t>(j)]);
                        numbers[q] = number;
                        const double v = Element::of_a_pair(number, kernel_of_the_numbers);
                        values[i + j * n1] = v;
                        //// (stock's cov(j, i) = cov(i, j))
                        if (square) values[j + i * n1] = v;
                  }
            }
      });
      ac::for_each_chunk(n1 * n2, [adjoints](const long s, const long len) {
            for (long k = s; k < s + len; k++) adjoints[k] = 0.0;
      });
      (void)(new node_of_a_gp_covariance_by_nested_chunks<Element, T_s, T_l, T_p>(
          parameters, theta, numbers, diagonal_numbers, adjoints, n1, n2, square));
      return result_held_over_the_two_stores<R>(values, adjoints, n1, n2);

}
//// (the gp design of the board, part (b), for the kernels with no stock rev file: each pair's element is worked out
////  ONCE, in the forward, by Stan's own forward-mode autodiff. Element::of_a_pair runs on fvar<double> hoisted terms,
////  one pass for each hoisted term k of Element::parameters_of_the_kernel, term k's tangent 1 and the others' 0; the
////  value is pass 0's val_ (the same double operations as the element on numbers), the partial to term k its d_, kept
////  in the store of the evaluation. The reverse adds each weight times each partial into one sum for each term, chunk
////  by chunk, then takes the sums to sigma, l and p by Stan's own reverse of parameters_of_the_kernel on one nested
////  tape. No element is worked out again. At most 3 hoisted terms, so each is a named number or pointer)
//// (the forward, #3's route of 22:57, in place of one fvar pass for each term, which ran each element H times: the H
////  hoisted terms as vars of the chunk's nested tape, made from stock's hoisted numbers; each pair's element is made
////  ONCE on them by Stan's own body, so exp and sqrt run once a pair; its own nodes are swept back with its adjoint at
////  1, and each term's adjoint is read as that pair's partial, then zeroed for the next pair)
template <typename Element, typename T_s, typename T_l, typename T_p>
class node_of_a_gp_covariance_by_forward_partials final : public stan::math::vari {

public:
      static constexpr std::size_t H =
          std::tuple_size<std::decay_t<decltype(Element::parameters_of_the_kernel(0.0, 0.0, 0.0))>>::value;
      stan::math::vari* const sigma_node_;
      stan::math::vari* const l_node_;
      stan::math::vari* const p_node_;
      const double sigma_value_;
      const double l_value_;
      const double p_value_;
      const double* const partials_0_;
      const double* const partials_1_;
      const double* const partials_2_;
      const double* const diagonal_partials_0_;
      const double* const diagonal_partials_1_;
      const double* const diagonal_partials_2_;
      const double* const result_adjoints_;
      const long n1_;
      const long n2_;
      const bool square_;

      node_of_a_gp_covariance_by_forward_partials(stan::math::vari* const sigma_node,
                                                  stan::math::vari* const l_node,
                                                  stan::math::vari* const p_node,
                                                  const double sigma_value,
                                                  const double l_value,
                                                  const double p_value,
                                                  const double* const partials_0,
                                                  const double* const partials_1,
                                                  const double* const partials_2,
                                                  const double* const diagonal_partials_0,
                                                  const double* const diagonal_partials_1,
                                                  const double* const diagonal_partials_2,
                                                  const double* const result_adjoints,
                                                  const long n1,
                                                  const long n2,
                                                  const bool square)
          : stan::math::vari(0.0),
            sigma_node_(sigma_node),
            l_node_(l_node),
            p_node_(p_node),
            sigma_value_(sigma_value),
            l_value_(l_value),
            p_value_(p_value),
            partials_0_(partials_0),
            partials_1_(partials_1),
            partials_2_(partials_2),
            diagonal_partials_0_(diagonal_partials_0),
            diagonal_partials_1_(diagonal_partials_1),
            diagonal_partials_2_(diagonal_partials_2),
            result_adjoints_(result_adjoints),
            n1_(n1),
            n2_(n2),
            square_(square) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            const long n1 = n1_;
            const bool square = square_;
            const double* const adj = result_adjoints_;
            double sum_0 = 0.0;
            double sum_1 = 0.0;
            double sum_2 = 0.0;
            //// (the sum of each term, chunk by chunk of the result's columns: the pair (i, j) is one element of stock's
            ////  square form, its weight adj(i, j) + adj(j, i); adj(i, j) alone for the cross form)
            const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(n2_, std::max(1L, n1) * 40L));
            ac::for_each_chunk_of(n2_, cols_of_a_chunk, [&](const long s, const long len) {
                  if (square) {
                        for (long j = s; j < s + len; j++) {
                              const double w = adj[j + j * n1];
                              sum_0 += w * diagonal_partials_0_[j];
                              if constexpr (H > 1) sum_1 += w * diagonal_partials_1_[j];
                              if constexpr (H > 2) sum_2 += w * diagonal_partials_2_[j];
                        }
                  }
                  //// (cut GW1: for the square form, pairs in blocks of len rows so adj(j, i) stays within len columns)
                  const long block_start = square ? (s + 1) : 0;
                  const long block_step = square ? len : (n1 > 0 ? n1 : 1);
                  for (long block = block_start; block < n1; block += block_step) {
                        const long block_end = square ? std::min(n1, block + len) : n1;
                        for (long j = s; j < s + len; j++) {
                              const long i0 = square ? std::max(block, j + 1) : 0;
                              long q = square ? (j * n1 - j * (j + 1) / 2 + (i0 - j - 1)) : (j * n1);
                              for (long i = i0; i < block_end; i++, q++) {
                                    const double w = square ? (adj[i + j * n1] + adj[j + i * n1]) : adj[i + j * n1];
                                    sum_0 += w * partials_0_[q];
                                    if constexpr (H > 1) sum_1 += w * partials_1_[q];
                                    if constexpr (H > 2) sum_2 += w * partials_2_[q];
                              }
                        }
                  }
            });
            //// (the sums to the parameters: Stan's own reverse of the hoisted terms, once, on a nested tape; the pattern
            ////  of the nested node above; isolated with NT4 slot guard so it never charges the chunk calculator slot)
            const the_callers_open_calculator_slot_kept nt4_gp_hoisted(0, 0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            const auto sigma = parameter_of_a_nested_chunk<T_s>(sigma_value_);
            const auto l = parameter_of_a_nested_chunk<T_l>(l_value_);
            const auto p = parameter_of_a_nested_chunk<T_p>(p_value_);
            {
                  ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                  const auto kernel = Element::parameters_of_the_kernel(sigma, l, p);
                  if constexpr (stan::is_var<std::decay_t<decltype(std::get<0>(kernel))>>::value) {
                        std::get<0>(kernel).vi_->adj_ += sum_0;
                  }
                  if constexpr (H > 1) {
                        if constexpr (stan::is_var<std::decay_t<decltype(std::get<1>(kernel))>>::value) {
                              std::get<1>(kernel).vi_->adj_ += sum_1;
                        }
                  }
                  if constexpr (H > 2) {
                        if constexpr (stan::is_var<std::decay_t<decltype(std::get<2>(kernel))>>::value) {
                              std::get<2>(kernel).vi_->adj_ += sum_2;
                        }
                  }
            }
            stan::math::grad();
            add_the_adjoint_of_a_nested_parameter(sigma_node_, sigma);
            add_the_adjoint_of_a_nested_parameter(l_node_, l);
            add_the_adjoint_of_a_nested_parameter(p_node_, p);

      }

};
//// (cut GP3: forward declarations of the 6 existing GP element kernels for Stan callback execution on numbers)
struct element_of_gp_matern32_cov;
struct element_of_gp_matern52_cov;
struct element_of_gp_exponential_cov;
struct element_of_gp_exp_quad_cov;
struct element_of_gp_dot_prod_cov;
struct element_of_gp_periodic_cov;
//// (the route of part (b): x1 = x2 = x for the square form, its diagonal Element::of_the_diagonal; else the cross form)
template <typename R, typename Element, typename X1, typename X2, typename T_s, typename T_l, typename T_p>
R gp_covariance_by_forward_partials(const std::vector<X1>& x1,
                                    const std::vector<X2>& x2,
                                    const bool square,
                                    const T_s& sigma,
                                    const T_l& l,
                                    const T_p& p) {

      namespace ac = ::nico::auto_chunking;
      constexpr std::size_t H =
          std::tuple_size<std::decay_t<decltype(Element::parameters_of_the_kernel(0.0, 0.0, 0.0))>>::value;
      static_assert(H >= 1 && H <= 3, "a gp kernel has 1 to 3 hoisted terms");
      const long n1 = static_cast<long>(x1.size());
      const long n2 = static_cast<long>(x2.size());
      const long pairs = square ? n1 * (n1 - 1) / 2 : n1 * n2;
      const double sigma_value = stan::math::value_of(sigma);
      const double l_value = stan::math::value_of(l);
      const double p_value = stan::math::value_of(p);
      //// (the partials of each pair and of the diagonal to each hoisted term: one store of the evaluation each, taken
      ////  once, where the nested route keeps its one number of each pair)
      const long rows_of_a_pair_store = pairs > 0 ? pairs : 1;
      double* const partials_0 = ac::numbers_of_the_evaluation(rows_of_a_pair_store);
      double* const partials_1 = H > 1 ? ac::numbers_of_the_evaluation(rows_of_a_pair_store) : nullptr;
      double* const partials_2 = H > 2 ? ac::numbers_of_the_evaluation(rows_of_a_pair_store) : nullptr;
      double* const diagonal_partials_0 = square ? ac::numbers_of_the_evaluation(n1) : nullptr;
      double* const diagonal_partials_1 = square && H > 1 ? ac::numbers_of_the_evaluation(n1) : nullptr;
      double* const diagonal_partials_2 = square && H > 2 ? ac::numbers_of_the_evaluation(n1) : nullptr;
      double* const values = ac::numbers_of_the_evaluation(n1 * n2);
      double* const adjoints = ac::numbers_of_the_evaluation(n1 * n2);
      //// (stock's hoisted terms on numbers, once: the same Element::parameters_of_the_kernel as the reverse)
      const auto kernel_of_the_numbers = Element::parameters_of_the_kernel(sigma_value, l_value, p_value);
      constexpr bool gp3_number_callbacks
          = std::is_same<Element, element_of_gp_matern32_cov>::value
            || std::is_same<Element, element_of_gp_matern52_cov>::value
            || std::is_same<Element, element_of_gp_exponential_cov>::value
            || std::is_same<Element, element_of_gp_exp_quad_cov>::value
            || std::is_same<Element, element_of_gp_dot_prod_cov>::value
            || std::is_same<Element, element_of_gp_periodic_cov>::value;
      //// (cut GP1: column chunks by n1 * 40 bytes, matching :107-108)
      const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(n2, std::max(1L, n1) * 40L));
      ac::for_each_chunk_of(n2, cols_of_a_chunk, [&](const long s, const long len) {
            if constexpr (gp3_number_callbacks) {
                  //// (cut GP3, as PR1/OF1/QFD4: Stan's own rev/core and rev/fun chain callbacks on numbers, zero
                  ////  nested nodes per pair and adjoints zeroed in place beside values)
                  if (square) {
                        const double k0 = std::get<0>(kernel_of_the_numbers);
                        for (long j = s; j < s + len; j++) {
                              const long diag_idx = j + j * n1;
                              adjoints[diag_idx] = 0.0;
                              if constexpr (std::is_same<Element, element_of_gp_dot_prod_cov>::value) {
                                    const double d = Element::number_of_the_diagonal(x1[static_cast<std::size_t>(j)]);
                                    values[diag_idx] = k0 + d;
                                    diagonal_partials_0[j] = 1.0;
                              } else {
                                    values[diag_idx] = k0;
                                    diagonal_partials_0[j] = 1.0;
                                    if constexpr (H > 1) diagonal_partials_1[j] = 0.0;
                                    if constexpr (H > 2) diagonal_partials_2[j] = 0.0;
                              }
                        }
                  }
                  const long block_start = square ? (s + 1) : 0;
                  const long block_step = std::max(1L, rows_of_a_chunk_by_the_calculator(n1, std::max(1L, len) * 40L));
                  for (long block = block_start; block < n1; block += block_step) {
                        const long block_end = std::min(n1, block + block_step);
                        for (long j = s; j < s + len; j++) {
                              const long i0 = square ? std::max(block, j + 1) : block;
                              if (i0 >= block_end) continue;
                              long q = square ? (j * n1 - j * (j + 1) / 2 + (i0 - j - 1)) : (j * n1 + i0);
                              for (long i = i0; i < block_end; i++, q++) {
                                    const double number = Element::number_of_a_pair(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]);
                                    if constexpr (std::is_same<Element, element_of_gp_matern32_cov>::value) {
                                          const double k0 = std::get<0>(kernel_of_the_numbers);
                                          const double k1 = std::get<1>(kernel_of_the_numbers);
                                          const double t1 = k1 * number;
                                          const double t2 = 1.0 + t1;
                                          const double t3 = k0 * t2;
                                          const double t4 = -k1;
                                          const double t5 = t4 * number;
                                          const double t6 = stan::math::exp(t5);
                                          const double out = t3 * t6;
                                          values[i + j * n1] = out;
                                          adjoints[i + j * n1] = 0.0;
                                          if (square) {
                                                values[j + i * n1] = out;
                                                adjoints[j + i * n1] = 0.0;
                                          }
                                          const double t3_a = t6;
                                          const double t6_a = t3;
                                          const double t5_a = t6_a * t6;
                                          const double t4_a = t5_a * number;
                                          const double k1_a_neg = -t4_a;
                                          const double k0_a = t3_a * t2;
                                          const double t2_a = t3_a * k0;
                                          partials_0[q] = k0_a;
                                          partials_1[q] = k1_a_neg + t2_a * number;
                                    } else if constexpr (std::is_same<Element, element_of_gp_matern52_cov>::value) {
                                          const double k0 = std::get<0>(kernel_of_the_numbers);
                                          const double k1 = std::get<1>(kernel_of_the_numbers);
                                          const double k2 = std::get<2>(kernel_of_the_numbers);
                                          const double dist = stan::math::sqrt(number);
                                          const double t1 = k1 * dist;
                                          const double t2 = 1.0 + t1;
                                          const double t3 = k2 * number;
                                          const double t4 = t2 + t3;
                                          const double t5 = k0 * t4;
                                          const double t6 = -k1;
                                          const double t7 = t6 * dist;
                                          const double t8 = stan::math::exp(t7);
                                          const double out = t5 * t8;
                                          values[i + j * n1] = out;
                                          adjoints[i + j * n1] = 0.0;
                                          if (square) {
                                                values[j + i * n1] = out;
                                                adjoints[j + i * n1] = 0.0;
                                          }
                                          const double t5_a = t8;
                                          const double t8_a = t5;
                                          const double t7_a = t8_a * t8;
                                          const double t6_a = t7_a * dist;
                                          const double k1_a_neg = -t6_a;
                                          const double k0_a = t5_a * t4;
                                          const double t4_a = t5_a * k0;
                                          partials_0[q] = k0_a;
                                          partials_1[q] = k1_a_neg + t4_a * dist;
                                          partials_2[q] = t4_a * number;
                                    } else if constexpr (std::is_same<Element, element_of_gp_exponential_cov>::value
                                                         || std::is_same<Element, element_of_gp_exp_quad_cov>::value) {
                                          const double k0 = std::get<0>(kernel_of_the_numbers);
                                          const double k1 = std::get<1>(kernel_of_the_numbers);
                                          const double t1 = k1 * number;
                                          const double t2 = stan::math::exp(t1);
                                          const double out = k0 * t2;
                                          values[i + j * n1] = out;
                                          adjoints[i + j * n1] = 0.0;
                                          if (square) {
                                                values[j + i * n1] = out;
                                                adjoints[j + i * n1] = 0.0;
                                          }
                                          const double k0_a = t2;
                                          const double t2_a = k0;
                                          const double t1_a = t2_a * t2;
                                          partials_0[q] = k0_a;
                                          partials_1[q] = t1_a * number;
                                    } else if constexpr (std::is_same<Element, element_of_gp_dot_prod_cov>::value) {
                                          const double k0 = std::get<0>(kernel_of_the_numbers);
                                          const double out = k0 + number;
                                          values[i + j * n1] = out;
                                          adjoints[i + j * n1] = 0.0;
                                          if (square) {
                                                values[j + i * n1] = out;
                                                adjoints[j + i * n1] = 0.0;
                                          }
                                          partials_0[q] = 1.0;
                                    } else if constexpr (std::is_same<Element, element_of_gp_periodic_cov>::value) {
                                          const double k0 = std::get<0>(kernel_of_the_numbers);
                                          const double k1 = std::get<1>(kernel_of_the_numbers);
                                          const double k2 = std::get<2>(kernel_of_the_numbers);
                                          const double t1 = k2 * number;
                                          const double t2 = stan::math::sin(t1);
                                          const double t3 = stan::math::square(t2);
                                          const double t4 = t3 * k1;
                                          const double t5 = stan::math::exp(t4);
                                          const double out = k0 * t5;
                                          values[i + j * n1] = out;
                                          adjoints[i + j * n1] = 0.0;
                                          if (square) {
                                                values[j + i * n1] = out;
                                                adjoints[j + i * n1] = 0.0;
                                          }
                                          const double k0_a = t5;
                                          const double t5_a = k0;
                                          const double t4_a = t5_a * t5;
                                          const double k1_a = t4_a * t3;
                                          const double t3_a = t4_a * k1;
                                          const double t2_a = t3_a * 2.0 * t2;
                                          const double t1_a = t2_a * std::cos(t1);
                                          partials_0[q] = k0_a;
                                          partials_1[q] = k1_a;
                                          partials_2[q] = t1_a * number;
                                    }
                              }
                        }
                  }
            } else {
                  if (square) {
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                        const auto terms = std::apply([](const auto&... v) { return std::make_tuple(stan::math::var(v)...); }, kernel_of_the_numbers);
                        auto& stack = stan::math::ChainableStack::instance_->var_stack_;
                        for (long j = s; j < s + len; j++) {
                              const double d = Element::number_of_the_diagonal(x1[static_cast<std::size_t>(j)]);
                              const std::size_t first_node = stack.size();
                              const stan::math::var element = Element::of_the_diagonal(d, terms);
                              values[j + j * n1] = element.val();
                              element.vi_->adj_ += 1.0;
                              for (std::size_t idx = stack.size(); idx > first_node; idx--) {
                                    stack[idx - 1]->chain();
                              }
                              diagonal_partials_0[j] = std::get<0>(terms).vi_->adj_;
                              std::get<0>(terms).vi_->adj_ = 0.0;
                              if constexpr (H > 1) {
                                    diagonal_partials_1[j] = std::get<1>(terms).vi_->adj_;
                                    std::get<1>(terms).vi_->adj_ = 0.0;
                              }
                              if constexpr (H > 2) {
                                    diagonal_partials_2[j] = std::get<2>(terms).vi_->adj_;
                                    std::get<2>(terms).vi_->adj_ = 0.0;
                              }
                        }
                  }
                  //// (cut GP1: pair blocks sized by len * 40 bytes, each in its own nested scope)
                  const long block_start = square ? (s + 1) : 0;
                  const long block_step = std::max(1L, rows_of_a_chunk_by_the_calculator(n1, std::max(1L, len) * 40L));
                  for (long block = block_start; block < n1; block += block_step) {
                        const long block_end = std::min(n1, block + block_step);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        ::nico::auto_chunking::inside_stans_own_body in_stans_own_body;
                        const auto terms = std::apply([](const auto&... v) { return std::make_tuple(stan::math::var(v)...); }, kernel_of_the_numbers);
                        auto& stack = stan::math::ChainableStack::instance_->var_stack_;
                        for (long j = s; j < s + len; j++) {
                              const long i0 = square ? std::max(block, j + 1) : block;
                              if (i0 >= block_end) continue;
                              long q = square ? (j * n1 - j * (j + 1) / 2 + (i0 - j - 1)) : (j * n1 + i0);
                              for (long i = i0; i < block_end; i++, q++) {
                                    const double number = Element::number_of_a_pair(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]);
                                    const std::size_t first_node = stack.size();
                                    const stan::math::var element = Element::of_a_pair(number, terms);
                                    const double v = element.val();
                                    values[i + j * n1] = v;
                                    //// (stock's cov(j, i) = cov(i, j))
                                    if (square) values[j + i * n1] = v;
                                    element.vi_->adj_ += 1.0;
                                    for (std::size_t idx = stack.size(); idx > first_node; idx--) {
                                          stack[idx - 1]->chain();
                                    }
                                    partials_0[q] = std::get<0>(terms).vi_->adj_;
                                    std::get<0>(terms).vi_->adj_ = 0.0;
                                    if constexpr (H > 1) {
                                          partials_1[q] = std::get<1>(terms).vi_->adj_;
                                          std::get<1>(terms).vi_->adj_ = 0.0;
                                    }
                                    if constexpr (H > 2) {
                                          partials_2[q] = std::get<2>(terms).vi_->adj_;
                                          std::get<2>(terms).vi_->adj_ = 0.0;
                                    }
                              }
                        }
                  }
            }
      });
      if constexpr (!gp3_number_callbacks) {
            ac::for_each_chunk(n1 * n2, [adjoints](const long s, const long len) {
                  for (long k = s; k < s + len; k++) adjoints[k] = 0.0;
            });
      }
      stan::math::vari* const sigma_node = node_of_a_parameter_of_a_gp_covariance(sigma);
      stan::math::vari* const l_node = node_of_a_parameter_of_a_gp_covariance(l);
      stan::math::vari* const p_node = node_of_a_parameter_of_a_gp_covariance(p);
      (void)(new node_of_a_gp_covariance_by_forward_partials<Element, T_s, T_l, T_p>(sigma_node, l_node, p_node,
                                                                                    sigma_value, l_value, p_value,
                                                                                    partials_0, partials_1, partials_2,
                                                                                    diagonal_partials_0,
                                                                                    diagonal_partials_1,
                                                                                    diagonal_partials_2,
                                                                                    adjoints, n1, n2, square));
      return result_held_over_the_two_stores<R>(values, adjoints, n1, n2);

}
//// Stock's element of gp_matern32_cov.hpp:66-80: sigma_sq = square(sigma), root_3_inv_l = std::sqrt(3.0) / l,
//// sigma_sq * (1.0 + root_3_inv_l * dist) * exp(-root_3_inv_l * dist), dist = distance(x[i], x[j]); the diagonal sigma_sq
struct element_of_gp_matern32_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return stan::math::distance(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A&) { return 0.0; }
      //// (stock's prim/fun/gp_matern32_cov.hpp:66-67, once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L& length_scale, const P&) {

            const auto sigma_sq = stan::math::square(sigma);
            const auto root_3_inv_l = std::sqrt(3.0) / length_scale;
            return std::make_tuple(sigma_sq, root_3_inv_l);

      }
      //// (stock's :79-80, each pair)
      template <typename K>
      static auto of_a_pair(const double dist, const K& kernel) {

            const auto& sigma_sq = std::get<0>(kernel);
            const auto& root_3_inv_l = std::get<1>(kernel);
            return sigma_sq * (1.0 + root_3_inv_l * dist) * stan::math::exp(-root_3_inv_l * dist);

      }
      //// (stock's :74, cov(j, j) = sigma_sq)
      template <typename K>
      static auto of_the_diagonal(const double, const K& kernel) {

            return std::get<0>(kernel);

      }

};

template <typename R, typename T_x, typename T_s, typename T_l>
R gp_matern32_cov_by_chunks(const std::vector<T_x>& x,
                            const T_s& sigma,
                            const T_l& length_scale) {

      //// (stock's checks, gp_matern32_cov.hpp:52-63, on the points read in place)
      const char* function = "gp_matern32_cov";
      const size_t x_size = x.size();
      const size_t x_obs_size = stan::math::size(x[0]);
      for (size_t i = 0; i < x_size; ++i) {
            stan::math::check_size_match(function, "x row", x_obs_size, "x's other row", stan::math::size(x[i]));
      }
      for (size_t n = 0; n < x_size; ++n) {
            stan::math::check_not_nan(function, "x", x[n]);
      }
      stan::math::check_positive_finite(function, "magnitude", sigma);
      stan::math::check_positive_finite(function, "length scale", length_scale);
      // return gp_covariance_of_data_points_by_chunks<R, kernel_of_gp_matern32_cov>(x, sigma, length_scale, 0.0);
      //// (agent 087, 25 Nov: Stan's own element expression, its gradient by nested autodiff per column block)
      // const auto sigma_sq = stan::math::square(sigma);
      // const auto dist = numbers_of_the_pairs_of_a_gp_by_chunks(x, x, true, distance_of_two_points{});
      // return square_gp_covariance_from_its_pairs_by_chunks<R>(
      //     static_cast<long>(x_size), elements_of_gp_matern32_cov_by_chunks(dist, sigma_sq, length_scale), sigma_sq);
      return gp_covariance_by_forward_partials<R, element_of_gp_matern32_cov>(x, x, true, sigma, length_scale, 0.0);

}

}  // namespace chunked_functions
}  // namespace nico
