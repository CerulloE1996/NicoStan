#pragma once
//// gp_exp_quad_cov of data x (a std::vector of numbers or of vectors of numbers), sigma (a number or a var) and a
//// var length_scale, chunk by chunk over the columns of the K x K result (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/gp_exp_quad_cov.hpp (its checks, its
//// blocked loop of block_size 10 inside each chunk, cov(i, j) = cov(j, i) = sigma_sq * exp(squared_distance(x[i], x[j])
//// * neg_half_inv_l_sq), the diagonal sigma_sq; its reverse: adjl += cov * adj * sq_dist over the lower triangle,
//// adjsigma += cov * adj over the lower triangle and the diagonal, sigma.adj() += adjsigma * 2 / sigma,
//// length_scale.adj() += adjl / l^3). Stock's (i, j) and (j, i) are one var; here they are two adjoints of the store,
//// so the reverse reads adj(i, j) + adj(j, i) for that one var. The result's values, adjoints and the squared
//// distances sit in the store of the evaluation made once (numbers_of_the_evaluation); the caller's cov is filled in by
//// reference with handles onto the two stores (hold_a_matrix_over_two_stores_of_the_evaluation,
//// functions/stochastic_column_constrain.hpp). One node. Nothing bigger than min(50, chunk_size) is made. Nothing
//// about a model.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_exp_quad_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <stan/math/prim/fun/squared_distance.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace nico {
namespace chunked_functions {

class node_of_gp_exp_quad_cov_run_by_chunks final : public stan::math::vari {

public:
      stan::math::vari* sigma_;
      stan::math::vari* length_scale_;
      const double sigma_value_;
      const double* result_values_;
      const double* result_adjoints_;
      const double* sq_dists_;
      const long K_;
      const long cols_of_a_chunk_;

      node_of_gp_exp_quad_cov_run_by_chunks(stan::math::vari* sigma,
                                            stan::math::vari* length_scale,
                                            const double sigma_value,
                                            const double* result_values,
                                            const double* result_adjoints,
                                            const double* sq_dists,
                                            const long K,
                                            const long cols_of_a_chunk)
          : stan::math::vari(0.0),
            sigma_(sigma),
            length_scale_(length_scale),
            sigma_value_(sigma_value),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            sq_dists_(sq_dists),
            K_(K),
            cols_of_a_chunk_(cols_of_a_chunk) {}

      void chain() final {

            const std::size_t block_size = 10;
            const std::size_t K = static_cast<std::size_t>(K_);
            double adjl = 0;
            double adjsigma = 0;
            long pos = 0;
            if (sigma_ != nullptr) {
                  for (long s = 0; s < K_; s += cols_of_a_chunk_) {
                        const std::size_t c0 = static_cast<std::size_t>(s);
                        const std::size_t c1 = static_cast<std::size_t>(std::min(K_, s + cols_of_a_chunk_));
                        for (std::size_t jb = c0; jb < c1; jb += block_size) {
                              const std::size_t j_end = std::min(c1, jb + block_size);
                              for (std::size_t ib = jb; ib < K; ib += block_size) {
                                    const std::size_t i_end = std::min(K, ib + block_size);
                                    for (std::size_t j = jb; j < j_end; j += 1) {
                                          for (std::size_t i = std::max(ib, j + 1); i < i_end; i += 1) {
                                                const std::size_t k = i + j * K;
                                                const double adj = result_adjoints_[k] + result_adjoints_[j + i * K];
                                                const double prod_add = result_values_[k] * adj;
                                                adjl += prod_add * sq_dists_[pos];
                                                pos += 1L;
                                                adjsigma += prod_add;
                                          }
                                    }
                              }
                        }
                  }
                  for (long s = 0; s < K_; s += cols_of_a_chunk_) {
                        const long e = std::min(K_, s + cols_of_a_chunk_);
                        for (long j = s; j < e; j += 1L) {
                              adjsigma += result_values_[j + j * K_] * result_adjoints_[j + j * K_];
                        }
                  }
                  sigma_->adj_ += adjsigma * 2 / sigma_value_;
            } else {
                  for (long s = 0; s < K_; s += cols_of_a_chunk_) {
                        const std::size_t c0 = static_cast<std::size_t>(s);
                        const std::size_t c1 = static_cast<std::size_t>(std::min(K_, s + cols_of_a_chunk_));
                        for (std::size_t jb = c0; jb < c1; jb += block_size) {
                              const std::size_t j_end = std::min(c1, jb + block_size);
                              for (std::size_t ib = jb; ib < K; ib += block_size) {
                                    const std::size_t i_end = std::min(K, ib + block_size);
                                    for (std::size_t j = jb; j < j_end; j += 1) {
                                          for (std::size_t i = std::max(ib, j + 1); i < i_end; i += 1) {
                                                const std::size_t k = i + j * K;
                                                const double adj = result_adjoints_[k] + result_adjoints_[j + i * K];
                                                const double prod_add = result_values_[k] * adj;
                                                adjl += prod_add * sq_dists_[pos];
                                                pos += 1L;
                                          }
                                    }
                              }
                        }
                  }
            }
            const double l_val = length_scale_->val_;
            length_scale_->adj_ += adjl / (l_val * l_val * l_val);

      }

};

template <typename Cov, typename T_x, typename T_sigma>
Cov gp_exp_quad_cov_by_chunks(const std::vector<T_x>& x,
                              const T_sigma sigma,
                              const stan::math::var length_scale) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::value_of;
      stan::math::check_positive("gp_exp_quad_cov", "sigma", sigma);
      stan::math::check_positive("gp_exp_quad_cov", "length_scale", length_scale);
      const long K = static_cast<long>(x.size());
      //// (one column of the result: its K values, adjoints and squared distances, 24 bytes an element; the calculator
      ////  reads the chunk length from the model's N_chunks, operands_of_a_function_run_by_chunks.hpp:25-32)
      //// (cut CC3: the calculator's elements of one chunk over K elements a column of the K x K result, as CC1)
      //// (cut BR1 site 7: the bytes of one of the K * K elements, 24, not of a column)
      const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 24) / std::max(1L, K));
      for (long s = 0; s < K; s += cols_of_a_chunk) {
            const long e = std::min(K, s + cols_of_a_chunk);
            for (long i = s; i < e; ++i) {
                  stan::math::check_not_nan("gp_exp_quad_cov", "x", x[i]);
            }
      }
      //// (a 0 x 0 handle; filled in below with handles onto the two stores of the evaluation, no element made)
      Cov cov;
      if (K == 0) {
            return cov;
      }
      const long elements = K * K;
      double* const result_values = ac::numbers_of_the_evaluation(elements);
      double* const result_adjoints = ac::numbers_of_the_evaluation(elements);
      //// (cut GQ2: the squared distances of the pairs i > j only, K (K - 1) / 2, stock's own sq_dists_lin; the
      ////  reverse reads them in the forward's order of the pairs, by a running index)
      double* const sq_dists = ac::numbers_of_the_evaluation(std::max(1L, K * (K - 1) / 2));
      const double l_val = value_of(length_scale);
      const double sigma_sq = stan::math::square(value_of(sigma));
      const double neg_half_inv_l_sq = -0.5 / stan::math::square(l_val);
      //// (Stan's own blocked loop, block_size 10, inside each chunk of columns: the diagonal, then the lower triangle
      ////  and its mirror)
      const std::size_t block_size = 10;
      const std::size_t x_size = static_cast<std::size_t>(K);
      long pos = 0;
      for (long s = 0; s < K; s += cols_of_a_chunk) {
            const std::size_t c0 = static_cast<std::size_t>(s);
            const std::size_t c1 = static_cast<std::size_t>(std::min(K, s + cols_of_a_chunk));
            if (c1 > c0 && x_size > 0) {
                  std::memset(result_adjoints + c0 * x_size, 0,
                              (c1 - c0) * x_size * sizeof(double));
            }
            for (std::size_t jb = c0; jb < c1; jb += block_size) {
                  const std::size_t j_end = std::min(c1, jb + block_size);
                  for (std::size_t j = jb; j < j_end; j += 1) {
                        result_values[j + j * x_size] = sigma_sq;
                  }
                  for (std::size_t ib = jb; ib < x_size; ib += block_size) {
                        const std::size_t i_end = std::min(x_size, ib + block_size);
                        for (std::size_t j = jb; j < j_end; j += 1) {
                              for (std::size_t i = std::max(ib, j + 1); i < i_end; i += 1) {
                                    const double sq = stan::math::squared_distance(x[i], x[j]);
                                    const double v = sigma_sq * std::exp(sq * neg_half_inv_l_sq);
                                    sq_dists[pos] = sq;
                                    pos += 1L;
                                    result_values[i + j * x_size] = v;
                                    result_values[j + i * x_size] = v;
                              }
                        }
                  }
            }
      }
      stan::math::vari* sigma_node = nullptr;
      if constexpr (stan::is_var<T_sigma>::value) {
            sigma_node = sigma.vi_;
      }
      (void)(new node_of_gp_exp_quad_cov_run_by_chunks(sigma_node, length_scale.vi_, value_of(sigma), result_values,
                                                       result_adjoints, sq_dists, K, cols_of_a_chunk));
      hold_a_matrix_over_two_stores_of_the_evaluation(cov, result_values, result_adjoints, K, K);
      return cov;

}

//// (agent 087, 25 Nov) The forms of stan/math/prim/fun/gp_exp_quad_cov.hpp (the calls the rev form above does not
//// take: sigma a var with l a number, points that are vectors, the cross form x1, x2), chunk by chunk: stock's checks,
//// then internal::gp_exp_quad_cov's element sigma_sq * exp(squared_distance(x_i, x_j) * neg_half_inv_l_sq) with
//// neg_half_inv_l_sq = -0.5 / square(l), its diagonal sigma_sq. The square form runs by functions/gp_matern32_cov.hpp's
//// route of a covariance of data points, the cross form by functions/gp_dot_prod_cov.hpp's route of two sets of
//// points. Its partials: with e = exp(sq * neg_half_inv_l_sq), d/dsigma = 2 sigma e, d/dl = sigma_sq e sq / l^3.
//// (agent 087, 25 Nov, #2's ruling 1 and Enzo's 22:0x words: the prim forms are never stock's rev vari above, so this
////  kernel's hand partials go; kept as dead code under a macro that is never defined)
#ifdef NICOSTAN_THE_GP_ROUTES_WITH_HAND_PARTIALS_OF_BEFORE_THE_RULING_OF_25_NOV
struct kernel_of_gp_exp_quad_cov {

      template <typename A, typename B>
      static inline void of_a_pair(const A& x_i,
                                   const B& x_j,
                                   const double* theta,
                                   const double sigma_sq,
                                   double& value,
                                   double* partial) {

            const double neg_half_inv_l_sq = -0.5 / stan::math::square(theta[1]);
            const double sq = stan::math::squared_distance(x_i, x_j);
            const double e = std::exp(sq * neg_half_inv_l_sq);
            value = sigma_sq * e;
            partial[0] = 2.0 * theta[0] * e;
            partial[1] = value * sq / (theta[1] * theta[1] * theta[1]);
            partial[2] = 0.0;

      }

};
#endif
//// (stock's internal::gp_exp_quad_cov element, prim/fun/gp_exp_quad_cov.hpp:36-53 and 83-99:
////  sigma_sq * exp(squared_distance(x_i, x_j) * neg_half_inv_l_sq), with sigma_sq = square(sigma) and
////  neg_half_inv_l_sq = -0.5 / square(length_scale) as the public form passes them; each call through its chunked
////  route in stock's order)
struct element_of_gp_exp_quad_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return stan::math::squared_distance(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A&) { return 0.0; }
      //// (stock's gp_exp_quad_cov(x, square(sigma), -0.5 / square(length_scale)), once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L& length_scale, const P&) {

            const auto sigma_sq = stan::math::square(sigma);
            const auto neg_half_inv_l_sq = -0.5 / stan::math::square(length_scale);
            return std::make_tuple(sigma_sq, neg_half_inv_l_sq);

      }
      //// (stock's prim/fun/gp_exp_quad_cov.hpp:51-53, each pair)
      template <typename K>
      static auto of_a_pair(const double sq_distance, const K& kernel) {

            const auto& sigma_sq = std::get<0>(kernel);
            const auto& neg_half_inv_l_sq = std::get<1>(kernel);
            return sigma_sq * stan::math::exp(sq_distance * neg_half_inv_l_sq);

      }
      //// (stock's :43, cov.diagonal() = sigma_sq)
      template <typename K>
      static auto of_the_diagonal(const double, const K& kernel) {

            return std::get<0>(kernel);

      }

};
template <typename R, typename T_x, typename T_sigma, typename T_l>
R gp_exp_quad_cov_of_data_points_by_chunks(const std::vector<T_x>& x,
                                           const T_sigma& sigma,
                                           const T_l& length_scale) {

      stan::math::check_positive("gp_exp_quad_cov", "magnitude", sigma);
      stan::math::check_positive("gp_exp_quad_cov", "length scale", length_scale);
      for (std::size_t n = 0; n < x.size(); ++n) {
            stan::math::check_not_nan("gp_exp_quad_cov", "x", x[n]);
      }
      // return gp_covariance_of_data_points_by_chunks<R, kernel_of_gp_exp_quad_cov>(x, sigma, length_scale, 0.0);
      //// (the diagonal: stock's cov.diagonal().array() = sigma_sq)
      // return gp_covariance_by_nested_chunks<R, element_of_gp_exp_quad_cov>(x, x, true, sigma, length_scale, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_exp_quad_cov>(x, x, true, sigma, length_scale, 0.0);

}
template <typename R, typename T_x1, typename T_x2, typename T_sigma, typename T_l>
R gp_exp_quad_cov_of_data_points_by_chunks(const std::vector<T_x1>& x1,
                                           const std::vector<T_x2>& x2,
                                           const T_sigma& sigma,
                                           const T_l& length_scale) {

      const char* function_name = "gp_exp_quad_cov";
      stan::math::check_positive(function_name, "magnitude", sigma);
      stan::math::check_positive(function_name, "length scale", length_scale);
      for (std::size_t i = 0; i < x1.size(); ++i) {
            stan::math::check_not_nan(function_name, "x1", x1[i]);
      }
      for (std::size_t i = 0; i < x2.size(); ++i) {
            stan::math::check_not_nan(function_name, "x2", x2[i]);
      }
      // return gp_covariance_of_two_sets_of_points_by_chunks<R, kernel_of_gp_exp_quad_cov>(x1, x2, sigma, length_scale);
      // return gp_covariance_by_nested_chunks<R, element_of_gp_exp_quad_cov>(x1, x2, false, sigma, length_scale, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_exp_quad_cov>(x1, x2, false, sigma, length_scale, 0.0);

}

//// gp_exp_quad_cov(x, sigma, length_scale) of points x (K vectors of D numbers) and a length scale for each dimension,
//// by chunks of the K x K result's columns. Stock's body (prim/fun/gp_exp_quad_cov.hpp, the overload of a std::vector
//// length scale): internal::gp_exp_quad_cov(divide_columns(x, length_scale), square(sigma), -0.5), whose element is
//// square(sigma) * exp(squared_distance(x_i ./ l, x_j ./ l) * -0.5) and whose diagonal is square(sigma); its gradient is
//// Stan's own autodiff of those scalar operations. The forward fills the result's values with that expression on
//// numbers; the one node's reverse runs it on nested parameters, sigma and the length scales, weighted by the result's
//// adjoints (a pair (i, j) is one element of stock's, its weight adj(i, j) + adj(j, i)), one nested block of pairs after
//// another, at most min(48, chunk_size - 1) pairs, so the nested tape stays inside the first block of Stan's arena, the
//// one the seal leaves; grad(), and each nested parameter's adjoint into the parameter. Every piece sits in the store.
template <typename T_sigma, typename T_l>
class node_of_gp_exp_quad_cov_of_a_length_scale_for_each_dimension final : public stan::math::vari {

public:
      stan::math::vari* sigma_;
      stan::math::vari** length_scales_;
      const double* length_scale_values_;
      stan::math::var* nested_length_scales_;
      stan::math::var* nested_points_;
      long* rows_of_the_block_;
      long* cols_of_the_block_;
      const double sigma_value_;
      const double* points_;
      const double* result_adjoints_;
      const long K_;
      const long D_;
      const long cols_of_a_chunk_;
      const long pairs_of_a_block_;

      node_of_gp_exp_quad_cov_of_a_length_scale_for_each_dimension(stan::math::vari* sigma,
                                                                   stan::math::vari** length_scales,
                                                                   const double* length_scale_values,
                                                                   stan::math::var* nested_length_scales,
                                                                   stan::math::var* nested_points,
                                                                   long* rows_of_the_block,
                                                                   long* cols_of_the_block,
                                                                   const double sigma_value,
                                                                   const double* points,
                                                                   const double* result_adjoints,
                                                                   const long K,
                                                                   const long D,
                                                                   const long cols_of_a_chunk,
                                                                   const long pairs_of_a_block)
          : stan::math::vari(0.0),
            sigma_(sigma),
            length_scales_(length_scales),
            length_scale_values_(length_scale_values),
            nested_length_scales_(nested_length_scales),
            nested_points_(nested_points),
            rows_of_the_block_(rows_of_the_block),
            cols_of_the_block_(cols_of_the_block),
            sigma_value_(sigma_value),
            points_(points),
            result_adjoints_(result_adjoints),
            K_(K),
            D_(D),
            cols_of_a_chunk_(cols_of_a_chunk),
            pairs_of_a_block_(pairs_of_a_block) {}

      //// (the forward's values of the result, K x K in the store: c of each pair, read by the reverse)
      const double* values_ = nullptr;
      //// (cut GA1: the adjoints of divide_columns' K x D divided points, in the store, carved in the forward)
      double* divided_points_adjoints_ = nullptr;

      //// (cut GA1: stock's own tape backwards, on numbers. Stock's nodes, in the order it makes them: divide_columns'
      ////  xn(n, d) = x(n, d) / l_d (operator/ of a number by a stan::math::var), n then d; square(sigma); then for each
      ////  pair, in the blocks of 10 (jb, ib from jb, j, i from max(ib, j + 1)), squared_distance(xn_i, xn_j), its * -0.5,
      ////  its exp and sigma_sq * that; the diagonal is square(sigma)'s own node and (j, i) is (i, j)'s. Their partials, the
      ////  last made first: each pair's g = adj(i, j) + adj(j, i), sigma_sq += g e, e's g sigma_sq, then e's own e, then
      ////  -0.5, then di = 2 adj (xn_i - xn_j) into xn_i and out of xn_j; the divides, l_d -= adj x / (l_d l_d); square's
      ////  sigma += adj 2 sigma. e and the squared distance are made again on the forward's own numbers)
      void chain() final {

            const long K = K_;
            const long D = D_;
            const double sigma_value = sigma_value_;
            const double sigma_sq = stan::math::square(sigma_value);
            double* const xn_adj = divided_points_adjoints_;
            for (long k = 0; k < K * D; k++) xn_adj[k] = 0.0;
            //// (the diagonal: square(sigma)'s own node, its readers' adjoints)
            double sigma_sq_adj = 0.0;
            for (long j = 0; j < K; j++) sigma_sq_adj += result_adjoints_[j + j * K];
            //// (the pairs, the reverse of stock's blocked order)
            constexpr long block_size = 10;
            const long last_block = ((K - 1) / block_size) * block_size;
            for (long jb = last_block; jb >= 0; jb -= block_size) {
                  for (long ib = last_block; ib >= jb; ib -= block_size) {
                        const long j_end = std::min(K, jb + block_size);
                        const long i_end = std::min(K, ib + block_size);
                        for (long j = j_end - 1; j >= jb; j--) {
                              for (long i = i_end - 1; i >= std::max(ib, j + 1); i--) {
                                    const double g = result_adjoints_[i + j * K] + result_adjoints_[j + i * K];
                                    double squared_distance_of_the_pair = 0.0;
                                    if constexpr (stan::is_var<T_l>::value) {
                                          for (long d = 0; d < D; d++) {
                                                const double difference = points_[i * D + d] / length_scale_values_[d]
                                                                          - points_[j * D + d] / length_scale_values_[d];
                                                squared_distance_of_the_pair += difference * difference;
                                          }
                                    } else {
                                          //// (cut GA2: divide_columns gives numbers, so stock's squared_distance is
                                          ////  Eigen's own squaredNorm of their difference, its vectorised reduction)
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> x_i(points_ + i * D, D);
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> x_j(points_ + j * D, D);
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> l(length_scale_values_, D);
                                          squared_distance_of_the_pair
                                              = (x_i.array() / l.array() - x_j.array() / l.array()).matrix().squaredNorm();
                                    }
                                    const double e = std::exp(squared_distance_of_the_pair * -0.5);
                                    //// (sigma_sq * e: stock's operator* of two stan::math::var, or of a number and one)
                                    if constexpr (stan::is_var<T_sigma>::value) {
                                          sigma_sq_adj += g * e;
                                    }
                                    const double e_adj = g * sigma_sq;
                                    if constexpr (stan::is_var<T_l>::value) {
                                          //// (exp: adj * its value; * -0.5: adj * -0.5)
                                          const double t_adj = e_adj * e;
                                          const double sd_adj = t_adj * -0.5;
                                          //// (squared_distance_vv_vari: di = 2 adj (v1 - v2), v1 += di, v2 -= di)
                                          for (long d = 0; d < D; d++) {
                                                const double di = 2 * sd_adj
                                                                  * (points_[i * D + d] / length_scale_values_[d]
                                                                     - points_[j * D + d] / length_scale_values_[d]);
                                                xn_adj[i * D + d] += di;
                                                xn_adj[j * D + d] -= di;
                                          }
                                    }
                              }
                        }
                  }
            }
            //// (divide_columns: xn(n, d) = x(n, d) / l_d, the last made first; stock's operator/ of an Arith by one)
            if constexpr (stan::is_var<T_l>::value) {
                  for (long n = K - 1; n >= 0; n--) {
                        for (long d = D - 1; d >= 0; d--) {
                              const double l_d = length_scale_values_[d];
                              length_scales_[d]->adj_ -= xn_adj[n * D + d] * points_[n * D + d] / (l_d * l_d);
                        }
                  }
            }
            //// (square(sigma): adj * 2.0 * sigma)
            if constexpr (stan::is_var<T_sigma>::value) {
                  sigma_->adj_ += sigma_sq_adj * 2.0 * sigma_value;
            }

      }

#if 0
      //// (the closed-form reverse GA1 replaces, kept, never built: sigma takes w * 2 c / sigma, l_d takes
      ////  w * c * diff_d^2 / l_d, another chain than stock's tape)
      void chain_of_the_closed_form_kept() {

            const long K = K_;
            const long D = D_;
            const double sigma_value = sigma_value_;
            double sigma_adjoint = 0.0;
            for (long s = 0; s < K; s += cols_of_a_chunk_) {
                  const long e = std::min(K, s + cols_of_a_chunk_);
                  for (long j = s; j < e; j++) {
                        sigma_adjoint += result_adjoints_[j + j * K] * 2.0 * sigma_value;
                        for (long i = j + 1; i < K; i++) {
                              const double w = result_adjoints_[i + j * K] + result_adjoints_[j + i * K];
                              const double c = values_[i + j * K];
                              sigma_adjoint += w * 2.0 * c / sigma_value;
                              if constexpr (stan::is_var<T_l>::value) {
                                    for (long d = 0; d < D; d++) {
                                          const double l_d = length_scale_values_[d];
                                          const double diff = points_[i * D + d] / l_d - points_[j * D + d] / l_d;
                                          length_scales_[d]->adj_ += w * c * diff * diff / l_d;
                                    }
                              }
                        }
                  }
            }
            if constexpr (stan::is_var<T_sigma>::value) {
                  sigma_->adj_ += sigma_adjoint;
            }

      }
#endif

      //// (the reverse on nested parameters it replaces, kept, not called)
      void chain_on_nested_parameters_kept() {

            const long K = K_;
            const long D = D_;
            long n_of_the_block = 0;
            //// (one nested block: stock's element on nested parameters, weighted by the adjoints, then grad)
            auto run_the_block = [&]() {

                  if (n_of_the_block == 0) return;
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  const auto sigma = parameter_of_a_nested_chunk<T_sigma>(sigma_value_);
                  stan::math::var* const l = nested_length_scales_;
                  for (long d = 0; d < D; d++) l[d] = stan::math::var(length_scale_values_[d]);
                  stan::math::var lp = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {

                        //// (stock's square(sigma), once a block; divide_columns' x_j ./ l once while j stays, x_i ./ l
                        ////  once a pair, in the two slots; stock's one squared_distance of the two divided points a pair)
                        const auto sigma_sq = stan::math::square(sigma);
                        stan::math::var* const x_i = nested_points_;
                        stan::math::var* const x_j = nested_points_ + D;
                        long j_of_the_slot = -1;
                        const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                        stan::math::var sum_of_the_block = 0.0;
                        for (long q = 0; q < n_of_the_block; q++) {
                              const long i = rows_of_the_block_[q];
                              const long j = cols_of_the_block_[q];
                              if (i == j) {
                                    //// (stock's diagonal: square(sigma))
                                    sum_of_the_block += result_adjoints_[j + j * K] * sigma_sq;
                                    continue;
                              }
                              const double w = result_adjoints_[i + j * K] + result_adjoints_[j + i * K];
                              if (j != j_of_the_slot) {
                                    for (long d = 0; d < D; d++) x_j[d] = points_[j * D + d] / l[d];
                                    j_of_the_slot = j;
                              }
                              for (long d = 0; d < D; d++) x_i[d] = points_[i * D + d] / l[d];
                              //// (Stan's squared_distance of the pair's D coordinates: on pieces of a fixed 48 when a chunk
                              ////  holds more than 48, and Stan's square of each difference left over, one at a go)
                              stan::math::var squared_distance_of_the_pair = 0.0;
                              long d = 0;
                              if (pieces_of_48) {
                                    for (; d + 48 <= D; d += 48) {
                                          squared_distance_of_the_pair += stan::math::squared_distance(Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(x_i + d),
                                                                                                       Eigen::Map<const Eigen::Matrix<stan::math::var, 48, 1>>(x_j + d));
                                    }
                              }
                              for (; d < D; d++) squared_distance_of_the_pair += stan::math::square(x_i[d] - x_j[d]);
                              sum_of_the_block += w * (sigma_sq * stan::math::exp(squared_distance_of_the_pair * -0.5));
                        }
                        return sum_of_the_block;

                  });
                  lp.grad();
                  if constexpr (stan::is_var<T_sigma>::value) {
                        add_the_adjoint_of_a_nested_parameter(sigma_, sigma);
                  }
                  if constexpr (stan::is_var<T_l>::value) {
                        for (long d = 0; d < D; d++) length_scales_[d]->adj_ += l[d].adj();
                  }
                  n_of_the_block = 0;

            };
            for (long s = 0; s < K; s += cols_of_a_chunk_) {
                  const long e = std::min(K, s + cols_of_a_chunk_);
                  for (long j = s; j < e; j++) {
                        for (long i = j; i < K; i++) {
                              const bool has_a_weight = i == j
                                  ? result_adjoints_[j + j * K] != 0.0
                                  : (result_adjoints_[i + j * K] + result_adjoints_[j + i * K]) != 0.0;
                              if (!has_a_weight) continue;
                              rows_of_the_block_[n_of_the_block] = i;
                              cols_of_the_block_[n_of_the_block] = j;
                              n_of_the_block++;
                              if (n_of_the_block == pairs_of_a_block_) run_the_block();
                        }
                  }
                  run_the_block();
            }

      }

};

template <typename R, typename T_x, typename T_sigma, typename T_l>
R gp_exp_quad_cov_of_a_length_scale_for_each_dimension_by_chunks(const std::vector<Eigen::Matrix<T_x, -1, 1>>& x,
                                                                const T_sigma& sigma,
                                                                const std::vector<T_l>& length_scale) {

      namespace ac = ::nico::auto_chunking;
      //// (stock's checks, in stock's order)
      stan::math::check_positive_finite("gp_exp_quad_cov", "magnitude", sigma);
      stan::math::check_positive_finite("gp_exp_quad_cov", "length scale", length_scale);
      const long K = static_cast<long>(x.size());
      R cov;
      if (K == 0) {
            return cov;
      }
      stan::math::check_size_match("gp_exp_quad_cov", "x dimension", x[0].size(), "number of length scales",
                                   length_scale.size());
      const long D = static_cast<long>(length_scale.size());
      //// (cut CC3: the calculator's elements of one chunk over K elements a column of the K x K result, as CC1)
      //// (cut GP2: the columns from the calculator's bytes, 24 for an element of a column chunk (its value and the
      ////  mirror's written, its adjoint zeroed), as the route of one length scale above; 0 bytes split the rows by N_chunks)
      // const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 0) / std::max(1L, K));
      const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(K * K, 24) / std::max(1L, K));
      //// (a nested block of pairs: at most min(48, chunk_size - 1), the size of anything made outside the workspace)
      const long pairs_of_a_block = std::max(1L, std::min(48L, ac::chunk_size_of_the_model() - 1));
      //// (the points, row i at i * D, in the store: read in the reverse, when x itself may be gone)
      double* const points = ac::numbers_of_the_evaluation(K * D);
      for (long i = 0; i < K; i++) {
            for (long d = 0; d < D; d++) points[i * D + d] = x[static_cast<std::size_t>(i)].coeff(d);
      }
      double* const length_scale_values = ac::numbers_of_the_evaluation(D);
      stan::math::vari** const length_scales = reinterpret_cast<stan::math::vari**>(ac::numbers_of_the_evaluation(D));
      stan::math::var* const nested_length_scales = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(D));
      //// (the two divided points of a pair, x_i ./ l and x_j ./ l, nested parameters in two slots of D)
      stan::math::var* const nested_points = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(2 * D));
      for (long d = 0; d < 2 * D; d++) new (nested_points + d) stan::math::var();
      for (long d = 0; d < D; d++) {
            length_scale_values[d] = stan::math::value_of(length_scale[static_cast<std::size_t>(d)]);
            new (nested_length_scales + d) stan::math::var();
            if constexpr (stan::is_var<T_l>::value) {
                  length_scales[d] = length_scale[static_cast<std::size_t>(d)].vi_;
            } else {
                  length_scales[d] = nullptr;
            }
      }
      long* const rows_of_the_block = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(pairs_of_a_block));
      long* const cols_of_the_block = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(pairs_of_a_block));
      const double sigma_value = stan::math::value_of(sigma);
      const double sigma_sq = stan::math::square(sigma_value);
      double* const values = ac::numbers_of_the_evaluation(K * K);
      double* const adjoints = ac::numbers_of_the_evaluation(K * K);
      //// (stock's values, a chunk of columns after another: the diagonal square(sigma), each pair
      ////  square(sigma) * exp(squared_distance(x_i ./ l, x_j ./ l) * -0.5), cov(j, i) = cov(i, j))
      for (long s = 0; s < K; s += cols_of_a_chunk) {
            const long e = std::min(K, s + cols_of_a_chunk);
            for (long k = s * K; k < e * K; k++) adjoints[k] = 0.0;
            for (long j = s; j < e; j++) {
                  values[j + j * K] = sigma_sq;
                  for (long i = j + 1; i < K; i++) {
                        double squared_distance_of_the_pair = 0.0;
                        if constexpr (stan::is_var<T_l>::value) {
                              for (long d = 0; d < D; d++) {
                                    const double difference = points[i * D + d] / length_scale_values[d]
                                                              - points[j * D + d] / length_scale_values[d];
                                    squared_distance_of_the_pair += difference * difference;
                              }
                        } else {
                              //// (cut GA2: numbers divided, so stock's squared_distance is Eigen's own squaredNorm)
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> x_i(points + i * D, D);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> x_j(points + j * D, D);
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> l(length_scale_values, D);
                              squared_distance_of_the_pair
                                  = (x_i.array() / l.array() - x_j.array() / l.array()).matrix().squaredNorm();
                        }
                        const double v = sigma_sq * std::exp(squared_distance_of_the_pair * -0.5);
                        values[i + j * K] = v;
                        values[j + i * K] = v;
                  }
            }
      }
      //// (cut GA1: the divided points' adjoints, K x D, for the reverse of stock's divide_columns)
      double* const divided_points_adjoints = ac::numbers_of_the_evaluation(K * D);
      stan::math::vari* sigma_node = nullptr;
      if constexpr (stan::is_var<T_sigma>::value) {
            sigma_node = sigma.vi_;
      }
      auto* const node = new node_of_gp_exp_quad_cov_of_a_length_scale_for_each_dimension<T_sigma, T_l>(sigma_node,
                                                                                                         length_scales,
                                                                                                         length_scale_values,
                                                                                                         nested_length_scales,
                                                                                                         nested_points,
                                                                                                         rows_of_the_block,
                                                                                                         cols_of_the_block,
                                                                                                         sigma_value,
                                                                                                         points,
                                                                                                         adjoints,
                                                                                                         K,
                                                                                                         D,
                                                                                                         cols_of_a_chunk,
                                                                                                         pairs_of_a_block);
      node->values_ = values;
      node->divided_points_adjoints_ = divided_points_adjoints;
      return result_held_over_the_two_stores<R>(values, adjoints, K, K);

}

}  // namespace chunked_functions
}  // namespace nico
