#pragma once
//// gp_periodic_cov(x, sigma, l, p) of data points x, chunk by chunk: Stan's own maths of
//// stan/math/prim/fun/gp_periodic_cov.hpp:44-117 (its checks, sigma_sq = square(sigma), neg_two_inv_l_sq = -2.0 *
//// inv_square(l), pi_div_p = pi() / p, cov(j, j) = sigma_sq, cov(i, j) = cov(j, i) = sigma_sq * exp(square(sin(pi_div_p
//// * distance(x[i], x[j]))) * neg_two_inv_l_sq)), and of stan/math/rev/fun/gp_periodic_cov.hpp (the same element, l and
//// p vars), on the one route and node of functions/gp_matern32_cov.hpp. Nothing bigger than min(50, chunk_size).
#include <NicoStan/auto_chunking_in_var/functions/gp_periodic_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/cos.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#include <stan/math/prim/fun/sin.hpp>

namespace nico {
namespace chunked_functions {

//// Stock's element, and its partials: with u = pi_div_p * dist, S = sin(u), value = sigma_sq exp(-2 S^2 / l^2),
//// d/dsigma = 2 sigma exp(-2 S^2 / l^2), d/dl = value 4 S^2 / l^3, d/dp = value 4 S cos(u) u / (l^2 p)
struct kernel_of_gp_periodic_cov {

      template <typename T_x>
      static inline void of_a_pair(const T_x& x_i,
                                   const T_x& x_j,
                                   const double* theta,
                                   const double sigma_sq,
                                   const bool p_has_a_node,
                                   double& value,
                                   double* partial) {

            //// (theta[3] = neg_two_inv_l_sq = -2.0 * inv_square(l), theta[4] = pi_div_p = pi() / p, theta[5] = 4 / l^3,
            ////  theta[6] = 4 / (l^2 p): worked out once for the call, as stock's rev gp_periodic_cov does)
            const double u = theta[4] * stan::math::distance(x_i, x_j);
            const double sin_u = stan::math::sin(u);
            const double e = stan::math::exp(stan::math::square(sin_u) * theta[3]);
            value = sigma_sq * e;
            //// (d/dsigma = 2 sigma e = (2 / sigma) value: the node reads it from the value kept)
            partial[1] = value * sin_u * sin_u * theta[5];
            if (p_has_a_node) partial[2] = value * sin_u * stan::math::cos(u) * u * theta[6];

      }

};

//// The one node of the lower-triangle route below: its reverse, a chunk of columns at a time, adds into each
//// parameter with a node, for each pair i > j, w = adj(i, j) + adj(j, i) times the pair's partial (kept once, for the
//// lower triangle, packed by column), and for the diagonal adj(j, j) times sigma_sq's partial in sigma, 2 sigma; as
//// stock's rev gp_periodic_cov vari keeps its lower triangle and adds both adjoints of a pair
class node_of_gp_periodic_cov_of_the_lower_triangle final : public stan::math::vari {

public:
      stan::math::vari* sigma_node_;
      stan::math::vari* l_node_;
      stan::math::vari* p_node_;
      const double* values_;
      const double* l_partials_;
      const double* p_partials_;
      const double* result_adjoints_;
      const double two_sigma_;
      const double two_over_sigma_;
      const long n_;
      const long cols_of_a_chunk_;

      node_of_gp_periodic_cov_of_the_lower_triangle(stan::math::vari* sigma_node,
                                                    stan::math::vari* l_node,
                                                    stan::math::vari* p_node,
                                                    const double* values,
                                                    const double* l_partials,
                                                    const double* p_partials,
                                                    const double* result_adjoints,
                                                    const double two_sigma,
                                                    const double two_over_sigma,
                                                    const long n,
                                                    const long cols_of_a_chunk)
          : stan::math::vari(0.0),
            sigma_node_(sigma_node),
            l_node_(l_node),
            p_node_(p_node),
            values_(values),
            l_partials_(l_partials),
            p_partials_(p_partials),
            result_adjoints_(result_adjoints),
            two_sigma_(two_sigma),
            two_over_sigma_(two_over_sigma),
            n_(n),
            cols_of_a_chunk_(cols_of_a_chunk) {}

      void chain() final {

            const long n = n_;
            double sum_of_sigma = 0.0;
            //// (the pairs' sum of w value, times 2 / sigma once: d/dsigma of a pair is (2 / sigma) value)
            double sum_of_the_values = 0.0;
            double sum_of_l = 0.0;
            double sum_of_p = 0.0;
            long q = 0;
            //// (the forward's tiles, in its order, so q matches the packed partials)
            for (long s = 0; s < n; s += cols_of_a_chunk_) {
                  const long e = std::min(n, s + cols_of_a_chunk_);
                  for (long j = s; j < e; j++) {
                        sum_of_sigma += result_adjoints_[j + j * n] * two_sigma_;
                  }
                  for (long r = s; r < n; r += cols_of_a_chunk_) {
                        const long f = std::min(n, r + cols_of_a_chunk_);
                        for (long j = s; j < e; j++) {
                              for (long i = std::max(r, j + 1); i < f; i++) {
                                    const double w = result_adjoints_[i + j * n] + result_adjoints_[j + i * n];
                                    if (sigma_node_ != nullptr) sum_of_the_values += w * values_[i + j * n];
                                    if (l_partials_ != nullptr) sum_of_l += w * l_partials_[q];
                                    if (p_partials_ != nullptr) sum_of_p += w * p_partials_[q];
                                    q++;
                              }
                        }
                  }
            }
            sum_of_sigma += sum_of_the_values * two_over_sigma_;
            if (sigma_node_ != nullptr) sigma_node_->adj_ += sum_of_sigma;
            if (l_node_ != nullptr) l_node_->adj_ += sum_of_l;
            if (p_node_ != nullptr) p_node_->adj_ += sum_of_p;

      }

};

//// The route of gp_periodic_cov's data points with the lower triangle alone: a chunk of columns at a time (the
//// calculator's chunk of the n columns), only i > j worked out by stock's element and partials
//// (kernel_of_gp_periodic_cov above), its value written at (i, j) and (j, i) (stock's cov(j, i) = cov(i, j)), the
//// diagonal stock's sigma_sq; the values and adjoints n x n, the partials n (n - 1) / 2 of each parameter with a
//// node, theta and a pair's 3 partials, all in the store of the evaluation made once (numbers_of_the_evaluation);
//// the result held over the two stores
template <typename R, typename T_x, typename T_s, typename T_l, typename T_p>
R gp_periodic_cov_of_the_lower_triangle_by_chunks(const std::vector<T_x>& x,
                                                  const T_s& sigma,
                                                  const T_l& l,
                                                  const T_p& p) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      const long pairs = std::max(n * (n - 1) / 2, 1L);
      //// (cut CC3: the calculator's elements of one chunk over n elements a column of the n x n result, as CC1)
      //// (cut GP1: the tile from the calculator's bytes, those one element of it touches: its value and the mirror's,
      ////  its adjoint, and l's and p's partials when they are made; 0 bytes split the rows by N_chunks)
      // const long cols_of_a_chunk = std::max(1L, rows_of_a_chunk_by_the_calculator(n * n, 0) / std::max(1L, n));
      const long bytes_of_an_element_of_a_tile = 8L * (3L + (stan::is_constant_all<T_l>::value ? 0L : 1L)
                                                       + (stan::is_constant_all<T_p>::value ? 0L : 1L));
      const long cols_of_a_chunk
          = std::max(1L, rows_of_a_chunk_by_the_calculator(n * n, bytes_of_an_element_of_a_tile) / std::max(1L, n));
      double* const theta = ac::numbers_of_the_evaluation(7);
      theta[0] = stan::math::value_of(sigma);
      theta[1] = stan::math::value_of(l);
      theta[2] = stan::math::value_of(p);
      //// (stock's rev gp_periodic_cov: its constants once for the call)
      theta[3] = -2.0 * stan::math::inv_square(theta[1]);
      theta[4] = stan::math::pi() / theta[2];
      theta[5] = 4.0 / (theta[1] * theta[1] * theta[1]);
      theta[6] = 4.0 / (theta[1] * theta[1] * theta[2]);
      double* const partial = ac::numbers_of_the_evaluation(3);
      stan::math::vari* const sigma_node = node_of_a_parameter_of_a_gp_covariance(sigma);
      stan::math::vari* const l_node = node_of_a_parameter_of_a_gp_covariance(l);
      stan::math::vari* const p_node = node_of_a_parameter_of_a_gp_covariance(p);
      double* const values = ac::numbers_of_the_evaluation(n * n);
      double* const adjoints = ac::numbers_of_the_evaluation(n * n);
      double* const l_partials = l_node != nullptr ? ac::numbers_of_the_evaluation(pairs) : nullptr;
      double* const p_partials = p_node != nullptr ? ac::numbers_of_the_evaluation(pairs) : nullptr;
      //// (stock's sigma_sq = square(sigma))
      const double sigma_sq = stan::math::square(theta[0]);
      //// (the lower triangle in tiles: a chunk of columns [s, e), then a chunk of rows [r, f) from r = s, so (j, i) of a
      ////  tile sits in its f - r rows; node_of_gp_periodic_cov_of_the_lower_triangle walks the same order, so q matches)
      long q = 0;
      for (long s = 0; s < n; s += cols_of_a_chunk) {
            const long e = std::min(n, s + cols_of_a_chunk);
            for (long j = s; j < e; j++) {
                  values[j + j * n] = sigma_sq;
                  for (long i = 0; i < n; i++) adjoints[i + j * n] = 0.0;
            }
            for (long r = s; r < n; r += cols_of_a_chunk) {
                  const long f = std::min(n, r + cols_of_a_chunk);
                  for (long j = s; j < e; j++) {
                        for (long i = std::max(r, j + 1); i < f; i++) {
                              double value = 0.0;
                              kernel_of_gp_periodic_cov::of_a_pair(x[i], x[j], theta, sigma_sq, p_node != nullptr, value,
                                                                   partial);
                              values[i + j * n] = value;
                              values[j + i * n] = value;
                              if (l_partials != nullptr) l_partials[q] = partial[1];
                              if (p_partials != nullptr) p_partials[q] = partial[2];
                              q++;
                        }
                  }
            }
      }
      (void)(new node_of_gp_periodic_cov_of_the_lower_triangle(sigma_node, l_node, p_node, values, l_partials,
                                                               p_partials, adjoints, 2.0 * theta[0], 2.0 / theta[0], n,
                                                               cols_of_a_chunk));
      return result_held_over_the_two_stores<R>(values, adjoints, n, n);

}

template <typename R, typename T_x, typename T_sigma, typename T_l, typename T_p>
R gp_periodic_cov_by_chunks(const std::vector<T_x>& x,
                            const T_sigma& sigma,
                            const T_l& l,
                            const T_p& p) {

      //// (stock's checks, prim/fun/gp_periodic_cov.hpp, on the points read in place)
      const char* fun = "gp_periodic_cov";
      stan::math::check_positive(fun, "signal standard deviation", sigma);
      stan::math::check_positive(fun, "length-scale", l);
      stan::math::check_positive(fun, "period", p);
      for (size_t n = 0; n < x.size(); ++n) {
            stan::math::check_not_nan(fun, "element of x", x[n]);
      }
      //// (the lower triangle alone: its partials once a pair, both adjoints of a pair in the reverse)
      return gp_periodic_cov_of_the_lower_triangle_by_chunks<R>(x, sigma, l, p);
      // return gp_covariance_of_data_points_by_chunks<R, kernel_of_gp_periodic_cov>(x, sigma, l, p);

}
//// (agent 087, 25 Nov, #2's ruling 1) The prim forms (l or p a number, so never stock's rev vari above, which the
//// tree's rev/fun/gp_periodic_cov.hpp keeps for l and p both vars): stock's element, prim/fun/gp_periodic_cov.hpp:66-81,
//// sigma_sq * exp(square(sin(pi_div_p * distance(x[i], x[j]))) * neg_two_inv_l_sq), with sigma_sq = square(sigma),
//// neg_two_inv_l_sq = -2.0 * inv_square(l), pi_div_p = pi() / p, each call through its chunked route in stock's
//// order (functions/gp_matern32_cov.hpp); the diagonal sigma_sq
struct element_of_gp_periodic_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return stan::math::distance(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A&) { return 0.0; }
      //// (stock's prim/fun/gp_periodic_cov.hpp:66-68, once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L& l, const P& p) {

            const auto sigma_sq = stan::math::square(sigma);
            const auto neg_two_inv_l_sq = -2.0 * stan::math::inv_square(l);
            const auto pi_div_p = stan::math::pi() / p;
            return std::make_tuple(sigma_sq, neg_two_inv_l_sq, pi_div_p);

      }
      //// (stock's :78-81, each pair)
      template <typename K>
      static auto of_a_pair(const double dist, const K& kernel) {

            const auto& sigma_sq = std::get<0>(kernel);
            const auto& neg_two_inv_l_sq = std::get<1>(kernel);
            const auto& pi_div_p = std::get<2>(kernel);
            return sigma_sq * stan::math::exp(stan::math::square(stan::math::sin(pi_div_p * dist)) * neg_two_inv_l_sq);

      }
      //// (stock's :75, cov(j, j) = sigma_sq)
      template <typename K>
      static auto of_the_diagonal(const double, const K& kernel) {

            return std::get<0>(kernel);

      }

};
template <typename R, typename T_x, typename T_sigma, typename T_l, typename T_p>
R gp_periodic_cov_of_the_prim_forms_by_chunks(const std::vector<T_x>& x,
                                              const T_sigma& sigma,
                                              const T_l& l,
                                              const T_p& p) {

      const char* fun = "gp_periodic_cov";
      stan::math::check_positive(fun, "signal standard deviation", sigma);
      stan::math::check_positive(fun, "length-scale", l);
      stan::math::check_positive(fun, "period", p);
      for (size_t n = 0; n < x.size(); ++n) {
            stan::math::check_not_nan(fun, "element of x", x[n]);
      }
      //// (agent 087, 22:1x: one node with nested autodiff per column block, functions/gp_matern32_cov.hpp)
      // return gp_covariance_by_nested_chunks<R, element_of_gp_periodic_cov>(x, x, true, sigma, l, p);
      return gp_covariance_by_forward_partials<R, element_of_gp_periodic_cov>(x, x, true, sigma, l, p);

}

}  // namespace chunked_functions
}  // namespace nico
