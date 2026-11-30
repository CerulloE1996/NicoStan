#pragma once
//// gp_matern52_cov(x, sigma, l) of data points x, chunk by chunk: Stan's own maths of
//// stan/math/prim/fun/gp_matern52_cov.hpp:38-107 (its checks, sigma_sq = square(sigma), root_5_inv_l = sqrt(5.0) / l,
//// inv_l_sq_5_3 = 5.0 / (3.0 * square(l)), cov(j, j) = sigma_sq, cov(i, j) = cov(j, i) = sigma_sq * (1.0 +
//// root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance) * exp(-root_5_inv_l * dist)), on the one route and node of
//// functions/gp_matern32_cov.hpp (gp_covariance_of_data_points_by_chunks). Nothing bigger than min(50, chunk_size).
#include <NicoStan/auto_chunking_in_var/functions/gp_matern52_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov.hpp>
#include <stan/math/prim/fun/squared_distance.hpp>

namespace nico {
namespace chunked_functions {

//// (agent 087, 25 Nov, #2's ruling 1: the hand partials go; the kernel kept here commented out)
// //// Stock's element of gp_matern52_cov.hpp, and its partials: with r = root_5_inv_l * dist (so inv_l_sq_5_3 *
// //// sq_distance = r^2 / 3) and e = exp(-r), value = sigma_sq (1 + r + r^2 / 3) e, d/dsigma = 2 sigma (1 + r + r^2 / 3) e,
// //// d/dl = sigma_sq r^2 (1 + r) e / (3 l)
// struct kernel_of_gp_matern52_cov {
//
//       template <typename T_x>
//       static inline void of_a_pair(const T_x& x_i,
//                                    const T_x& x_j,
//                                    const double* theta,
//                                    const double sigma_sq,
//                                    double& value,
//                                    double* partial) {
//
//             const double root_5_inv_l = stan::math::sqrt(5.0) / theta[1];
//             const double inv_l_sq_5_3 = 5.0 / (3.0 * stan::math::square(theta[1]));
//             const double sq_distance = stan::math::squared_distance(x_i, x_j);
//             const double dist = stan::math::sqrt(sq_distance);
//             const double r = root_5_inv_l * dist;
//             const double e = stan::math::exp(-root_5_inv_l * dist);
//             const double poly = 1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance;
//             value = sigma_sq * poly * e;
//             partial[0] = 2.0 * theta[0] * poly * e;
//             partial[1] = sigma_sq * r * r * (1.0 + r) * e / (3.0 * theta[1]);
//             partial[2] = 0.0;
//
//       }
//
// };

//// Stock's element (the pair's number is sq_distance; dist = sqrt(sq_distance) as stock takes it); the diagonal sigma_sq
struct element_of_gp_matern52_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return stan::math::squared_distance(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A&) { return 0.0; }
      //// (stock's prim/fun/gp_matern52_cov.hpp:61-63, once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L& length_scale, const P&) {

            const auto sigma_sq = stan::math::square(sigma);
            const auto root_5_inv_l = stan::math::sqrt(5.0) / length_scale;
            const auto inv_l_sq_5_3 = 5.0 / (3.0 * stan::math::square(length_scale));
            return std::make_tuple(sigma_sq, root_5_inv_l, inv_l_sq_5_3);

      }
      //// (stock's :73-79, each pair)
      template <typename K>
      static auto of_a_pair(const double sq_distance, const K& kernel) {

            const auto& sigma_sq = std::get<0>(kernel);
            const auto& root_5_inv_l = std::get<1>(kernel);
            const auto& inv_l_sq_5_3 = std::get<2>(kernel);
            const double dist = stan::math::sqrt(sq_distance);
            return sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance)
                   * stan::math::exp(-root_5_inv_l * dist);

      }
      //// (stock's :70, cov(j, j) = sigma_sq)
      template <typename K>
      static auto of_the_diagonal(const double, const K& kernel) {

            return std::get<0>(kernel);

      }

};

template <typename R, typename T_x, typename T_s, typename T_l>
R gp_matern52_cov_by_chunks(const std::vector<T_x>& x,
                            const T_s& sigma,
                            const T_l& length_scale) {

      //// (stock's checks, gp_matern52_cov.hpp, on the points read in place)
      const size_t x_size = x.size();
      for (size_t n = 0; n < x_size; ++n) {
            stan::math::check_not_nan("gp_matern52_cov", "x", x[n]);
      }
      stan::math::check_positive_finite("gp_matern52_cov", "magnitude", sigma);
      stan::math::check_positive_finite("gp_matern52_cov", "length scale", length_scale);
      // return gp_covariance_of_data_points_by_chunks<R, kernel_of_gp_matern52_cov>(x, sigma, length_scale, 0.0);
      //// (agent 087, 25 Nov, #2's ruling 1: no hand partials, as real stock has no rev/fun file for gp_matern52_cov.
      ////  Stock's element, gp_matern52_cov.hpp:61-78: sq_distance = squared_distance(x[i], x[j]), dist =
      ////  sqrt(sq_distance), sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance)
      ////  * exp(-root_5_inv_l * dist), each call through its chunked route in stock's order (functions/gp_matern32_cov.hpp);
      ////  the diagonal sigma_sq)
      //// (agent 087, 22:1x: the composed routes on the main tape are replaced by one node with nested autodiff per
      ////  column block, functions/gp_matern32_cov.hpp gp_covariance_by_nested_chunks)
      // return gp_covariance_by_nested_chunks<R, element_of_gp_matern52_cov>(x, x, true, sigma, length_scale, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_matern52_cov>(x, x, true, sigma, length_scale, 0.0);

}

}  // namespace chunked_functions
}  // namespace nico
