#pragma once
//// gp_exponential_cov(x, sigma, l) and gp_exponential_cov(x1, x2, sigma, l) of data points, chunk by chunk (his
//// BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/gp_exponential_cov.hpp
//// (its checks, sigma_sq = square(sigma), neg_inv_l = -1.0 / length_scale, cov(j, j) = sigma_sq, cov(i, j) = cov(j, i)
//// = sigma_sq * exp(neg_inv_l * distance(x[i], x[j])); the cross form cov(i, j) = sigma_sq * exp(neg_inv_l *
//// distance(x1[i], x2[j]))). The square form runs by functions/gp_matern32_cov.hpp's route of a covariance of data
//// points (its diagonal is stock's sigma_sq), the cross form by functions/gp_dot_prod_cov.hpp's route of two sets of
//// points; both keep every element's value, adjoint and partials in the store of the evaluation made once, one node.
//// Nothing bigger than min(50, chunk_size) is made. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/gp_exponential_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/distance.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/square.hpp>

namespace nico {
namespace chunked_functions {

//// (agent 087, 25 Nov, #2's ruling 1 and Enzo's 22:0x words: the hand partials of this kernel go, real stock having
////  no rev/fun file for gp_exponential_cov; kept as dead code under a macro that is never defined)
#ifdef NICOSTAN_THE_GP_ROUTES_WITH_HAND_PARTIALS_OF_BEFORE_THE_RULING_OF_25_NOV
//// Stock's element: with e = exp(neg_inv_l * dist), value = sigma_sq e, d/dsigma = 2 sigma e,
//// d/dl = sigma_sq e dist / l^2
struct kernel_of_gp_exponential_cov {

      template <typename A, typename B>
      static inline void of_a_pair(const A& x_i,
                                   const B& x_j,
                                   const double* theta,
                                   const double sigma_sq,
                                   double& value,
                                   double* partial) {

            const double neg_inv_l = -1.0 / theta[1];
            const double dist = stan::math::distance(x_i, x_j);
            const double e = stan::math::exp(neg_inv_l * dist);
            value = sigma_sq * e;
            partial[0] = 2.0 * theta[0] * e;
            partial[1] = value * dist / (theta[1] * theta[1]);
            partial[2] = 0.0;

      }

};
#endif

//// (stock's element, gp_exponential_cov.hpp:64-76 and 206-216: sigma_sq * exp(neg_inv_l * dist), sigma_sq =
////  square(sigma), neg_inv_l = -1.0 / length_scale; each call through its chunked route in stock's order)
struct element_of_gp_exponential_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return stan::math::distance(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A&) { return 0.0; }
      //// (stock's prim/fun/gp_exponential_cov.hpp:64-65, once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L& length_scale, const P&) {

            const auto sigma_sq = stan::math::square(sigma);
            const auto neg_inv_l = -1.0 / length_scale;
            return std::make_tuple(sigma_sq, neg_inv_l);

      }
      //// (stock's :76, each pair)
      template <typename K>
      static auto of_a_pair(const double dist, const K& kernel) {

            const auto& sigma_sq = std::get<0>(kernel);
            const auto& neg_inv_l = std::get<1>(kernel);
            return sigma_sq * stan::math::exp(neg_inv_l * dist);

      }
      //// (stock's :72, cov(j, j) = sigma_sq)
      template <typename K>
      static auto of_the_diagonal(const double, const K& kernel) {

            return std::get<0>(kernel);

      }

};

template <typename R, typename T_x, typename T_s, typename T_l>
R gp_exponential_cov_by_chunks(const std::vector<T_x>& x,
                               const T_s& sigma,
                               const T_l& length_scale) {

      //// (stock's checks, gp_exponential_cov.hpp, on the points read in place)
      const char* function = "gp_exponential_cov";
      const std::size_t x_size = x.size();
      const std::size_t x_obs_size = stan::math::size(x[0]);
      for (std::size_t i = 0; i < x_size; ++i) {
            stan::math::check_size_match(function, "x row", x_obs_size, "x's other row", stan::math::size(x[i]));
      }
      for (std::size_t i = 0; i < x_size; ++i) {
            stan::math::check_not_nan(function, "x", x[i]);
      }
      stan::math::check_positive_finite(function, "magnitude", sigma);
      stan::math::check_positive_finite(function, "length scale", length_scale);
      // return gp_covariance_of_data_points_by_chunks<R, kernel_of_gp_exponential_cov>(x, sigma, length_scale, 0.0);
      // return gp_covariance_by_nested_chunks<R, element_of_gp_exponential_cov>(x, x, true, sigma, length_scale, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_exponential_cov>(x, x, true, sigma, length_scale, 0.0);

}
template <typename R, typename T_x1, typename T_x2, typename T_s, typename T_l>
R gp_exponential_cov_by_chunks(const std::vector<T_x1>& x1,
                               const std::vector<T_x2>& x2,
                               const T_s& sigma,
                               const T_l& length_scale) {

      const char* function = "gp_exponential_cov";
      const std::size_t x1_size = x1.size();
      const std::size_t x2_size = x2.size();
      const std::size_t x1_obs_size = stan::math::size(x1[0]);
      for (std::size_t i = 0; i < x1_size; ++i) {
            stan::math::check_size_match(function, "x1's row", x1_obs_size, "x1's other row", stan::math::size(x1[i]));
      }
      for (std::size_t i = 0; i < x2_size; ++i) {
            stan::math::check_size_match(function, "x1's row", x1_obs_size, "x2's other row", stan::math::size(x2[i]));
      }
      for (std::size_t n = 0; n < x1_size; ++n) {
            stan::math::check_not_nan(function, "x1", x1[n]);
      }
      for (std::size_t n = 0; n < x2_size; ++n) {
            stan::math::check_not_nan(function, "x2", x2[n]);
      }
      stan::math::check_positive_finite(function, "magnitude", sigma);
      stan::math::check_positive_finite(function, "length scale", length_scale);
      // return gp_covariance_of_two_sets_of_points_by_chunks<R, kernel_of_gp_exponential_cov>(x1, x2, sigma,
      //                                                                                        length_scale);
      // return gp_covariance_by_nested_chunks<R, element_of_gp_exponential_cov>(x1, x2, false, sigma, length_scale, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_exponential_cov>(x1, x2, false, sigma, length_scale, 0.0);

}

}  // namespace chunked_functions
}  // namespace nico
