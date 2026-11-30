#pragma once
//// gp_dot_prod_cov(x, sigma) and gp_dot_prod_cov(x1, x2, sigma) of data points, chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/fun/gp_dot_prod_cov.hpp (its checks,
//// sigma_sq = square(sigma), cov(j, j) = sigma_sq + dot_self(x[j]) (x[j] * x[j] for numbers), cov(i, j) = cov(j, i)
//// = sigma_sq + dot_product(x[i], x[j]) (x[i] * x[j]); the cross form cov(i, j) = sigma_sq + dot_product(x1[i], x2[j])).
//// The result's elements are cut by the calculator (chunk_size_of) in column-major order, each element's value,
//// adjoint and its partial in sigma in the store of the evaluation made once (numbers_of_the_evaluation); the one node
//// is functions/gp_matern32_cov.hpp's node_of_a_gp_covariance_run_by_chunks (its reverse adds, chunk by chunk, each
//// element's adjoint times its partials into each parameter that is a var). The result holds no element of its own:
//// a handle onto the two stores (result_held_over_the_two_stores, rearrangement_run_by_chunks.hpp). Nothing bigger
//// than min(50, chunk_size) is made. The two routes here (a square covariance whose diagonal has its own kernel, and
//// the cross covariance of two sets of points) are shared by functions/gp_exp_quad_cov.hpp and
//// functions/gp_exponential_cov.hpp, which give only their own element (kernel) and checks. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern32_cov.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (a_gp_cross_covariance_takes, the test of the cross form, is in functions/gp_dot_prod_cov_declared.hpp, where the
////  wirings read it)

//// (agent 087, 25 Nov, #2's ruling 1 and Enzo's 22:0x words: the two routes and the kernel below wrote hand partials,
////  where real stock has no rev/fun file for gp_dot_prod_cov; they are kept as dead code under a macro that is never
////  defined, and the functions after them run Stan's own element through the chunked routes of
////  functions/gp_matern32_cov.hpp)
#ifdef NICOSTAN_THE_GP_ROUTES_WITH_HAND_PARTIALS_OF_BEFORE_THE_RULING_OF_25_NOV
//// The route of a square covariance whose diagonal has its own kernel: Kernel::of_the_diagonal(x[j], theta, sigma_sq,
//// value, partials) gives stock's cov(j, j), Kernel::of_a_pair(x[i], x[j], ...) stock's cov(i, j) below it, and the
//// element above the diagonal is the one below it (stock's cov(j, i) = cov(i, j)), whose column came first
template <typename R, typename Kernel, typename T_x, typename T_s, typename T_l>
R gp_covariance_with_its_own_diagonal_by_chunks(const std::vector<T_x>& x,
                                                const T_s& sigma,
                                                const T_l& l) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      const long elements = n * n;
      //// (the bytes of one element: its value and adjoint, 16, and up to 3 partials, 24)
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 40);
      const double theta[3] = {stan::math::value_of(sigma), stan::math::value_of(l), 0.0};
      stan::math::vari* const parameters[3] = {node_of_a_parameter_of_a_gp_covariance(sigma),
                                               node_of_a_parameter_of_a_gp_covariance(l), nullptr};
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      double* partials[3] = {nullptr, nullptr, nullptr};
      for (int q = 0; q < 3; q++) {
            if (parameters[q] != nullptr) partials[q] = ac::numbers_of_the_evaluation(elements);
      }
      //// (stock's T_sigma sigma_sq = square(sigma))
      const double sigma_sq = stan::math::square(theta[0]);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            long i = s % n;
            long j = s / n;
            for (long k = s; k < e; k++, i = (i + 1 == n) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                  if (i >= j) {
                        double partial[3] = {0.0, 0.0, 0.0};
                        if (i == j) {
                              Kernel::of_the_diagonal(x[j], theta, sigma_sq, values[k], partial);
                        } else {
                              Kernel::of_a_pair(x[i], x[j], theta, sigma_sq, values[k], partial);
                        }
                        for (int q = 0; q < 3; q++) {
                              if (partials[q] != nullptr) partials[q][k] = partial[q];
                        }
                  } else {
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

//// The route of a cross covariance, x1.size() x x2.size(): Kernel::of_a_pair(x1[i], x2[j], theta, sigma_sq, value,
//// partials) gives stock's cov(i, j), every element by itself (stock's blocked loop computes each element once, in
//// any order, so the column-major cut gives the same elements)
template <typename R, typename Kernel, typename T_x1, typename T_x2, typename T_s, typename T_l>
R gp_covariance_of_two_sets_of_points_by_chunks(const std::vector<T_x1>& x1,
                                                const std::vector<T_x2>& x2,
                                                const T_s& sigma,
                                                const T_l& l) {

      namespace ac = ::nico::auto_chunking;
      const long n1 = static_cast<long>(x1.size());
      const long n2 = static_cast<long>(x2.size());
      const long elements = n1 * n2;
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 40);
      const double theta[3] = {stan::math::value_of(sigma), stan::math::value_of(l), 0.0};
      stan::math::vari* const parameters[3] = {node_of_a_parameter_of_a_gp_covariance(sigma),
                                               node_of_a_parameter_of_a_gp_covariance(l), nullptr};
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      double* partials[3] = {nullptr, nullptr, nullptr};
      for (int q = 0; q < 3; q++) {
            if (parameters[q] != nullptr) partials[q] = ac::numbers_of_the_evaluation(elements);
      }
      const double sigma_sq = stan::math::square(theta[0]);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long e = std::min(elements, s + elements_of_a_chunk);
            long i = s % n1;
            long j = s / n1;
            for (long k = s; k < e; k++, i = (i + 1 == n1) ? 0 : i + 1, j += (i == 0) ? 1 : 0) {
                  double partial[3] = {0.0, 0.0, 0.0};
                  Kernel::of_a_pair(x1[i], x2[j], theta, sigma_sq, values[k], partial);
                  for (int q = 0; q < 3; q++) {
                        if (partials[q] != nullptr) partials[q][k] = partial[q];
                  }
                  adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_a_gp_covariance_run_by_chunks(parameters, partials, adjoints, elements, elements_of_a_chunk));
      return result_held_over_the_two_stores<R>(values, adjoints, n1, n2);

}

//// Stock's element of gp_dot_prod_cov.hpp: sigma_sq + dot_product(x_i, x_j) (x_i * x_j for numbers), the diagonal
//// sigma_sq + dot_self(x_j) (x_j * x_j); its partial in sigma 2 sigma
struct kernel_of_gp_dot_prod_cov {

      template <typename A, typename B>
      static inline void of_a_pair(const A& x_i,
                                   const B& x_j,
                                   const double* theta,
                                   const double sigma_sq,
                                   double& value,
                                   double* partial) {

            if constexpr (stan::is_stan_scalar<A>::value) {
                  value = sigma_sq + x_i * x_j;
            } else {
                  value = sigma_sq + stan::math::dot_product(x_i, x_j);
            }
            partial[0] = 2.0 * theta[0];

      }
      template <typename A>
      static inline void of_the_diagonal(const A& x_j,
                                         const double* theta,
                                         const double sigma_sq,
                                         double& value,
                                         double* partial) {

            if constexpr (stan::is_stan_scalar<A>::value) {
                  value = sigma_sq + x_j * x_j;
            } else {
                  value = sigma_sq + stan::math::dot_self(x_j);
            }
            partial[0] = 2.0 * theta[0];

      }

};

#endif

//// (stock's own dot product of two points, x_i * x_j for numbers, dot_product(x_i, x_j) for columns; and of a point
////  with itself, x_j * x_j or dot_self(x_j))
struct dot_product_of_two_points {

      template <typename A, typename B>
      double operator()(const A& a, const B& b) const {

            if constexpr (stan::is_stan_scalar<A>::value) {
                  return a * b;
            } else {
                  return stan::math::dot_product(a, b);
            }

      }

};
struct dot_self_of_a_point {

      template <typename A>
      double operator()(const A& a) const {

            if constexpr (stan::is_stan_scalar<A>::value) {
                  return a * a;
            } else {
                  return stan::math::dot_self(a);
            }

      }

};

//// (stock's element, gp_dot_prod_cov.hpp:56-72 and 179-188: sigma_sq + dot_product(x_i, x_j), the diagonal
////  sigma_sq + dot_self(x_j); the pair's number is the dot product, the diagonal's dot_self)
struct element_of_gp_dot_prod_cov {

      template <typename A, typename B>
      static double number_of_a_pair(const A& a, const B& b) { return dot_product_of_two_points{}(a, b); }
      template <typename A>
      static double number_of_the_diagonal(const A& a) { return dot_self_of_a_point{}(a); }
      //// (stock's prim/fun/gp_dot_prod_cov.hpp:56, once)
      template <typename S, typename L, typename P>
      static auto parameters_of_the_kernel(const S& sigma, const L&, const P&) {

            const auto sigma_sq = stan::math::square(sigma);
            return std::make_tuple(sigma_sq);

      }
      //// (stock's :67, each pair)
      template <typename K>
      static auto of_a_pair(const double dot, const K& kernel) {

            return std::get<0>(kernel) + dot;

      }
      //// (stock's :63, cov(j, j) = sigma_sq + dot_self(x[j]))
      template <typename K>
      static auto of_the_diagonal(const double dot_self, const K& kernel) {

            return std::get<0>(kernel) + dot_self;

      }

};

template <typename R, typename T_x, typename T_sigma>
R gp_dot_prod_cov_by_chunks(const std::vector<T_x>& x,
                            const T_sigma& sigma) {

      //// (stock's checks, gp_dot_prod_cov.hpp, on the points read in place: the vector form checks sigma not nan, not
      ////  negative and finite, and each x[i] not nan and finite; the number form sigma not negative and finite, and x
      ////  finite)
      if constexpr (stan::is_stan_scalar<T_x>::value) {
            stan::math::check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
            stan::math::check_finite("gp_dot_prod_cov", "sigma", sigma);
            stan::math::check_finite("gp_dot_prod_cov", "x", x);
      } else {
            stan::math::check_not_nan("gp_dot_prod_cov", "sigma", sigma);
            stan::math::check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
            stan::math::check_finite("gp_dot_prod_cov", "sigma", sigma);
            for (std::size_t i = 0; i < x.size(); ++i) {
                  stan::math::check_not_nan("gp_dot_prod_cov", "x", x[i]);
                  stan::math::check_finite("gp_dot_prod_cov", "x", x[i]);
            }
      }
      // return gp_covariance_with_its_own_diagonal_by_chunks<R, kernel_of_gp_dot_prod_cov>(x, sigma, 0.0);
      //// (stock's element, gp_dot_prod_cov.hpp:56-72: sigma_sq = square(sigma); below the diagonal sigma_sq +
      ////  dot_product(x[i], x[j]); on it sigma_sq + dot_self(x[j]); each sum through operator+'s chunked route)
      //// (agent 087, 22:1x: one node with nested autodiff per column block, functions/gp_matern32_cov.hpp)
      // return gp_covariance_by_nested_chunks<R, element_of_gp_dot_prod_cov>(x, x, true, sigma, 0.0, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_dot_prod_cov>(x, x, true, sigma, 0.0, 0.0);

}
template <typename R, typename T_x1, typename T_x2, typename T_sigma>
R gp_dot_prod_cov_by_chunks(const std::vector<T_x1>& x1,
                            const std::vector<T_x2>& x2,
                            const T_sigma& sigma) {

      stan::math::check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
      stan::math::check_finite("gp_dot_prod_cov", "sigma", sigma);
      if constexpr (stan::is_stan_scalar<T_x1>::value) {
            stan::math::check_finite("gp_dot_prod_cov", "x1", x1);
            stan::math::check_finite("gp_dot_prod_cov", "x2", x2);
      } else {
            for (std::size_t i = 0; i < x1.size(); ++i) {
                  stan::math::check_finite("gp_dot_prod_cov", "x1", x1[i]);
            }
            for (std::size_t i = 0; i < x2.size(); ++i) {
                  stan::math::check_finite("gp_dot_prod_cov", "x2", x2[i]);
            }
      }
      // return gp_covariance_of_two_sets_of_points_by_chunks<R, kernel_of_gp_dot_prod_cov>(x1, x2, sigma, 0.0);
      //// (stock's element, gp_dot_prod_cov.hpp:179-188: sigma_sq + dot_product(x1[i], x2[j]) for every pair)
      // return gp_covariance_by_nested_chunks<R, element_of_gp_dot_prod_cov>(x1, x2, false, sigma, 0.0, 0.0);
      return gp_covariance_by_forward_partials<R, element_of_gp_dot_prod_cov>(x1, x2, false, sigma, 0.0, 0.0);

}

}  // namespace chunked_functions
}  // namespace nico
