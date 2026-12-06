#pragma once
//// fabs of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/fabs.hpp (a > 0: the value
//// a, partial 1; a < 0: the value -a, partial -1; a == 0: the value 0, partial 0; NaN: the value NaN and
//// a.adj() = NaN, so the partial is NaN), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct fabs_run_by_chunks {

      static inline double value(const double x) {

            if (x > 0.0) {
                  return x;
            } else if (x < 0.0) {
                  return -x;
            } else if (x == 0) {
                  return 0.0;
            } else {
                  return stan::math::NOT_A_NUMBER;
            }

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            if (x > 0.0) {
                  return 1.0;
            } else if (x < 0.0) {
                  return -1.0;
            } else if (x == 0) {
                  return 0.0;
            } else {
                  return stan::math::NOT_A_NUMBER;
            }

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> out_arr(out, n);
            out_arr = x_arr.abs();

      }
      static inline void adjoint_chunk(const double* const adj,
                                       const double* const x,
                                       const double* const val,
                                       double* const dst,
                                       const long n,
                                       const bool assigned) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            const auto contrib = (x_arr > 0.0).select(a_arr, (x_arr < 0.0).select(-a_arr, (x_arr == 0.0).select(a_arr * x_arr, stan::math::NOT_A_NUMBER)));
            if (assigned) {
                  g_arr = contrib;
            } else {
                  g_arr += contrib;
            }

      }

};

struct fabs_of_a_var_matrix_run_by_chunks {

      static inline double value(const double x) {

            if (stan::math::is_nan(x)) {
                  return stan::math::NOT_A_NUMBER;
            } else {
                  return std::abs(x);
            }

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            if (stan::math::is_nan(x)) {
                  return stan::math::NOT_A_NUMBER;
            } else if (x < 0.0) {
                  return -1.0;
            } else {
                  return 1.0;
            }

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> out_arr(out, n);
            out_arr = x_arr.abs();

      }
      static inline void adjoint_chunk(const double* const adj,
                                       const double* const x,
                                       const double* const val,
                                       double* const dst,
                                       const long n,
                                       const bool assigned) {

            (void)val;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(adj, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(dst, n);
            const auto contrib = (x_arr.isNaN()).select(stan::math::NOT_A_NUMBER, (x_arr < 0.0).select(-a_arr, a_arr));
            if (assigned) {
                  g_arr = contrib;
            } else {
                  g_arr += contrib;
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
