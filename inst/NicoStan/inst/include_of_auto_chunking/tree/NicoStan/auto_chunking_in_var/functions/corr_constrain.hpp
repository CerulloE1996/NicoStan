#pragma once
//// corr_constrain of a column of free values y, chunk by chunk: Stan's own maths of
//// stan/math/prim/constraint/corr_constrain.hpp, x = tanh(y), lp += sum(log1m(square(x))), as Stan's autodiff runs
//// it on a column of vars: tanh's partial 1 / (cosh(y) cosh(y)) (stan/math/rev/fun/tanh.hpp); the Jacobian term's
//// partial through square (2 x), log1m (1 / (u - 1), stan/math/rev/fun/log1m.hpp) and tanh,
//// ((1 / (x x - 1)) 2 x) / (cosh(y) cosh(y)). Run by functions/elementwise_constrain_run_by_chunks.hpp, as
//// functions/lub_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_constrain_declared.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct corr_constrain_run_by_chunks {

      inline double value(const double y) const { return std::tanh(y); }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            const double a_cosh = std::cosh(y);
            return 1.0 / (a_cosh * a_cosh);

      }
      inline double jacobian(const double y) const {

            const double x = std::tanh(y);
            return stan::math::log1m(x * x);

      }
      inline double jacobian_partial(const double y) const {

            const double x = std::tanh(y);
            const double a_cosh = std::cosh(y);
            return ((1.0 / (x * x - 1.0)) * 2.0 * x) / (a_cosh * a_cosh);

      }
      //// (#3 26 Nov 08:1x: the row's four numbers from one tanh(y) and one cosh(y), as stock's autodiff takes tanh_x
      ////  once (prim/constraint/corr_constrain.hpp) and tanh's reverse its cosh once (rev/fun/tanh.hpp); the same
      ////  expressions as the four calls above; without lp the Jacobian's two numbers are not made)
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            x = std::tanh(y);
            const double a_cosh = std::cosh(y);
            partial = 1.0 / (a_cosh * a_cosh);
            if constexpr (Jacobian) {
                  jacobian = stan::math::log1m(x * x);
                  jacobian_partial = ((1.0 / (x * x - 1.0)) * 2.0 * x) / (a_cosh * a_cosh);
            }

      }
      template <bool Jacobian>
      inline void forward_chunk(const double* y_ptr,
                                double* x_vals,
                                double* x_adjs,
                                const long n,
                                double& jacobian_out) const {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            x_arr = y_arr.tanh();
            a_arr.setZero();
            if constexpr (Jacobian) {
                  jacobian_out += (-x_arr.square()).log1p().sum();
            }

      }
      inline void reverse_chunk(const double* y_ptr,
                                const double* x_vals,
                                const double* x_adjs,
                                const double lp_adj,
                                const bool with_the_jacobian,
                                double* g_ptr,
                                const bool overwrite,
                                const long n) const {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g_ptr, n);
            if (overwrite) {
                  if (with_the_jacobian) {
                        g_arr = a_arr / y_arr.cosh().square() - (2.0 * lp_adj) * x_arr;
                  } else {
                        g_arr = a_arr / y_arr.cosh().square();
                  }
            } else {
                  if (with_the_jacobian) {
                        g_arr += a_arr / y_arr.cosh().square() - (2.0 * lp_adj) * x_arr;
                  } else {
                        g_arr += a_arr / y_arr.cosh().square();
                  }
            }

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> corr_constrain_by_chunks(const T& y,
                                               stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(corr_constrain_run_by_chunks{}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
