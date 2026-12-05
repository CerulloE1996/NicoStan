#pragma once
//// positive_constrain of a column of free values y, chunk by chunk: Stan's own maths of
//// stan/math/prim/constraint/positive_constrain.hpp, x = exp(y), and with lp, lp += sum(y), as Stan's autodiff runs it
//// on a column of vars: exp's partial is x itself (stan/math/rev/fun/exp.hpp); the Jacobian term y has partial 1
//// (stan/math/rev/fun/sum.hpp). Run by functions/elementwise_constrain_run_by_chunks.hpp, as functions/corr_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_constrain_declared.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct positive_constrain_run_by_chunks {

      inline double value(const double y) const { return std::exp(y); }
      inline double partial(const double y,
                            const double x) const {

            (void)y;
            return x;

      }
      inline double jacobian(const double y) const { return y; }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 1.0;

      }
      template <bool Jacobian>
      inline void forward_chunk(const double* const y_ptr,
                                double* const x_vals,
                                double* const x_adjs,
                                const long n,
                                double& jacobian_sum) const {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            x_arr = y_arr.exp();
            a_arr.setZero();
            if constexpr (Jacobian) jacobian_sum += y_arr.sum();

      }
      inline void reverse_chunk(const double* const y_ptr,
                                const double* const x_vals,
                                const double* const x_adjs,
                                const double lp_adj,
                                const bool with_jacobian,
                                double* const g_out,
                                const bool overwrite,
                                const long n) const {

            (void)y_ptr;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g_out, n);
            if (with_jacobian) {
                  if (overwrite) {
                        g_arr = a_arr * x_arr + lp_adj;
                  } else {
                        g_arr += a_arr * x_arr + lp_adj;
                  }
            } else {
                  if (overwrite) {
                        g_arr = a_arr * x_arr;
                  } else {
                        g_arr += a_arr * x_arr;
                  }
            }

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> positive_constrain_by_chunks(const T& y,
                                                   stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(positive_constrain_run_by_chunks{}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
