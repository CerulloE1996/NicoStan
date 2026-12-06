#pragma once
//// log1m_inv_logit of a column of vars, chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/log1m_inv_logit.hpp (value log1m_inv_logit(u); its reverse u.adj() += vi.adj() * -inv_logit(u),
//// so the partial is -inv_logit(u)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log1m_inv_logit_run_by_chunks {

      static inline double value(const double x) { return stan::math::log1m_inv_logit(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -stan::math::inv_logit(x);

      }
      static inline void value_chunk(const double* const x,
                                     double* const out,
                                     const long n) {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> out_arr(out, n);
            out_arr = (x_arr > 0.0).select(-x_arr, 0.0) - (-x_arr.abs()).exp().log1p();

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
            if (assigned) {
                  g_arr = -a_arr / (1.0 + (-x_arr).exp());
            } else {
                  g_arr += -a_arr / (1.0 + (-x_arr).exp());
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
