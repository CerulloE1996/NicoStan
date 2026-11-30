#pragma once
//// ub_constrain of a column of free values with one finite upper bound of numbers, chunk by chunk: Stan's own maths of
//// stan/math/rev/constraint/ub_constrain.hpp (matrix x, scalar ub, with lp): x = ub - exp(y); lp += sum(y); its
//// reverse arena_x.adj() += ret.adj() * (-exp(y)) + lp.adj(). Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct ub_constrain_run_by_chunks {

      double ub;
      inline double value(const double y) const { return ub - std::exp(y); }
      //// (-exp(y), as stock's arena_neg_exp_x)
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return -std::exp(y);

      }
      inline double jacobian(const double y) const { return y; }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 1.0;

      }
      //// (#3 26 Nov 08:1x: the row's four numbers from one exp(y), stock's arena_neg_exp_x = -exp(x) taken once, x =
      ////  ub + neg_exp_x; without lp the Jacobian's two numbers are not made)
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const double neg_exp_x = -std::exp(y);
            x = ub + neg_exp_x;
            partial = neg_exp_x;
            if constexpr (Jacobian) {
                  jacobian = y;
                  jacobian_partial = 1.0;
            }

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> ub_constrain_by_chunks(const double ub,
                                             const T& y,
                                             stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(ub_constrain_run_by_chunks{ub}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
