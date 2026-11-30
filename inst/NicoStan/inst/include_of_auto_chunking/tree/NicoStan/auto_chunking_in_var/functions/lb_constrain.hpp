#pragma once
//// lb_constrain of a column of free values with one finite lower bound of numbers, chunk by chunk: Stan's own maths of
//// stan/math/rev/constraint/lb_constrain.hpp (matrix x, scalar lb, with lp): x = exp(y) + lb; lp += sum(y); its
//// reverse arena_x.adj() += ret.adj() * exp(y) + lp.adj(). Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lb_constrain_run_by_chunks {

      double lb;
      inline double value(const double y) const { return std::exp(y) + lb; }
      //// (exp(y), as stock's exp_x)
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return std::exp(y);

      }
      inline double jacobian(const double y) const { return y; }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 1.0;

      }
      //// (#3 26 Nov 08:1x: the row's four numbers from one exp(y), stock's exp_x taken once and used for x and for
      ////  the partial; without lp the Jacobian's two numbers are not made)
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const double exp_x = std::exp(y);
            x = exp_x + lb;
            partial = exp_x;
            if constexpr (Jacobian) {
                  jacobian = y;
                  jacobian_partial = 1.0;
            }

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> lb_constrain_by_chunks(const double lb,
                                             const T& y,
                                             stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(lb_constrain_run_by_chunks{lb}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
