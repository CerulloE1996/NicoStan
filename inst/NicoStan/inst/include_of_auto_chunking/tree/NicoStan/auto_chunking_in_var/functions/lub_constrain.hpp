#pragma once
//// lub_constrain of a column of free values with finite lower and upper bounds of numbers, chunk by chunk: Stan's own
//// maths of stan/math/rev/constraint/lub_constrain.hpp (matrix x, scalar lb and ub, with lp): diff = ub - lb,
//// inv_logit_x = inv_logit(y), x = diff * inv_logit_x + lb; lp += log(diff) + (neg_abs_x - 2 log1p_exp(neg_abs_x)),
//// neg_abs_x = -|y|; its reverse arena_x.adj() += ret.adj() * diff * inv_logit_x * (1 - inv_logit_x)
//// + lp.adj() * (1 - 2 inv_logit_x). Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (#3 26 Nov 08:1x: log_diff = log(ub - lb), taken once where the bounds are set, as stock takes log(diff) once a
////  call (:291); row<Jacobian>() makes the row's four numbers from one inv_logit_x, as stock does (:287-293), so
////  inv_logit is taken once a row, not three times, and log(diff) never a row; the four calls stay for any caller)
struct lub_constrain_run_by_chunks {

      double lb;
      double ub;
      double log_diff;
      inline double value(const double y) const { return (ub - lb) * stan::math::inv_logit(y) + lb; }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            const double inv_logit_x = stan::math::inv_logit(y);
            return (ub - lb) * inv_logit_x * (1.0 - inv_logit_x);

      }
      inline double jacobian(const double y) const {

            const double neg_abs_x = -std::abs(y);
            return log_diff + (neg_abs_x - (2.0 * stan::math::log1p_exp(neg_abs_x)));

      }
      inline double jacobian_partial(const double y) const { return 1.0 - 2.0 * stan::math::inv_logit(y); }
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const double diff = ub - lb;
            const double inv_logit_x = stan::math::inv_logit(y);
            x = diff * inv_logit_x + lb;
            partial = diff * inv_logit_x * (1.0 - inv_logit_x);
            if constexpr (Jacobian) {
                  const double neg_abs_x = -std::abs(y);
                  jacobian = log_diff + (neg_abs_x - (2.0 * stan::math::log1p_exp(neg_abs_x)));
                  jacobian_partial = 1.0 - 2.0 * inv_logit_x;
            }

      }

};

//// (#3 26 Nov 07:4x: the same maths with one lower and one upper bound per row, as Stan's matrix-bounds overloads
////  with no bound infinite (rev/constraint/lub_constrain.hpp 600-612 and 693-706: diff = ub_val - lb_val per row,
////  x = diff * inv_logit_x + lb_val, lp += log(diff) + (neg_abs_x - 2 log1p_exp(neg_abs_x)), the partial of x and of
////  lp as above). The bounds are numbers, so no adjoint goes to them. at(i) gives row i's two bounds to the scalar
////  maths above, so the row's maths are the one struct's; lb and ub are read where they are (lb.coeff(i)), so an
////  expression such as y - 1 is never made into a vector. It lives only while elementwise_constrain_by_chunks runs:
////  the node it makes keeps only the partials, never the bounds. 08:1x: row i's log(diff_i) taken once in at(i), as
////  stock's matrix-bounds overload takes log(diff) once an element.)
template <typename L, typename U>
struct lub_constrain_with_bounds_by_rows_run_by_chunks {

      const L& lb;
      const U& ub;
      inline lub_constrain_run_by_chunks at(const long i) const {

            const double lb_i = static_cast<double>(lb.coeff(i));
            const double ub_i = static_cast<double>(ub.coeff(i));
            return lub_constrain_run_by_chunks{lb_i, ub_i, std::log(ub_i - lb_i)};

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> lub_constrain_by_chunks(const double lb,
                                              const double ub,
                                              const T& y,
                                              stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(lub_constrain_run_by_chunks{lb, ub, std::log(ub - lb)}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
