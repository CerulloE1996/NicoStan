#pragma once
//// lub_free of a column of bounded values y with finite lower and upper bounds of numbers, chunk by chunk: Stan's own
//// maths of stan/math/prim/constraint/lub_free.hpp (lines 55-61): check_bounded("lub_free", "Bounded variable", y,
//// lb, ub), then x = logit(divide(subtract(y, lb), subtract(ub, lb))), as Stan's autodiff runs it on a column of
//// vars: subtract's partial 1, divide by a number's partial 1 / (ub - lb) (stan/math/rev/fun/divide.hpp), logit's
//// partial 1 / (u - u u) (stan/math/rev/fun/logit.hpp). No Jacobian term (lub_free takes no lp). Run by
//// functions/elementwise_constrain_run_by_chunks.hpp, as functions/corr_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lub_free_declared.hpp>
#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/fun/logit.hpp>

namespace nico {
namespace chunked_functions {

struct lub_free_run_by_chunks {

      double lb;
      double ub;
      inline double value(const double y) const {

            //// (stock's own check, lub_free.hpp:57, on this element of the chunk)
            stan::math::check_bounded("lub_free", "Bounded variable", y, lb, ub);
            return stan::math::logit((y - lb) / (ub - lb));

      }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            const double u = (y - lb) / (ub - lb);
            return (1.0 / (u - u * u)) / (ub - lb);

      }

};

template <typename T>
stan::plain_type_t<T> lub_free_by_chunks(const double lb,
                                         const double ub,
                                         const T& y) {

      return elementwise_constrain_by_chunks<false>(lub_free_run_by_chunks{lb, ub}, y, nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
