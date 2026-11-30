#pragma once
//// lb_free of a column of lower-bounded values y with one finite lower bound of numbers, chunk by chunk: Stan's own
//// maths of stan/math/prim/constraint/lb_free.hpp (lines 31-38): check_greater_or_equal("lb_free", "Lower bounded
//// variable", y, lb), then x = log(subtract(y, lb)), as Stan's autodiff runs it on a column of vars: subtract's
//// partial 1 (stan/math/rev/fun/subtract.hpp), log's partial 1 / u (stan/math/rev/fun/log.hpp), so 1 / (y - lb).
//// No Jacobian term (lb_free takes no lp). Run by functions/elementwise_constrain_run_by_chunks.hpp, as
//// functions/corr_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/lb_free_declared.hpp>
#include <stan/math/prim/err/check_greater_or_equal.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lb_free_run_by_chunks {

      double lb;
      inline double value(const double y) const {

            //// (stock's own check, lb_free.hpp:36, on this element of the chunk)
            stan::math::check_greater_or_equal("lb_free", "Lower bounded variable", y, lb);
            return std::log(y - lb);

      }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return 1.0 / (y - lb);

      }

};

template <typename T>
stan::plain_type_t<T> lb_free_by_chunks(const double lb,
                                        const T& y) {

      return elementwise_constrain_by_chunks<false>(lb_free_run_by_chunks{lb}, y, nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
