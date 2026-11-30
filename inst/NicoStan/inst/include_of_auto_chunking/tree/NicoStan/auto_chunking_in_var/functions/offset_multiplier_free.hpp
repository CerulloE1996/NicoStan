#pragma once
//// offset_multiplier_free of a column of values y with one offset and one multiplier, both numbers, chunk by chunk:
//// Stan's own maths of stan/math/prim/constraint/offset_multiplier_free.hpp, x = divide(subtract(y, mu), sigma), as
//// Stan's autodiff runs it on a column of vars: subtract's partial in y is 1 and divide's is 1 / sigma
//// (stan/math/rev/fun/subtract.hpp, divide.hpp). Stock's check_finite / check_positive_finite run before the call.
//// No Jacobian. Run by functions/elementwise_constrain_run_by_chunks.hpp, as functions/corr_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/offset_multiplier_free_declared.hpp>

namespace nico {
namespace chunked_functions {

struct offset_multiplier_free_run_by_chunks {

      double offset;
      double multiplier;
      inline double value(const double y) const { return (y - offset) / multiplier; }
      inline double partial(const double y,
                            const double x) const {

            (void)y;
            (void)x;
            return 1.0 / multiplier;

      }
      inline double jacobian(const double y) const {

            (void)y;
            return 0.0;

      }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 0.0;

      }

};

template <typename T>
stan::plain_type_t<T> offset_multiplier_free_by_chunks(const double offset,
                                                       const double multiplier,
                                                       const T& y) {

      return elementwise_constrain_by_chunks<false>(offset_multiplier_free_run_by_chunks{offset, multiplier}, y,
                                                    nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
