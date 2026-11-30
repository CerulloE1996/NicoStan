#pragma once
//// identity_constrain of a column of vars y, chunk by chunk: Stan's own maths of
//// stan/math/prim/constraint/identity_constrain.hpp, x = y (promote_scalar_t of y's own scalar type), no Jacobian
//// term; its partial is 1, so the reverse adds x's adjoint into y's, chunk by chunk. Run by
//// functions/elementwise_constrain_run_by_chunks.hpp, as functions/corr_constrain.hpp is: x is held over the two
//// stores of the evaluation made once, never the whole-size copy of y that stock's promote_scalar_t<...>(x) makes
//// during sampling (stan/math/prim/constraint/identity_constrain.hpp:24)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/identity_constrain_declared.hpp>

namespace nico {
namespace chunked_functions {

struct identity_constrain_run_by_chunks {

      inline double value(const double y) const { return y; }
      inline double partial(const double y,
                            const double x) const {

            (void)y;
            (void)x;
            return 1.0;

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
stan::plain_type_t<T> identity_constrain_by_chunks(const T& y) {

      return elementwise_constrain_by_chunks<false>(identity_constrain_run_by_chunks{}, y, nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
