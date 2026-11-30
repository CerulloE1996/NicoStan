#pragma once
//// positive_free of a column of positive values y, chunk by chunk: Stan's own maths of
//// stan/math/prim/constraint/positive_free.hpp, check_positive then x = log(y), as Stan's autodiff runs log on a
//// column of vars: the partial 1 / y (stan/math/rev/fun/log.hpp). Stock's check_positive("positive_free",
//// "Positive variable", ...) runs on each row as the chunk is read. No Jacobian. Run by
//// functions/elementwise_constrain_run_by_chunks.hpp, as functions/corr_constrain.hpp is
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/positive_free_declared.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct positive_free_run_by_chunks {

      inline double value(const double y) const {

            stan::math::check_positive("positive_free", "Positive variable", y);
            return std::log(y);

      }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return 1.0 / y;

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
stan::plain_type_t<T> positive_free_by_chunks(const T& y) {

      return elementwise_constrain_by_chunks<false>(positive_free_run_by_chunks{}, y, nullptr);

}

}  // namespace chunked_functions
}  // namespace nico
