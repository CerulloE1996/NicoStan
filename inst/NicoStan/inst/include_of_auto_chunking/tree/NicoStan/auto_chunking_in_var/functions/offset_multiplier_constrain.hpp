#pragma once
//// offset_multiplier_constrain of a column of free values with one offset and one multiplier, both numbers, chunk by
//// chunk: Stan's own maths of stan/math/prim/constraint/offset_multiplier_constrain.hpp: x = fma(multiplier, y, offset);
//// with lp, lp += multiply_log(N, multiplier), N log(multiplier), here log(multiplier) added once per row (a number:
//// no gradient). The partial of x in y is the multiplier. Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct offset_multiplier_constrain_run_by_chunks {

      double offset;
      double multiplier;
      double log_multiplier;
      inline double value(const double y) const { return std::fma(multiplier, y, offset); }
      inline double partial(const double y,
                            const double x) const {

            (void)y;
            (void)x;
            return multiplier;

      }
      //// (no Jacobian per row: stock adds multiply_log(N, multiplier) to lp as one number, below)
      inline double jacobian(const double y) const {

            (void)y;
            return 0.0;

      }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 0.0;

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> offset_multiplier_constrain_by_chunks(const double offset,
                                                            const double multiplier,
                                                            const T& y,
                                                            stan::math::var* lp) {

      //// (stock's lp += multiply_log(N, multiplier): N log(multiplier), one number, no gradient)
      if constexpr (Jacobian) {
            *lp += stan::math::multiply_log(static_cast<double>(y.size()), multiplier);
      }
      //// (no Jacobian per row, so the elementwise run takes Jacobian = false: no store of N zero partials and no lp
      ////  node of value 0; agent 012, 25 Nov, was <Jacobian>)
      return elementwise_constrain_by_chunks<false>(
          offset_multiplier_constrain_run_by_chunks{offset, multiplier, std::log(multiplier)}, y, lp);

}

}  // namespace chunked_functions
}  // namespace nico
