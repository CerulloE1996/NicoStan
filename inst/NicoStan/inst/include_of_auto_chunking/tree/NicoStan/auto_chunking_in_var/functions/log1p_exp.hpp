#pragma once
//// log1p_exp of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log1p_exp.hpp (value
//// log1p_exp(x); its reverse a.adj() += vi.adj() * inv_logit(x), so the partial is inv_logit(x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log1p_exp_run_by_chunks {

      static inline double value(const double x) { return stan::math::log1p_exp(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::inv_logit(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
