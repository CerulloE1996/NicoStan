#pragma once
//// log1m_inv_logit of a column of vars, chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/log1m_inv_logit.hpp (value log1m_inv_logit(u); its reverse u.adj() += vi.adj() * -inv_logit(u),
//// so the partial is -inv_logit(u)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log1m_inv_logit_run_by_chunks {

      static inline double value(const double x) { return stan::math::log1m_inv_logit(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -stan::math::inv_logit(x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
