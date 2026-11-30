#pragma once
//// log1m_exp of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/log1m_exp.hpp (value
//// log1m_exp(x); its reverse x.adj() -= vi.adj() / expm1(-x), so the partial is -1 / expm1(-x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct log1m_exp_run_by_chunks {

      static inline double value(const double x) { return stan::math::log1m_exp(x); }
      //// (cut EW3: stock rev/fun/log1m_exp.hpp's own line, x.adj() -= vi.adj() / expm1(-x.val()), added as its negation)
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return -(adj / std::expm1(-x));

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -1.0 / std::expm1(-x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
