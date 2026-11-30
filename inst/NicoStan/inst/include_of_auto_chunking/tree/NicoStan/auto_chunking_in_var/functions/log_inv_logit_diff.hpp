#pragma once
//// log_inv_logit_diff of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's
//// own scalar maths of stan/math/rev/fun/log_inv_logit_diff.hpp (value log_inv_logit_diff(a, b) of
//// stan/math/prim/fun/log_inv_logit_diff.hpp; its reverse a.adj() -= vi.adj() * (inv(expm1(b - a)) + inv_logit(a)),
//// b.adj() -= vi.adj() * (inv(expm1(a - b)) + inv_logit(b)), the same in its vv, vd and dv forms), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log_inv_logit_diff.hpp>

namespace nico {
namespace chunked_functions {

struct log_inv_logit_diff_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_inv_logit_diff(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -(stan::math::inv(stan::math::expm1(b - a)) + stan::math::inv_logit(a));

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -(stan::math::inv(stan::math::expm1(a - b)) + stan::math::inv_logit(b));

      }

};

}  // namespace chunked_functions
}  // namespace nico
