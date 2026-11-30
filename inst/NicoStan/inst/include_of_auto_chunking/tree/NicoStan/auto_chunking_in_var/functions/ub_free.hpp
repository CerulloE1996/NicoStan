#pragma once
//// ub_free of a column of vars y with a number ub, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/constraint/ub_free.hpp, x = log(ub - y)
//// (stock's eval(log(subtract(ub, y)))), as Stan's autodiff runs it on a column of vars: subtract's partial of y is -1
//// (stan/math/rev/fun/subtract.hpp), log's partial 1 / u (stan/math/rev/fun/log.hpp), so x_i's partial is
//// -1 / (ub - y_i); and, when ub is infinite, stock's identity_free(y, ub) (stan/math/prim/constraint/identity_free.hpp),
//// x = y with partial 1. No Jacobian term (a free transform). Run by functions/elementwise_constrain_run_by_chunks.hpp
//// with Jacobian false, as functions/corr_constrain.hpp is. Stock's check_less_or_equal of y against ub is read row
//// by row inside the chunk; stock's own check call on the whole operands runs only when a row failed (it throws).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/identity_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ub_free_declared.hpp>
#include <stan/math/prim/err/check_less_or_equal.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct ub_free_run_by_chunks {

      const double ub;
      //// (a row with y > ub, or a NaN, as stock's check_less_or_equal reads it)
      mutable bool a_row_failed_the_check = false;

      inline double value(const double y) const {

            if (!(y <= ub)) a_row_failed_the_check = true;
            return std::log(ub - y);

      }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return -1.0 * (1.0 / (ub - y));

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
stan::plain_type_t<T> ub_free_by_chunks(const T& y,
                                        const double ub) {

      //// (stock: value_of_rec(ub) == INFTY gives identity_free(y, ub))
      if (ub == stan::math::INFTY) {
            //// (stock's identity_free: x = y, partial 1, the functor of functions/identity_constrain.hpp)
            return elementwise_constrain_by_chunks<false>(identity_constrain_run_by_chunks{}, y, nullptr);
      }
      const ub_free_run_by_chunks of{ub};
      stan::plain_type_t<T> x = elementwise_constrain_by_chunks<false>(of, y, nullptr);
      if (of.a_row_failed_the_check) {
            stan::math::check_less_or_equal("ub_free", "Upper bounded variable", stan::math::value_of(y), ub);
      }
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
