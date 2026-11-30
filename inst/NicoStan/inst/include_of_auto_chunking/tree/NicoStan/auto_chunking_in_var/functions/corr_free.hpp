#pragma once
//// corr_free of a column of correlations y, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/constraint/corr_free.hpp (lines 27-31:
//// check_bounded("lub_free", "Correlation variable", y, -1.0, 1.0), then atanh(y)), as Stan's autodiff runs it on a
//// column of vars: atanh's partial 1 / (1 - y y) (stan/math/rev/fun/atanh.hpp). No Jacobian term (a free transform).
//// Run by functions/elementwise_constrain_run_by_chunks.hpp with Jacobian false, as functions/corr_constrain.hpp is:
//// its one node, x's values and adjoints and each row's partial in the store of the evaluation made once. Stan's
//// bound check is taken on each chunk's rows as they are read (a nan fails it, as Stan's check does); only when a row
//// fails, Stan's own check_bounded on the whole operand throws Stan's own message.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_free_declared.hpp>
#include <stan/math/prim/err/check_bounded.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct corr_free_run_by_chunks {

      //// (Stan's check, row by row as each chunk is read: y in [-1, 1]; false once a row fails)
      mutable bool every_row_checks = true;
      inline double value(const double y) const {

            if (!(y >= -1.0 && y <= 1.0)) every_row_checks = false;
            return std::atanh(y);

      }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return 1.0 / (1.0 - y * y);

      }

};

template <typename T>
stan::plain_type_t<T> corr_free_by_chunks(const T& y) {

      const corr_free_run_by_chunks of{};
      stan::plain_type_t<T> x = elementwise_constrain_by_chunks<false>(of, y, nullptr);
      if (!of.every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operand throws Stan's own message)
            stan::math::check_bounded("lub_free", "Correlation variable", y, -1.0, 1.0);
      }
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
