#pragma once
//// fill of a var_value matrix x with y, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/fill.hpp (keep x's values, set every
//// value to y; its reverse puts the values back, adds the sum of x's adjoints into y when y is a var, and sets x's
//// adjoints to 0), run on each chunk of the calculator's chunks (chunk_size_of). x's old values sit in the store of the
//// evaluation made once (numbers_of_the_evaluation), never an arena copy of N values.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

template <typename VarMat, typename S>
inline void fill_by_chunks(VarMat& x,
                           const S& y) {

      namespace ac = ::nico::auto_chunking;
      const long n = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, bytes_of_a_row_of<VarMat>());
      double* const old_values = ac::numbers_of_the_evaluation(n);
      double* const values = x.vi_->val_.data();
      const double y_value = stan::math::value_of(y);
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(old_values + s, len)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(values + s, len);
            Eigen::Map<Eigen::Array<double, -1, 1>>(values + s, len).setConstant(y_value);
      }
      stan::math::reverse_pass_callback([x, y, old_values, n, rows_of_a_chunk]() mutable {
            double* const values_of_x = x.vi_->val_.data();
            double* const adjoints_of_x = x.vi_->adj_.data();
            double sum_of_the_adjoints = 0.0;
            for (long s = 0; s < n; s += rows_of_a_chunk) {
                  const long len = std::min(n - s, rows_of_a_chunk);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(values_of_x + s, len)
                      = Eigen::Map<const Eigen::Array<double, -1, 1>>(old_values + s, len);
                  Eigen::Map<Eigen::Array<double, -1, 1>> adjoints_of_the_chunk(adjoints_of_x + s, len);
                  if constexpr (stan::is_var<S>::value) {
                        sum_of_the_adjoints += adjoints_of_the_chunk.sum();
                  }
                  adjoints_of_the_chunk.setZero();
            }
            if constexpr (stan::is_var<S>::value) {
                  y.adj() += sum_of_the_adjoints;
            }
      });

}

}  // namespace chunked_functions
}  // namespace nico
