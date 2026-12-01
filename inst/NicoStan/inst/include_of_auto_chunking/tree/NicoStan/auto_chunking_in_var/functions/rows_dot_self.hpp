#pragma once
//// rows_dot_self of a var_value matrix chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/rev/fun/rows_dot_self.hpp, the mirror of functions/columns_dot_self.hpp. The forward:
//// element i of the result is the sum over j of x(i, j)^2 (Stan's x.val().rowwise().squaredNorm()); the reverse:
//// x.adj(i, j) += x(i, j) * 2 g(i) (Stan's (2 * res.adj()).asDiagonal() * x.val()). The result (one number a row) and
//// its adjoints sit in the store of the evaluation made once; the elements are cut by the calculator in column-major
//// order; one node.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

class node_of_rows_dot_self_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks x_;
      const double* result_adjoints_;
      const long elements_of_a_chunk_;

      node_of_rows_dot_self_run_by_chunks(const matrix_operand_run_by_chunks& x,
                                          const double* result_adjoints,
                                          const long elements_of_a_chunk)
          : stan::math::vari(0.0), x_(x), result_adjoints_(result_adjoints), elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            const long R = x_.rows;
            const long elements = x_.rows * x_.cols;
            //// (the row of k stepped with k, as columns_dot_self's DIV6)
            long row_of_k = 0;
            for (long s = 0; s < elements; s += elements_of_a_chunk_) {
                  const long e = std::min(elements, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        x_.add_to_the_adjoint(k, x_.value(k) * (2 * result_adjoints_[row_of_k]));
                        if (++row_of_k == R) row_of_k = 0;
                  }
            }

      }

};

//// (cut RDS2: the result's type itself, a var_value as before or a plain column of vars held over the same two stores)
template <typename Result, typename T>
Result rows_dot_self_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(x.rows());
      const long C = static_cast<long>(x.cols());
      const long elements = R * C;
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T>());
      matrix_operand_run_by_chunks x_o = matrix_operand_of(x);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long i = 0; i < R; i++) {
            result_values[i] = 0.0;
            result_adjoints[i] = 0.0;
      }
      long row_of_k = 0;
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(x_o, x, s, n);
            for (long k = s; k < s + n; k++) {
                  result_values[row_of_k] += x_o.value(k) * x_o.value(k);
                  if (++row_of_k == R) row_of_k = 0;
            }
      }
      (void)(new node_of_rows_dot_self_run_by_chunks(x_o, result_adjoints, elements_of_a_chunk));
      if constexpr (stan::is_var_matrix<Result>::value) {
            const Eigen::Map<typename Result::value_type> values_of_the_result(result_values, R, 1);
            const Eigen::Map<typename Result::value_type> adjoints_of_the_result(result_adjoints, R, 1);
            return Result(new stan::math::vari_value<typename Result::value_type>(values_of_the_result,
                                                                                 adjoints_of_the_result));
      } else {
            Result result;
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1), R);
            return result;
      }

}

}  // namespace chunked_functions
}  // namespace nico
