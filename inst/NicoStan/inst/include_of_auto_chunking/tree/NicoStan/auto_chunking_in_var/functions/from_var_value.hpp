#pragma once
//// from_var_value of a var_value column vector or matrix a, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/rev/fun/from_var_value.hpp (the result's values
//// are a's values; its reverse adds the result's adjoints into a's adjoints), run on each chunk of the calculator's
//// chunks (chunk_size_of). The result's values and adjoints sit in the store of the evaluation made once
//// (numbers_of_the_evaluation); the result holds no rows of its own: a handle the engine holds over them
//// (hold_an_arena_column_with_adjoints, hold_a_matrix_over_two_stores_of_the_evaluation), no var per element. One
//// node, made before the result is returned (so its reverse runs after every reader of the result).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

class node_of_from_var_value_run_by_chunks final : public stan::math::vari {

public:
      double* adjoints_of_a_;
      const double* adjoints_of_the_result_;
      const long n_;
      const long rows_of_a_chunk_;

      node_of_from_var_value_run_by_chunks(double* adjoints_of_a,
                                           const double* adjoints_of_the_result,
                                           const long n,
                                           const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            adjoints_of_a_(adjoints_of_a),
            adjoints_of_the_result_(adjoints_of_the_result),
            n_(n),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            for (long s = 0; s < n_; s += rows_of_a_chunk_) {
                  const long len = std::min(n_ - s, rows_of_a_chunk_);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(adjoints_of_a_ + s, len)
                      += Eigen::Map<const Eigen::Array<double, -1, 1>>(adjoints_of_the_result_ + s, len);
            }

      }

};

template <typename T>
inline bool from_var_value_runs_by_chunks(const T& a) {

      if constexpr (from_var_value_has_a_chunked_route<T>::value) {
            const long n = static_cast<long>(a.size());
            return n > 0 && runs_by_chunks(n);
      } else {
            return false;
      }

}

template <typename T>
inline result_of_from_var_value_t<T> from_var_value_by_chunks(const T& a) {

      namespace ac = ::nico::auto_chunking;
      using result_t = result_of_from_var_value_t<T>;
      static_assert(from_var_value_has_a_chunked_route<T>::value, "a column vector or a matrix");
      const long n = static_cast<long>(a.size());
      //// (the bytes of one element from the engine's own bytes_of_a_row_of, operands_of_a_function_run_by_chunks.hpp:713,
      ////  never a literal of this file's own)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, bytes_of_a_row_of<T>());
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      const double* const values_of_a = a.val().data();
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long len = std::min(n - s, rows_of_a_chunk);
            Eigen::Map<Eigen::Array<double, -1, 1>>(values + s, len)
                = Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_a + s, len);
            Eigen::Map<Eigen::Array<double, -1, 1>>(adjoints + s, len).setZero();
      }
      (void)(new node_of_from_var_value_run_by_chunks(a.vi_->adj_.data(), adjoints, n, rows_of_a_chunk));
      //// (the result holds no rows of its own: a handle onto the engine's operations over the two stores)
      result_t result;
      if constexpr (std::is_same<result_t, ac::var_vector>::value) {
            ac::storage_of(result).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
      } else if constexpr (result_t::RowsAtCompileTime == 1) {
            //// (a row vector: the engine's transpose of the column held over the same two stores, as the engine's own
            ////  routes give row results, rev/fun/elt_multiply.hpp)
            ac::var_vector column;
            ac::storage_of(column).nico_hold(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            result = stan::math::transpose(column);
      } else {
            hold_a_matrix_over_two_stores_of_the_evaluation(result, values, adjoints, static_cast<long>(a.rows()),
                                                            static_cast<long>(a.cols()));
      }
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
