#pragma once
//// elt_divide of var_value matrices (and of a number or a var over a var_value matrix), chunk by chunk, on the
//// elementwise route of var_value matrices (functions/elementwise_of_var_value_matrices.hpp): Stan's own maths of
//// stan/math/rev/fun/elt_divide.hpp (value m1 / m2 elementwise; its reverse m1.adj += ret.adj / m2,
//// m2.adj -= ret.val * ret.adj / m2, so the partials are 1 / m2 and -ret.val / m2; for s / m, s.adj += sum(ret.adj / m)
//// and m.adj -= ret.val * ret.adj / m, the same two partials)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_of_var_value_matrices.hpp>

namespace nico {
namespace chunked_functions {

//// (cut ED2, dba69e16's note: stock's own reverse of the divide, its rev/fun file :41-43 and :85-87, chunk by chunk:
////  m2's values read where they are (a var_value's val_, one block on the arena until recover_memory, as EM2 reads it;
////  or a number) and the result's values from the store of the evaluation, so no partial is stored one an element)
class node_of_an_elt_divide_run_by_chunks final : public stan::math::vari {

public:
      //// (cut ED3: the two operand records in the store of the evaluation made once, as NE1 does for the elementwise
      ////  node (elementwise_of_var_value_matrices.hpp) and node_of_a_function_run_by_chunks for its K; held by value
      ////  they made the node about 62 numbers, a request to Stan's arena that the container rule stops during sampling)
      operand_run_by_chunks* operands_ = nullptr;
      const double* values_of_b_;
      const double* values_of_the_result_;
      const double* adjoints_of_the_result_;
      const long elements_;
      const long rows_of_a_chunk_;

      node_of_an_elt_divide_run_by_chunks(const operand_run_by_chunks& a,
                                          const operand_run_by_chunks& b,
                                          const double* values_of_b,
                                          const double* values_of_the_result,
                                          const double* adjoints_of_the_result,
                                          const long elements,
                                          const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            values_of_b_(values_of_b),
            values_of_the_result_(values_of_the_result),
            adjoints_of_the_result_(adjoints_of_the_result),
            elements_(elements),
            rows_of_a_chunk_(rows_of_a_chunk) {

            static_assert(alignof(operand_run_by_chunks) <= alignof(double),
                          "an operand record fits the alignment of the numbers of the store");
            static_assert(std::is_trivially_destructible<operand_run_by_chunks>::value,
                          "an operand record in the store needs no destructor");
            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(2 * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            ::new (static_cast<void*>(operands_)) operand_run_by_chunks(a);
            ::new (static_cast<void*>(operands_ + 1)) operand_run_by_chunks(b);

      }

      void chain() final {

            operand_run_by_chunks& a_ = operands_[0];
            operand_run_by_chunks& b_ = operands_[1];
            double sum_of_a = 0.0;
            double sum_of_b = 0.0;
            double* const a_adds
                = (a_.has_vars && a_.is_a_column && a_.of_operand == nullptr && a_.replayed_operation < 0
                   && a_.reads_the_block && a_.stride == 1 && a_.rows_of_the_read == 0)
                      ? a_.block_gradient
                      : static_cast<double*>(nullptr);
            double* const b_adds
                = (b_.has_vars && b_.is_a_column && b_.of_operand == nullptr && b_.replayed_operation < 0
                   && b_.reads_the_block && b_.stride == 1 && b_.rows_of_the_read == 0)
                      ? b_.block_gradient
                      : static_cast<double*>(nullptr);
            for (long s = 0; s < elements_; s += rows_of_a_chunk_) {
                  const long e = std::min(elements_, s + rows_of_a_chunk_);
                  const long len = e - s;
                  if (len <= 0) continue;
                  if (a_.has_vars && a_.is_a_column && b_.has_vars && b_.is_a_column && a_adds != nullptr
                      && b_adds != nullptr && values_of_b_ != nullptr) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> b_val(values_of_b_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_val(values_of_the_result_ + s, len);
                        Eigen::Map<Eigen::Array<double, -1, 1>>(a_adds + s, len) += res_adj / b_val;
                        Eigen::Map<Eigen::Array<double, -1, 1>>(b_adds + s, len) -= res_val * (res_adj / b_val);
                        continue;
                  }
                  if (a_.has_vars && a_.is_a_column && b_.has_vars && b_.is_a_column == false && a_adds != nullptr
                      && values_of_b_ == nullptr) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_val(values_of_the_result_ + s, len);
                        Eigen::Map<Eigen::Array<double, -1, 1>>(a_adds + s, len) += res_adj / b_.number;
                        sum_of_b -= (res_val * (res_adj / b_.number)).sum();
                        continue;
                  }
                  if (a_.has_vars && a_.is_a_column && b_.has_vars == false && a_adds != nullptr) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result_ + s, len);
                        if (values_of_b_ != nullptr) {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(a_adds + s, len)
                                  += res_adj / Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_b_ + s, len);
                        } else {
                              Eigen::Map<Eigen::Array<double, -1, 1>>(a_adds + s, len) += res_adj / b_.number;
                        }
                        continue;
                  }
                  if (a_.has_vars && a_.is_a_column == false && b_.has_vars && b_.is_a_column && b_adds != nullptr
                      && values_of_b_ != nullptr) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> b_val(values_of_b_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_val(values_of_the_result_ + s, len);
                        sum_of_a += (res_adj / b_val).sum();
                        Eigen::Map<Eigen::Array<double, -1, 1>>(b_adds + s, len) -= res_val * res_adj / b_val;
                        continue;
                  }
                  if (a_.has_vars == false && b_.has_vars && b_.is_a_column && b_adds != nullptr
                      && values_of_b_ != nullptr) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> b_val(values_of_b_ + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_val(values_of_the_result_ + s, len);
                        Eigen::Map<Eigen::Array<double, -1, 1>>(b_adds + s, len) -= res_val * res_adj / b_val;
                        continue;
                  }
                  for (long i = s; i < e; i += 1L) {
                        const double b_i = values_of_b_ != nullptr ? values_of_b_[i] : b_.number;
                        if (a_.has_vars && a_.is_a_column && b_.has_vars) {
                              const double ret_div = adjoints_of_the_result_[i] / b_i;
                              a_.add_to_the_adjoint(i, ret_div);
                              const double h = values_of_the_result_[i] * ret_div;
                              if (b_.is_a_column) {
                                    b_.add_to_the_adjoint(i, -h);
                              } else {
                                    sum_of_b -= h;
                              }
                              continue;
                        }
                        if (a_.has_vars) {
                              const double g = adjoints_of_the_result_[i] / b_i;
                              if (a_.is_a_column) {
                                    a_.add_to_the_adjoint(i, g);
                              } else {
                                    sum_of_a += g;
                              }
                        }
                        if (b_.has_vars) {
                              const double h = values_of_the_result_[i] * adjoints_of_the_result_[i] / b_i;
                              if (b_.is_a_column) {
                                    b_.add_to_the_adjoint(i, -h);
                              } else {
                                    sum_of_b -= h;
                              }
                        }
                  }
            }
            if (a_.has_vars && a_.is_a_column == false) a_.node->adj_ += sum_of_a;
            if (b_.has_vars && b_.is_a_column == false) b_.node->adj_ += sum_of_b;

      }

};

template <typename M, typename T1, typename T2>
inline stan::math::var_value<M> elt_divide_of_var_values(const T1& m1,
                                                         const T2& m2) {

      namespace ac = ::nico::auto_chunking;
      long rows = 0;
      long cols = 0;
      dimensions_of_the_first_matrix(rows, cols, m1, m2);
      const long elements = rows * cols;
      //// (the bytes of an element: each operand's, bytes_of_a_row_of (operands_of_a_function_run_by_chunks.hpp:713), and
      ////  the result's value and adjoint, 16, as elementwise_function_run_by_chunks.hpp:74)
      const long rows_of_a_chunk
          = rows_of_a_chunk_by_the_calculator(elements, bytes_of_a_row_of<T1>() + bytes_of_a_row_of<T2>() + 16);
      //// (cut ED2: m2 a var_value, a number or a var: its values are there in the reverse, so stock's reverse runs there
      ////  and neither operand keeps a partials store; a matrix of numbers for m2 keeps the stored route below, since its
      ////  data need not outlive the call)
      if constexpr (is_a_var_value_of_a_plain_matrix<std::decay_t<T2>>::value || std::is_arithmetic<std::decay_t<T2>>::value
                    || std::is_same<std::decay_t<T2>, stan::math::var_value<double>>::value) {
            operand_run_by_chunks a = operand_of_an_elementwise_operand(m1, 0);
            operand_run_by_chunks b = operand_of_an_elementwise_operand(m2, 0);
            a.partials = nullptr;
            b.partials = nullptr;
            double* const values = ac::numbers_of_the_evaluation(elements);
            double* const adjoints = ac::numbers_of_the_evaluation(elements);
            for (long s = 0; s < elements; s += rows_of_a_chunk) {
                  const long n = std::min(elements - s, rows_of_a_chunk);
                  const auto a_of_the_chunk = values_of_an_elementwise_chunk(a, m1, s, n);
                  const auto b_of_the_chunk = values_of_an_elementwise_chunk(b, m2, s, n);
                  partials_of_a_chunk(values + s, n) = a_of_the_chunk / b_of_the_chunk;
                  partials_of_a_chunk(adjoints + s, n).setZero();
            }
            stan::math::var_value<M> result = var_value_over_two_stores<M>(values, adjoints, rows, cols);
            const double* const values_of_b = b.reads_the_block ? b.block_values : nullptr;
            (void)(new node_of_an_elt_divide_run_by_chunks(a, b, values_of_b, values, adjoints, elements, rows_of_a_chunk));
            return result;
      }
      operand_run_by_chunks a = operand_of_an_elementwise_operand(m1, elements);
      operand_run_by_chunks b = operand_of_an_elementwise_operand(m2, elements);
      const operand_run_by_chunks none;
      double* const values = ac::numbers_of_the_evaluation(elements);
      double* const adjoints = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += rows_of_a_chunk) {
            const long n = std::min(elements - s, rows_of_a_chunk);
            const auto a_of_the_chunk = values_of_an_elementwise_chunk(a, m1, s, n);
            const auto b_of_the_chunk = values_of_an_elementwise_chunk(b, m2, s, n);
            partials_of_a_chunk(values + s, n) = a_of_the_chunk / b_of_the_chunk;
            partials_of_a_chunk(adjoints + s, n).setZero();
            const array_of_a_chunk value_of_the_chunk(values + s, n);
            store_the_partials_of_the_chunk(a, s, n, 1.0 / b_of_the_chunk);
            store_the_partials_of_the_chunk(b, s, n, -value_of_the_chunk / b_of_the_chunk);
      }
      stan::math::var_value<M> result = var_value_over_two_stores<M>(values, adjoints, rows, cols);
      (void)(new node_of_an_elementwise_result_run_by_chunks(a, b, none, adjoints, elements, rows_of_a_chunk));
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
