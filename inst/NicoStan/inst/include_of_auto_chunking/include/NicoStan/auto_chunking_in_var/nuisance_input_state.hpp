#pragma once

#include <NicoStan/auto_chunking_in_var/connection.hpp>
#include <NicoStan/runtime/general_functions/stan_external_nuisance_values_of_the_block_owned_by_NicoStan.hpp>

#include <stdexcept>

namespace nico {
namespace chunked_var {

//// A view of unconstrained nuisance inputs; the gradient call owns their values and output adjoints.
struct nuisance_input_state final : public chunked_state {

      using block_type = stan::math::internal::nicostan_nuisance_block_t;
      using values_type = nicostan_readers_of_the_nuisance_block::values_of_the_nuisance_block_t;

      block_type* const block_;
      const int offset_;

      static Eigen::Index checked_rows(int offset,
                                       Eigen::Index rows,
                                       Eigen::Index cols) {

            const auto* block = stan::math::internal::nicostan_nuisance_block;
            if (block == nullptr || offset < 0 || rows <= 0 || cols <= 0
                || offset > block->size || rows > (block->size - offset) / cols) {
                  throw std::domain_error("nuisance input view is outside the supplied nuisance block");
            }
            return rows;

      }

      nuisance_input_state(int offset,
                           Eigen::Index rows,
                           Eigen::Index cols)
          : chunked_state(checked_rows(offset, rows, cols), cols),
            block_(stan::math::internal::nicostan_nuisance_block),
            offset_(offset) {

      }

 protected:

      values_type values() const {

            if (stan::math::internal::nicostan_nuisance_block != block_) {
                  throw std::logic_error("nuisance input view belongs to a different gradient call");
            }
            return nicostan_readers_of_the_nuisance_block::fn_values_of_the_nuisance_block(
                "nuisance input view", offset_, offset_ + static_cast<int>(rows_ * cols_) - 1);

      }

      void check_rows(Eigen::Index begin,
                      Eigen::Index n) const {

            if (begin < 0 || n < 0 || begin > rows_ || n > rows_ - begin) {
                  throw std::out_of_range("nuisance input rows are outside the view");
            }

      }

      static var node_of_value(const values_type& source,
                               int value) {

            const auto* stack = stan::math::ChainableStack::instance_;
            const auto depth = stack->nested_var_stack_sizes_.size();
            const auto& chunk = *source.chunk;
            if (!chunk.active && stack == source.block->identity_of_the_main_tape
                && depth == source.block->nested_depth_of_the_main_tape) {
                  return nicostan_readers_of_the_nuisance_block::fn_node_of_value(source, value, -1);
            }
            return stan::math::make_callback_var(source.values[value], [block = source.block, value](auto& node) {
                  auto* collection = stan::math::internal::nicostan_nuisance_derivatives_of_the_chunk;
                  if (collection != nullptr) collection->emplace_back(value, node.adj());
                  else {
                        std::lock_guard<std::mutex> lock(block->mutex_of_the_adjoints_from_other_chunks);
                        block->gradient[value] += node.adj();
                  }
            });

      }

      int index(Eigen::Index i) const {

            if (i < 0 || i >= rows_ * cols_) {
                  throw std::out_of_range("nuisance input index is outside the view");
            }
            return offset_ + static_cast<int>(i);

      }

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            check_rows(begin, n);
            if (n == 0) return;
            const auto source = values();
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index r = 0; r < n; ++r) {
                        const int value = index(begin + r + c * rows_);
                        out[r + c * n] = node_of_value(source, value);
                  }
            }

      }

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            const auto source = values();
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  for (Eigen::Index r = 0; r < n; ++r) {
                        check_rows(idx[r], 1);
                        const int value = index(idx[r] + c * rows_);
                        out[r + c * n] = node_of_value(source, value);
                  }
            }

      }

      void make_values_at(const int* idx,
                          Eigen::Index n,
                          var* out) override {

            const auto source = values();
            for (Eigen::Index i = 0; i < n; ++i) {
                  out[i] = node_of_value(source, index(idx[i]));
            }

      }

      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            check_rows(begin, n);
            if (n == 0) return;
            const auto source = values();
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  const double* first = source.values + index(begin + c * rows_);
                  std::copy(first, first + n, out + c * n);
            }

      }

      void make_numbers_at(const int* idx,
                           Eigen::Index n,
                           double* out) override {

            const auto source = values();
            for (Eigen::Index i = 0; i < n; ++i) out[i] = source.values[index(idx[i])];

      }

};

inline var_vector nico_hold_nuisance_read(int offset,
                                         Eigen::Index rows) {

      var_vector held;
      if (rows == 0) return held;
      storage_of(held).nico_defer(new nuisance_input_state(offset, rows, 1), rows);
      return held;

}

inline var_row_vector nico_hold_nuisance_row_read(int offset,
                                                 Eigen::Index cols) {

      var_row_vector held;
      if (cols == 0) return held;
      storage_of(held).nico_defer(new nuisance_input_state(offset, cols, 1), cols);
      return held;

}

inline var_matrix nico_hold_nuisance_matrix_read(int offset,
                                                Eigen::Index rows,
                                                Eigen::Index cols) {

      if (rows < 0 || cols < 0) {
            throw std::domain_error("nuisance input matrix dimensions must be nonnegative");
      }
      var_matrix held;
      if (rows == 0 || cols == 0) {
            held.resize(rows, cols);
            return held;
      }
      storage_of(held).nico_defer(new nuisance_input_state(offset, rows, cols), rows, cols);
      return held;

}

}  // namespace chunked_var
}  // namespace nico
