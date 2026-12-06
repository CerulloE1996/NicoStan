#pragma once
//// offset_multiplier_constrain of a column of free values with one offset and one multiplier, both numbers, chunk by
//// chunk: Stan's own maths of stan/math/prim/constraint/offset_multiplier_constrain.hpp: x = fma(multiplier, y, offset);
//// with lp, lp += multiply_log(N, multiplier), N log(multiplier), here log(multiplier) added once per row (a number:
//// no gradient). The partial of x in y is the multiplier. Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct offset_multiplier_constrain_run_by_chunks {

      double offset;
      double multiplier;
      double log_multiplier;
      inline double value(const double y) const { return std::fma(multiplier, y, offset); }
      inline double partial(const double y,
                            const double x) const {

            (void)y;
            (void)x;
            return multiplier;

      }
      //// (no Jacobian per row: stock adds multiply_log(N, multiplier) to lp as one number, below)
      inline double jacobian(const double y) const {

            (void)y;
            return 0.0;

      }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 0.0;

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> offset_multiplier_constrain_by_chunks(const double offset,
                                                            const double multiplier,
                                                            const T& y,
                                                            stan::math::var* lp) {

      //// (stock's lp += multiply_log(N, multiplier): N log(multiplier), one number, no gradient)
      if constexpr (Jacobian) {
            *lp += stan::math::multiply_log(static_cast<double>(y.size()), multiplier);
      }
      //// (no Jacobian per row, so the elementwise run takes Jacobian = false: no store of N zero partials and no lp
      ////  node of value 0; agent 012, 25 Nov, was <Jacobian>)
      return elementwise_constrain_by_chunks<false>(
          offset_multiplier_constrain_run_by_chunks{offset, multiplier, std::log(multiplier)}, y, lp);

}

//// (node for offset_multiplier_constrain when offset and/or multiplier is a scalar parameter: y_values saved in the
////  evaluation store when sigma holds a parameter so chain() never reads a stale replayed chunk buffer)
template <bool OffsetHasVars, bool MultiplierHasVars>
class node_of_offset_multiplier_constrain_with_var_scalars final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* y_values_;
      const double* x_adjoints_;
      const double sigma_val_;
      stan::math::vari* mu_node_;
      stan::math::vari* sigma_node_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_offset_multiplier_constrain_with_var_scalars(const operand_run_by_chunks& y,
                                                           const double* y_values,
                                                           const double* x_adjoints,
                                                           const double sigma_val,
                                                           stan::math::vari* mu_node,
                                                           stan::math::vari* sigma_node,
                                                           const long rows,
                                                           const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            y_(y),
            y_values_(y_values),
            x_adjoints_(x_adjoints),
            sigma_val_(sigma_val),
            mu_node_(mu_node),
            sigma_node_(sigma_node),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const stan::math::var* const y_vars = (y_.is_a_column && y_.vars != nullptr && y_.stride == 1
                                                   && y_.of_operand == nullptr && y_.replayed_operation < 0
                                                   && !y_.reads_the_block) ? y_.vars : nullptr;
            const bool into_the_block = y_.is_a_column && y_.reads_the_block && y_.stride == 1
                                        && y_.of_operand == nullptr && y_.replayed_operation < 0;
            stan::math::internal::nicostan_nuisance_block_t* const block =
                  into_the_block ? stan::math::internal::nicostan_nuisance_block_of_this_chain() : nullptr;
            double mu_adj_sum = 0.0;
            double sigma_adj_sum = 0.0;
            for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  if (into_the_block) {
                        double* const g = y_.block_gradient + s;
                        if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, g, e - s)) {
                              for (long i = s; i < e; i++) g[i - s] = x_adjoints_[i] * sigma_val_;
                        } else {
                              for (long i = s; i < e; i++) g[i - s] += x_adjoints_[i] * sigma_val_;
                        }
                  } else if (y_vars != nullptr) {
                        for (long i = s; i < e; i++) y_vars[i].vi_->adj_ += x_adjoints_[i] * sigma_val_;
                  } else {
                        for (long i = s; i < e; i++) y_.add_to_the_adjoint(i, x_adjoints_[i] * sigma_val_);
                  }
                  if constexpr (OffsetHasVars) {
                        for (long i = s; i < e; i++) mu_adj_sum += x_adjoints_[i];
                  }
                  if constexpr (MultiplierHasVars) {
                        for (long i = s; i < e; i++) sigma_adj_sum += x_adjoints_[i] * y_values_[i];
                  }
            }
            if (into_the_block) y_.gradient_zeroed_where_first_written = true;
            if constexpr (OffsetHasVars) {
                  if (mu_node_ != nullptr) mu_node_->adj_ += mu_adj_sum;
            }
            if constexpr (MultiplierHasVars) {
                  if (sigma_node_ != nullptr) sigma_node_->adj_ += sigma_adj_sum;
            }

      }

};

template <bool Jacobian, typename M, typename S, typename T>
auto offset_multiplier_constrain_with_var_scalars_by_chunks(const M& offset,
                                                            const S& multiplier,
                                                            const T& y,
                                                            stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool mu_has_vars = !stan::is_constant_all<M>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<S>::value;
      const long R = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 24);
      const double mu_val = stan::math::value_of(offset);
      const double sigma_val = stan::math::value_of(multiplier);
      if constexpr (Jacobian) {
            *lp += stan::math::multiply_log(static_cast<double>(R), multiplier);
      }
      operand_run_by_chunks y_o = operand_of(y, R, 1);
      double* const x_values = ac::numbers_of_the_evaluation(R);
      double* const x_adjoints = ac::numbers_of_the_evaluation(R);
      double* const y_values = sigma_has_vars ? ac::numbers_of_the_evaluation(R) : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(y_o, y, s, n);
            const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, n);
            for (long i = s; i < e; i++) {
                  const double v = y_of_the_chunk[i - s];
                  x_values[i] = std::fma(sigma_val, v, mu_val);
                  x_adjoints[i] = 0.0;
                  if constexpr (sigma_has_vars) y_values[i] = v;
            }
      }
      stan::math::vari* mu_node = nullptr;
      if constexpr (mu_has_vars) mu_node = offset.vi_;
      stan::math::vari* sigma_node = nullptr;
      if constexpr (sigma_has_vars) sigma_node = multiplier.vi_;
      (void)(new node_of_offset_multiplier_constrain_with_var_scalars<mu_has_vars, sigma_has_vars>(y_o,
                                                                                                   y_values,
                                                                                                   x_adjoints,
                                                                                                   sigma_val,
                                                                                                   mu_node,
                                                                                                   sigma_node,
                                                                                                   R,
                                                                                                   rows_of_a_chunk));
      std::decay_t<T> x;
      if constexpr (std::is_same<std::decay_t<T>, ac::var_matrix>::value) {
            hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, static_cast<long>(y.rows()),
                                                            static_cast<long>(y.cols()));
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            reinterpret_cast<Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, R, 1),
                                                                                                              R);
      } else {
            ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, R, 1), R);
      }
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
