#pragma once
//// ub_constrain of a column of free values with one finite upper bound of numbers, chunk by chunk: Stan's own maths of
//// stan/math/rev/constraint/ub_constrain.hpp (matrix x, scalar ub, with lp): x = ub - exp(y); lp += sum(y); its
//// reverse arena_x.adj() += ret.adj() * (-exp(y)) + lp.adj(). Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct ub_constrain_run_by_chunks {

      double ub;
      inline double value(const double y) const { return ub - std::exp(y); }
      //// (-exp(y), as stock's arena_neg_exp_x)
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            return -std::exp(y);

      }
      inline double jacobian(const double y) const { return y; }
      inline double jacobian_partial(const double y) const {

            (void)y;
            return 1.0;

      }
      //// (#3 26 Nov 08:1x: the row's four numbers from one exp(y), stock's arena_neg_exp_x = -exp(x) taken once, x =
      ////  ub + neg_exp_x; without lp the Jacobian's two numbers are not made)
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const double neg_exp_x = -std::exp(y);
            x = ub + neg_exp_x;
            partial = neg_exp_x;
            if constexpr (Jacobian) {
                  jacobian = y;
                  jacobian_partial = 1.0;
            }

      }
      template <bool Jacobian>
      inline void forward_chunk(const double* const y_ptr,
                                double* const x_vals,
                                double* const x_adjs,
                                const long n,
                                double& jacobian_sum) const {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            x_arr = ub - y_arr.exp();
            a_arr.setZero();
            if constexpr (Jacobian) jacobian_sum += y_arr.sum();

      }
      inline void reverse_chunk(const double* const y_ptr,
                                const double* const x_vals,
                                const double* const x_adjs,
                                const double lp_adj,
                                const bool with_jacobian,
                                double* const g_out,
                                const bool overwrite,
                                const long n) const {

            const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g_out, n);
            if (ub == 0.0) {
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
                  if (with_jacobian) {
                        if (overwrite) {
                              g_arr = a_arr * x_arr + lp_adj;
                        } else {
                              g_arr += a_arr * x_arr + lp_adj;
                        }
                  } else {
                        if (overwrite) {
                              g_arr = a_arr * x_arr;
                        } else {
                              g_arr += a_arr * x_arr;
                        }
                  }
            } else {
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
                  if (with_jacobian) {
                        if (overwrite) {
                              g_arr = a_arr * (-y_arr.exp()) + lp_adj;
                        } else {
                              g_arr += a_arr * (-y_arr.exp()) + lp_adj;
                        }
                  } else {
                        if (overwrite) {
                              g_arr = a_arr * (-y_arr.exp());
                        } else {
                              g_arr += a_arr * (-y_arr.exp());
                        }
                  }
            }

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> ub_constrain_by_chunks(const double ub,
                                             const T& y,
                                             stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(ub_constrain_run_by_chunks{ub}, y, lp);

}

struct ub_constrain_element_with_inf_check {

      double ub;
      inline double value(const double y) const {
            return (ub != stan::math::INFTY) ? (ub - std::exp(y)) : y;
      }
      inline double partial(const double y,
                            const double x) const {
            (void)x;
            return (ub != stan::math::INFTY) ? -std::exp(y) : 1.0;
      }
      inline double jacobian(const double y) const {
            return (ub != stan::math::INFTY) ? y : 0.0;
      }
      inline double jacobian_partial(const double y) const {
            (void)y;
            return (ub != stan::math::INFTY) ? 1.0 : 0.0;
      }
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            if (ub != stan::math::INFTY) {
                  const double neg_exp_x = -std::exp(y);
                  x = ub + neg_exp_x;
                  partial = neg_exp_x;
                  if constexpr (Jacobian) {
                        jacobian = y;
                        jacobian_partial = 1.0;
                  }
            } else {
                  x = y;
                  partial = 1.0;
                  if constexpr (Jacobian) {
                        jacobian = 0.0;
                        jacobian_partial = 0.0;
                  }
            }

      }

};

template <typename U>
struct ub_constrain_with_bounds_by_rows_run_by_chunks {

      const U& ub;
      inline ub_constrain_element_with_inf_check at(const long i) const {
            return ub_constrain_element_with_inf_check{static_cast<double>(ub.coeff(i))};
      }

};

template <bool Jacobian>
class node_of_ub_constrain_with_var_ub final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* neg_exp_y_;
      const double* x_adjoints_;
      stan::math::vari* ub_node_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_ub_constrain_with_var_ub(const double lp_sum,
                                       const operand_run_by_chunks& y,
                                       const double* neg_exp_y,
                                       const double* x_adjoints,
                                       stan::math::vari* ub_node,
                                       const long rows,
                                       const long rows_of_a_chunk)
          : stan::math::vari(lp_sum),
            y_(y),
            neg_exp_y_(neg_exp_y),
            x_adjoints_(x_adjoints),
            ub_node_(ub_node),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const double lp_adj = this->adj_;
            const stan::math::var* const y_vars = (y_.is_a_column && y_.vars != nullptr && y_.stride == 1
                                                   && y_.of_operand == nullptr && y_.replayed_operation < 0
                                                   && !y_.reads_the_block) ? y_.vars : nullptr;
            const bool into_the_block = y_.is_a_column && y_.reads_the_block && y_.stride == 1
                                        && y_.of_operand == nullptr && y_.replayed_operation < 0;
            stan::math::internal::nicostan_nuisance_block_t* const block =
                  into_the_block ? stan::math::internal::nicostan_nuisance_block_of_this_chain() : nullptr;
            double ub_adj_sum = 0.0;
            for (long s = 0L; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  const long n = e - s;
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjoints_ + s, n);
                  if (into_the_block) {
                        double* const g = y_.block_gradient + s;
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> neg_ex_arr(neg_exp_y_ + s, n);
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g, n);
                        if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, g, n)) {
                              if constexpr (Jacobian) {
                                    g_arr = a_arr * neg_ex_arr + lp_adj;
                              } else {
                                    g_arr = a_arr * neg_ex_arr;
                              }
                        } else {
                              if constexpr (Jacobian) {
                                    g_arr += a_arr * neg_ex_arr + lp_adj;
                              } else {
                                    g_arr += a_arr * neg_ex_arr;
                              }
                        }
                  } else if (y_vars != nullptr) {
                        for (long i = s; i < e; i += 1L) {
                              y_vars[i].vi_->adj_ += Jacobian ? (x_adjoints_[i] * neg_exp_y_[i] + lp_adj) : (x_adjoints_[i] * neg_exp_y_[i]);
                        }
                  } else {
                        for (long i = s; i < e; i += 1L) {
                              y_.add_to_the_adjoint(i, Jacobian ? (x_adjoints_[i] * neg_exp_y_[i] + lp_adj) : (x_adjoints_[i] * neg_exp_y_[i]));
                        }
                  }
                  ub_adj_sum += a_arr.sum();
            }
            if (into_the_block) y_.gradient_zeroed_where_first_written = true;
            if (ub_node_ != nullptr) ub_node_->adj_ += ub_adj_sum;

      }

};

template <bool Jacobian, typename T>
auto ub_constrain_with_var_ub_by_chunks(const stan::math::var& ub,
                                        const T& y,
                                        stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 24);
      const double ub_val = stan::math::value_of(ub);
      operand_run_by_chunks y_o = operand_of(y, R, 1);
      double* const x_values = ac::numbers_of_the_evaluation(R);
      double* const x_adjoints = ac::numbers_of_the_evaluation(R);
      double* const neg_exp_y = ac::numbers_of_the_evaluation(R);
      double lp_sum = 0.0;
      for (long s = 0L; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(y_o, y, s, n);
            const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> neg_ex_arr(neg_exp_y + s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_values + s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjoints + s, n);
            neg_ex_arr = -y_of_the_chunk.exp();
            x_arr = ub_val + neg_ex_arr;
            a_arr.setZero();
            if constexpr (Jacobian) lp_sum += y_of_the_chunk.sum();
      }
      auto* const node = new node_of_ub_constrain_with_var_ub<Jacobian>(lp_sum, y_o, neg_exp_y, x_adjoints, ub.vi_, R,
                                                                        rows_of_a_chunk);
      if constexpr (Jacobian) *lp += stan::math::var(node);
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
