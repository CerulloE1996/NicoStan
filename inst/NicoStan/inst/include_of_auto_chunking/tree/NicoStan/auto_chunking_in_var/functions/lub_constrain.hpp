#pragma once
//// lub_constrain of a column of free values with finite lower and upper bounds of numbers, chunk by chunk: Stan's own
//// maths of stan/math/rev/constraint/lub_constrain.hpp (matrix x, scalar lb and ub, with lp): diff = ub - lb,
//// inv_logit_x = inv_logit(y), x = diff * inv_logit_x + lb; lp += log(diff) + (neg_abs_x - 2 log1p_exp(neg_abs_x)),
//// neg_abs_x = -|y|; its reverse arena_x.adj() += ret.adj() * diff * inv_logit_x * (1 - inv_logit_x)
//// + lp.adj() * (1 - 2 inv_logit_x). Run by functions/elementwise_constrain_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (#3 26 Nov 08:1x: log_diff = log(ub - lb), taken once where the bounds are set, as stock takes log(diff) once a
////  call (:291); row<Jacobian>() makes the row's four numbers from one inv_logit_x, as stock does (:287-293), so
////  inv_logit is taken once a row, not three times, and log(diff) never a row; the four calls stay for any caller)
struct lub_constrain_run_by_chunks {

      double lb;
      double ub;
      double log_diff;
      inline double value(const double y) const { return (ub - lb) * stan::math::inv_logit(y) + lb; }
      inline double partial(const double y,
                            const double x) const {

            (void)x;
            const double inv_logit_x = stan::math::inv_logit(y);
            return (ub - lb) * inv_logit_x * (1.0 - inv_logit_x);

      }
      inline double jacobian(const double y) const {

            const double neg_abs_x = -std::abs(y);
            return log_diff + (neg_abs_x - (2.0 * stan::math::log1p_exp(neg_abs_x)));

      }
      inline double jacobian_partial(const double y) const { return 1.0 - 2.0 * stan::math::inv_logit(y); }
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const double diff = ub - lb;
            const double inv_logit_x = stan::math::inv_logit(y);
            x = diff * inv_logit_x + lb;
            partial = diff * inv_logit_x * (1.0 - inv_logit_x);
            if constexpr (Jacobian) {
                  const double neg_abs_x = -std::abs(y);
                  jacobian = log_diff + (neg_abs_x - (2.0 * stan::math::log1p_exp(neg_abs_x)));
                  jacobian_partial = 1.0 - 2.0 * inv_logit_x;
            }

      }
      template <bool Jacobian>
      inline void forward_chunk(const double* const y_ptr,
                                double* const x_vals,
                                double* const x_adjs,
                                const long n,
                                double& jacobian_sum) const {

            const double diff = ub - lb;
            const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_vals, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
            a_arr = (-y_arr.abs()).exp();
            if constexpr (Jacobian) {
                  jacobian_sum += static_cast<double>(n) * log_diff + (-y_arr.abs() - 2.0 * a_arr.log1p()).sum();
            }
            x_arr = diff * (((y_arr >= 0.0).select(1.0, a_arr)) / (1.0 + a_arr)) + lb;
            a_arr.setZero();

      }
      inline void reverse_chunk(const double* const y_ptr,
                                const double* const x_vals,
                                const double* const x_adjs,
                                const double lp_adj,
                                const bool with_jacobian,
                                double* const g_out,
                                const bool overwrite,
                                const long n) const {

            (void)x_vals;
            const double diff = ub - lb;
            if (overwrite) {
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> y_arr(y_ptr, n);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjs, n);
                  Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g_out, n);
                  g_arr = (-y_arr.abs()).exp();
                  g_arr = ((y_arr >= 0.0).select(1.0, g_arr)) / (1.0 + g_arr);
                  if (with_jacobian) {
                        g_arr = a_arr * (diff * g_arr * (1.0 - g_arr)) + lp_adj * (1.0 - 2.0 * g_arr);
                  } else {
                        g_arr = a_arr * (diff * g_arr * (1.0 - g_arr));
                  }
            } else {
                  for (long i = 0L; i < n; i += 1L) {
                        const double il = stan::math::inv_logit(y_ptr[i]);
                        const double base = x_adjs[i] * diff * il * (1.0 - il);
                        g_out[i] += with_jacobian ? (base + lp_adj * (1.0 - 2.0 * il)) : base;
                  }
            }

      }

};

//// (#3 26 Nov 07:4x: the same maths with one lower and one upper bound per row, as Stan's matrix-bounds overloads
////  with no bound infinite (rev/constraint/lub_constrain.hpp 600-612 and 693-706: diff = ub_val - lb_val per row,
////  x = diff * inv_logit_x + lb_val, lp += log(diff) + (neg_abs_x - 2 log1p_exp(neg_abs_x)), the partial of x and of
////  lp as above). The bounds are numbers, so no adjoint goes to them. at(i) gives row i's two bounds to the scalar
////  maths above, so the row's maths are the one struct's; lb and ub are read where they are (lb.coeff(i)), so an
////  expression such as y - 1 is never made into a vector. It lives only while elementwise_constrain_by_chunks runs:
////  the node it makes keeps only the partials, never the bounds. 08:1x: row i's log(diff_i) taken once in at(i), as
////  stock's matrix-bounds overload takes log(diff) once an element.)
template <typename L, typename U>
struct lub_constrain_with_bounds_by_rows_run_by_chunks {

      const L& lb;
      const U& ub;
      inline lub_constrain_run_by_chunks at(const long i) const {

            const double lb_i = static_cast<double>(lb.coeff(i));
            const double ub_i = static_cast<double>(ub.coeff(i));
            return lub_constrain_run_by_chunks{lb_i, ub_i, std::log(ub_i - lb_i)};

      }

};

template <bool Jacobian, typename T>
stan::plain_type_t<T> lub_constrain_by_chunks(const double lb,
                                              const double ub,
                                              const T& y,
                                              stan::math::var* lp) {

      return elementwise_constrain_by_chunks<Jacobian>(lub_constrain_run_by_chunks{lb, ub, std::log(ub - lb)}, y, lp);

}

struct lub_constrain_element_with_inf_check {

      double lb;
      double ub;
      template <bool Jacobian>
      inline void row(const double y,
                      double& x,
                      double& partial,
                      double& jacobian,
                      double& jacobian_partial) const {

            const bool is_lb_inf = (lb == stan::math::NEGATIVE_INFTY);
            const bool is_ub_inf = (ub == stan::math::INFTY);
            if (is_lb_inf && is_ub_inf) {
                  x = y;
                  partial = 1.0;
                  if constexpr (Jacobian) {
                        jacobian = 0.0;
                        jacobian_partial = 0.0;
                  }
            } else if (is_lb_inf) {
                  const double neg_exp_y = -std::exp(y);
                  x = ub + neg_exp_y;
                  partial = neg_exp_y;
                  if constexpr (Jacobian) {
                        jacobian = y;
                        jacobian_partial = 1.0;
                  }
            } else if (is_ub_inf) {
                  const double exp_y = std::exp(y);
                  x = exp_y + lb;
                  partial = exp_y;
                  if constexpr (Jacobian) {
                        jacobian = y;
                        jacobian_partial = 1.0;
                  }
            } else {
                  const double diff = ub - lb;
                  const double inv_logit_x = stan::math::inv_logit(y);
                  x = diff * inv_logit_x + lb;
                  partial = diff * inv_logit_x * (1.0 - inv_logit_x);
                  if constexpr (Jacobian) {
                        const double neg_abs_x = -std::abs(y);
                        jacobian = std::log(diff) + (neg_abs_x - (2.0 * stan::math::log1p_exp(neg_abs_x)));
                        jacobian_partial = 1.0 - 2.0 * inv_logit_x;
                  }
            }

      }

};

template <typename L>
struct lub_constrain_with_lb_vec_ub_scalar_run_by_chunks {

      const L& lb;
      double ub;
      inline lub_constrain_element_with_inf_check at(const long i) const {
            return lub_constrain_element_with_inf_check{static_cast<double>(lb.coeff(i)), ub};
      }

};

template <typename U>
struct lub_constrain_with_lb_scalar_ub_vec_run_by_chunks {

      double lb;
      const U& ub;
      inline lub_constrain_element_with_inf_check at(const long i) const {
            return lub_constrain_element_with_inf_check{lb, static_cast<double>(ub.coeff(i))};
      }

};

template <bool Jacobian, bool LbHasVars, bool UbHasVars>
class node_of_lub_constrain_with_var_bounds final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* inv_logit_y_;
      const double* x_adjoints_;
      const double diff_;
      stan::math::vari* lb_node_;
      stan::math::vari* ub_node_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_lub_constrain_with_var_bounds(const double lp_sum,
                                            const operand_run_by_chunks& y,
                                            const double* inv_logit_y,
                                            const double* x_adjoints,
                                            const double diff,
                                            stan::math::vari* lb_node,
                                            stan::math::vari* ub_node,
                                            const long rows,
                                            const long rows_of_a_chunk)
          : stan::math::vari(lp_sum),
            y_(y),
            inv_logit_y_(inv_logit_y),
            x_adjoints_(x_adjoints),
            diff_(diff),
            lb_node_(lb_node),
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
            double lb_adj_sum = 0.0;
            double ub_adj_sum = 0.0;
            for (long s = 0L; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  const long n = e - s;
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjoints_ + s, n);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> il_arr(inv_logit_y_ + s, n);
                  if (into_the_block) {
                        double* const g = y_.block_gradient + s;
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(g, n);
                        if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, g, n)) {
                              if constexpr (Jacobian) {
                                    g_arr = a_arr * (diff_ * il_arr * (1.0 - il_arr)) + lp_adj * (1.0 - 2.0 * il_arr);
                              } else {
                                    g_arr = a_arr * (diff_ * il_arr * (1.0 - il_arr));
                              }
                        } else {
                              if constexpr (Jacobian) {
                                    g_arr += a_arr * (diff_ * il_arr * (1.0 - il_arr)) + lp_adj * (1.0 - 2.0 * il_arr);
                              } else {
                                    g_arr += a_arr * (diff_ * il_arr * (1.0 - il_arr));
                              }
                        }
                  } else if (y_vars != nullptr) {
                        for (long i = s; i < e; i += 1L) {
                              const double il = inv_logit_y_[i];
                              const double base = x_adjoints_[i] * diff_ * il * (1.0 - il);
                              y_vars[i].vi_->adj_ += Jacobian ? (base + lp_adj * (1.0 - 2.0 * il)) : base;
                        }
                  } else {
                        for (long i = s; i < e; i += 1L) {
                              const double il = inv_logit_y_[i];
                              const double base = x_adjoints_[i] * diff_ * il * (1.0 - il);
                              y_.add_to_the_adjoint(i, Jacobian ? (base + lp_adj * (1.0 - 2.0 * il)) : base);
                        }
                  }
                  if constexpr (LbHasVars) {
                        lb_adj_sum += (a_arr * (1.0 - il_arr)).sum();
                  }
                  if constexpr (UbHasVars) {
                        ub_adj_sum += (a_arr * il_arr).sum();
                  }
            }
            if (into_the_block) y_.gradient_zeroed_where_first_written = true;
            if constexpr (LbHasVars) {
                  if (lb_node_ != nullptr) {
                        if constexpr (Jacobian) {
                              lb_node_->adj_ += lb_adj_sum + (-1.0 / diff_) * (lp_adj * static_cast<double>(rows_));
                        } else {
                              lb_node_->adj_ += lb_adj_sum;
                        }
                  }
            }
            if constexpr (UbHasVars) {
                  if (ub_node_ != nullptr) {
                        if constexpr (Jacobian) {
                              ub_node_->adj_ += ub_adj_sum + (1.0 / diff_) * (lp_adj * static_cast<double>(rows_));
                        } else {
                              ub_node_->adj_ += ub_adj_sum;
                        }
                  }
            }

      }

};

template <bool Jacobian, typename L, typename U, typename T>
auto lub_constrain_with_var_bounds_by_chunks(const L& lb,
                                             const U& ub,
                                             const T& y,
                                             stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool lb_has_vars = !stan::is_constant_all<L>::value;
      constexpr bool ub_has_vars = !stan::is_constant_all<U>::value;
      const long R = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 24);
      const double lb_val = stan::math::value_of(lb);
      const double ub_val = stan::math::value_of(ub);
      const double diff = ub_val - lb_val;
      const double log_diff = Jacobian ? std::log(diff) : 0.0;
      operand_run_by_chunks y_o = operand_of(y, R, 1);
      double* const x_values = ac::numbers_of_the_evaluation(R);
      double* const x_adjoints = ac::numbers_of_the_evaluation(R);
      double* const inv_logit_y = ac::numbers_of_the_evaluation(R);
      double lp_sum = 0.0;
      for (long s = 0L; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(y_o, y, s, n);
            const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> il_arr(inv_logit_y + s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> x_arr(x_values + s, n);
            Eigen::Map<Eigen::Array<double, -1, 1>> a_arr(x_adjoints + s, n);
            a_arr = (-y_of_the_chunk.abs()).exp();
            if constexpr (Jacobian) {
                  lp_sum += static_cast<double>(n) * log_diff + (-y_of_the_chunk.abs() - 2.0 * a_arr.log1p()).sum();
            }
            il_arr = ((y_of_the_chunk >= 0.0).select(1.0, a_arr)) / (1.0 + a_arr);
            x_arr = diff * il_arr + lb_val;
            a_arr.setZero();
      }
      stan::math::vari* lb_node = nullptr;
      if constexpr (lb_has_vars) lb_node = lb.vi_;
      stan::math::vari* ub_node = nullptr;
      if constexpr (ub_has_vars) ub_node = ub.vi_;
      auto* const node = new node_of_lub_constrain_with_var_bounds<Jacobian, lb_has_vars, ub_has_vars>(lp_sum,
                                                                                                       y_o,
                                                                                                       inv_logit_y,
                                                                                                       x_adjoints,
                                                                                                       diff,
                                                                                                       lb_node,
                                                                                                       ub_node,
                                                                                                       R,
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
