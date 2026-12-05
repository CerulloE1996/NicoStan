#pragma once
//// One elementwise constrain of a column of free values y (lb, ub, lub: x_i = f(y_i), with the Jacobian term
//// j(y_i) added into lp), chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// each name's own file gives Stan's own maths of stan/math/rev/constraint/<name>.hpp (the value, its partial, the
//// Jacobian term and its partial). x's values, x's adjoints, each row's partial and each row's Jacobian partial sit
//// in the store of the evaluation made once; x is returned as a vector the engine holds over its values and
//// adjoints. One node, made before x is returned (so its reverse runs after every reader of x): its value the summed
//// Jacobian terms (Stan's lp increment); its reverse, chunk by chunk, adds x's adjoint times the partial, plus lp's
//// adjoint times the Jacobian partial, into y (as stock's arena_x.adj() += ret.adj() * partial + lp.adj() * ...).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
//// (#3 26 Nov: hold_a_matrix_over_two_stores_of_the_evaluation, for a matrix of free values)
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <type_traits>
#include <utility>

namespace nico {
namespace chunked_functions {

class node_of_an_elementwise_constrain_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks y_;
      const double* x_adjoints_;
      const double* jacobian_partials_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_an_elementwise_constrain_run_by_chunks(const double value,
                                                     const operand_run_by_chunks& y,
                                                     const double* x_adjoints,
                                                     const double* jacobian_partials,
                                                     const long rows,
                                                     const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            x_adjoints_(x_adjoints),
            jacobian_partials_(jacobian_partials),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const double lp_adj = this->adj_;
            //// (y a read of the parameters at stride 1 (the unconstrained block, as every bounded parameter vector is) or
            ////  an arena column at stride 1: its adds through one pointer taken once, what add_to_the_adjoint does after
            ////  its four tests (operands :153-171); the arena column's gradient zeroed where first written once before
            ////  the adds, as add_to_the_adjoint does at its first add; every other kind keeps add_to_the_adjoint an element)
            const stan::math::var* const y_vars = (y_.is_a_column && y_.vars != nullptr && y_.stride == 1
                                                   && y_.of_operand == nullptr && y_.replayed_operation < 0
                                                   && !y_.reads_the_block) ? y_.vars : nullptr;
            double* y_gradient = nullptr;
            if (y_.is_a_column && y_.reads_the_block && y_.stride == 1 && y_.of_operand == nullptr
                && y_.replayed_operation < 0) {
                  if (!y_.gradient_zeroed_where_first_written) {
                        y_.zero_the_gradient_of_the_rows_where_first_written(0, y_.rows_of_the_read);
                        y_.gradient_zeroed_where_first_written = true;
                  }
                  y_gradient = y_.block_gradient;
            }
            const double* const partials = y_.partials;
            for (long s = 0L; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  const long n = e - s;
                  if (y_vars != nullptr) {
                        for (long i = s; i < e; i += 1L) {
                              const double d = jacobian_partials_ != nullptr
                                                   ? x_adjoints_[i] * partials[i] + lp_adj * jacobian_partials_[i]
                                                   : x_adjoints_[i] * partials[i];
                              y_vars[i].vi_->adj_ += d;
                        }
                  } else if (y_gradient != nullptr) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> g_arr(y_gradient + s, n);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> a_arr(x_adjoints_ + s, n);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> p_arr(partials + s, n);
                        if (jacobian_partials_ != nullptr) {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> jp_arr(jacobian_partials_ + s, n);
                              g_arr += a_arr * p_arr + lp_adj * jp_arr;
                        } else {
                              g_arr += a_arr * p_arr;
                        }
                  } else {
                        for (long i = s; i < e; i += 1L) {
                              const double d = jacobian_partials_ != nullptr
                                                   ? x_adjoints_[i] * partials[i] + lp_adj * jacobian_partials_[i]
                                                   : x_adjoints_[i] * partials[i];
                              y_.add_to_the_adjoint(i, d);
                        }
                  }
            }

      }

};

//// (#3 26 Nov 07:4x: true when the name's maths has at(i), its bounds differing by row; a trait, not a function)
template <typename Of, typename = void>
struct bounds_of_the_constrain_differ_by_row : std::false_type {};
template <typename Of>
struct bounds_of_the_constrain_differ_by_row<Of, std::void_t<decltype(std::declval<const Of&>().at(0L))>>
    : std::true_type {};
//// (#3 26 Nov 08:1x: true when the name's maths has row<Jacobian>(y, x, partial, jacobian, jacobian_partial), its
////  four numbers of a row from one pass of Stan's own calls; a trait, not a function)
template <typename Of, typename = void>
struct constrain_has_the_maths_of_a_row : std::false_type {};
template <typename Of>
struct constrain_has_the_maths_of_a_row<
    Of, std::void_t<decltype(std::declval<const Of&>().template row<true>(
            0.0, std::declval<double&>(), std::declval<double&>(), std::declval<double&>(), std::declval<double&>()))>>
    : std::true_type {};
template <typename Of, typename = void>
struct constrain_has_chunk_vector : std::false_type {};
template <typename Of>
struct constrain_has_chunk_vector<Of,
    std::void_t<decltype(std::declval<const Of&>().template forward_chunk<true>(static_cast<const double*>(nullptr),
                                                                                static_cast<double*>(nullptr),
                                                                                static_cast<double*>(nullptr),
                                                                                0L,
                                                                                std::declval<double&>())),
                decltype(std::declval<const Of&>().reverse_chunk(static_cast<const double*>(nullptr),
                                                                 static_cast<const double*>(nullptr),
                                                                 static_cast<const double*>(nullptr),
                                                                 0.0,
                                                                 true,
                                                                 static_cast<double*>(nullptr),
                                                                 true,
                                                                 0L))>>
    : std::true_type {};

//// (cut EC1: the node of a constrain whose bounds are the same for every row. It keeps the name's maths Of (its
////  numbers, at most three) and stores neither the rows' partials nor their Jacobian partials: its reverse makes each
////  row's partial and Jacobian partial again, chunk by chunk, from the free value y_i as the forward read it and x_i,
////  by the name's own members partial(y, x) and jacobian_partial(y), the expressions its row() takes (stock keeps
////  inv_logit_x and makes them in its reverse, rev/constraint/lub_constrain.hpp 287-293). So the doubles are the ones
////  the stores held. Cut EC2: a read of the block at stride 1 takes each chunk's adds assigned where its rows are
////  first written, else zeroed where first written and added, the engine's one call (operands
////  add_the_partials_of_the_rows), so the first writer writes its rows once)
template <typename Of>
class node_of_an_elementwise_constrain_made_again_by_chunks final : public stan::math::vari {

public:

      operand_run_by_chunks y_;
      const Of of_;
      const double* x_values_;
      const double* x_adjoints_;
      const bool with_the_jacobian_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_an_elementwise_constrain_made_again_by_chunks(const double value,
                                                            const operand_run_by_chunks& y,
                                                            const Of& of,
                                                            const double* x_values,
                                                            const double* x_adjoints,
                                                            const bool with_the_jacobian,
                                                            const long rows,
                                                            const long rows_of_a_chunk)
          : stan::math::vari(value),
            y_(y),
            of_(of),
            x_values_(x_values),
            x_adjoints_(x_adjoints),
            with_the_jacobian_(with_the_jacobian),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            const double lp_adj = this->adj_;
            //// (row i's add, from its free value and x_i, as the forward's stores held it)
            const auto d_of_the_row = [&](const long i) {
                  const double v = y_.value(i);
                  return with_the_jacobian_ ? x_adjoints_[i] * of_.partial(v, x_values_[i]) + lp_adj * of_.jacobian_partial(v)
                                            : x_adjoints_[i] * of_.partial(v, x_values_[i]);
            };
            const stan::math::var* const y_vars = (y_.is_a_column && y_.vars != nullptr && y_.stride == 1
                                                   && y_.of_operand == nullptr && y_.replayed_operation < 0
                                                   && !y_.reads_the_block) ? y_.vars : nullptr;
            const bool into_the_block = y_.is_a_column && y_.reads_the_block && y_.stride == 1 && y_.of_operand == nullptr
                                        && y_.replayed_operation < 0;
            stan::math::internal::nicostan_nuisance_block_t* const block =
                  into_the_block ? stan::math::internal::nicostan_nuisance_block_of_this_chain() : nullptr;
            for (long s = 0L; s < rows_; s += rows_of_a_chunk_) {
                  const long e = std::min(rows_, s + rows_of_a_chunk_);
                  const long n = e - s;
                  if (into_the_block) {
                        double* const g = y_.block_gradient + s;
                        const bool overwrite = stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, g, n);
                        if constexpr (constrain_has_chunk_vector<Of>::value) {
                              if (y_.block_values != nullptr) {
                                    of_.reverse_chunk(y_.block_values + s, x_values_ + s, x_adjoints_ + s, lp_adj, with_the_jacobian_, g, overwrite, n);
                              } else if (overwrite) {
                                    for (long i = s; i < e; i += 1L) g[i - s] = d_of_the_row(i);
                              } else {
                                    for (long i = s; i < e; i += 1L) g[i - s] += d_of_the_row(i);
                              }
                        } else if (overwrite) {
                              for (long i = s; i < e; i += 1L) g[i - s] = d_of_the_row(i);
                        } else {
                              for (long i = s; i < e; i += 1L) g[i - s] += d_of_the_row(i);
                        }
                  } else if (y_vars != nullptr) {
                        for (long i = s; i < e; i += 1L) y_vars[i].vi_->adj_ += d_of_the_row(i);
                  } else {
                        for (long i = s; i < e; i += 1L) y_.add_to_the_adjoint(i, d_of_the_row(i));
                  }
            }
            //// (its rows are recorded now: a later add_to_the_adjoint on this copy never zeroes them again)
            if (into_the_block) y_.gradient_zeroed_where_first_written = true;

      }

};

template <typename T>
bool elementwise_constrain_runs_by_chunks(const T& y) {

      return elementwise_runs_by_chunks(y);

}

template <bool Jacobian, typename Of, typename T>
stan::plain_type_t<T> elementwise_constrain_by_chunks(const Of& of,
                                                      const T& y,
                                                      stan::math::var* lp) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(y.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 24);
      //// (cut EC1: bounds the same for every row make each row's partials again in the reverse, so y keeps no partials
      ////  store (kind 1: only kind 0 takes it) and no Jacobian-partials store is made; bounds by row keep both stores)
      constexpr bool partials_made_again = !bounds_of_the_constrain_differ_by_row<Of>::value;
      // operand_run_by_chunks y_o = operand_of(y, R);
      operand_run_by_chunks y_o = partials_made_again ? operand_of(y, R, 1) : operand_of(y, R);
      double* const x_values = ac::numbers_of_the_evaluation(R);
      double* const x_adjoints = ac::numbers_of_the_evaluation(R);
      // double* const jacobian_partials = Jacobian ? ac::numbers_of_the_evaluation(R) : nullptr;
      double* const jacobian_partials = (Jacobian && !partials_made_again) ? ac::numbers_of_the_evaluation(R) : nullptr;
      double jacobian = 0.0;
      //// (#3 26 Nov 07:4x: one row, by the name's own maths (value, partial, Jacobian term and its partial), the same
      ////  lines as before; maths is of itself, or, when the bounds differ by row (of has at(i), as
      ////  lub_constrain_with_bounds_by_rows_run_by_chunks), row i's maths of.at(i), a struct of two numbers)
      //// (#3 26 Nov 08:1x: when the name's maths has row<Jacobian>(y, x, partial, jacobian, jacobian_partial), the
      ////  row's four numbers come from it, each of Stan's own calls made once a row as stock makes it (lub's inv_logit_x
      ////  once, rev/constraint/lub_constrain.hpp 287-293); else the four calls as before)
      //// (v is row i's free value, read from the chunk's values (values_of_the_chunk below), so no element pays
      ////  value()'s tests)
      const auto one_row = [&](const auto& maths, const long i, const double v) {
            if constexpr (constrain_has_the_maths_of_a_row<std::decay_t<decltype(maths)>>::value) {
                  double x = 0.0;
                  double partial = 0.0;
                  double jacobian_of_the_row = 0.0;
                  double jacobian_partial = 0.0;
                  maths.template row<Jacobian>(v, x, partial, jacobian_of_the_row, jacobian_partial);
                  x_values[i] = x;
                  x_adjoints[i] = 0.0;
                  if constexpr (!partials_made_again) y_o.partials[i] = partial;
                  if constexpr (Jacobian) {
                        jacobian += jacobian_of_the_row;
                        if constexpr (!partials_made_again) jacobian_partials[i] = jacobian_partial;
                  }
            } else {
                  const double x = maths.value(v);
                  x_values[i] = x;
                  x_adjoints[i] = 0.0;
                  if constexpr (!partials_made_again) y_o.partials[i] = maths.partial(v, x);
                  if constexpr (Jacobian) {
                        jacobian += maths.jacobian(v);
                        if constexpr (!partials_made_again) jacobian_partials[i] = maths.jacobian_partial(v);
                  }
            }
      };
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long n = e - s;
            fill_the_rows_of(y_o, y, s, n);
            //// (the chunk's free values as Stan's own body reads them: one Map in place for an arena column at stride 1,
            ////  else the operand's piece of the one workspace of the chunks, taken once a chunk)
            const auto y_of_the_chunk = values_of_the_chunk(y_o, y, s, n);
            if constexpr (partials_made_again && constrain_has_chunk_vector<Of>::value
                          && (stan::is_stan_scalar<std::decay_t<T>>::value == false)) {
                  of.template forward_chunk<Jacobian>(y_of_the_chunk.data(), x_values + s, x_adjoints + s, n, jacobian);
            } else {
                  for (long i = s; i < e; i += 1L) {
                        if constexpr (bounds_of_the_constrain_differ_by_row<Of>::value) {
                              one_row(of.at(i), i, y_of_the_chunk[i - s]);
                        } else {
                              one_row(of, i, y_of_the_chunk[i - s]);
                        }
                  }
            }
      }
      // stan::math::var term(new node_of_an_elementwise_constrain_run_by_chunks(
      //     jacobian, y_o, x_adjoints, jacobian_partials, R, rows_of_a_chunk));
      stan::math::vari* node_of_the_constrain = nullptr;
      if constexpr (partials_made_again) {
            node_of_the_constrain = new node_of_an_elementwise_constrain_made_again_by_chunks<Of>(jacobian, y_o, of, x_values, x_adjoints, Jacobian, R, rows_of_a_chunk);
      } else {
            node_of_the_constrain = new node_of_an_elementwise_constrain_run_by_chunks(jacobian, y_o, x_adjoints, jacobian_partials, R, rows_of_a_chunk);
      }
      stan::math::var term(node_of_the_constrain);
      if constexpr (Jacobian) {
            *lp += term;
      }
      stan::plain_type_t<T> x;
      if constexpr (std::is_same<stan::plain_type_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            //// (#3 26 Nov: a matrix of free values, column-major as its elements were read: x holds no element of
            ////  its own, handles onto the engine's operations over x_values and x_adjoints, as cov_matrix_constrain's
            ////  x; the 81 and 961 elements of eigenvalues_sym N 9 and inverse N 31's lub_constrain)
            hold_a_matrix_over_two_stores_of_the_evaluation(x, x_values, x_adjoints, static_cast<long>(y.rows()),
                                                            static_cast<long>(y.cols()));
      } else if constexpr (std::is_same<stan::plain_type_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            reinterpret_cast<Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, R, 1),
                                                                                                              R);
      } else {
            //// (x holds no rows of its own: a handle onto the engine's operation over x_values and x_adjoints)
            ac::storage_of(x).nico_hold(ac::hold_an_arena_column_with_adjoints(x_values, x_adjoints, R, 1), R);
      }
      return x;

}

}  // namespace chunked_functions
}  // namespace nico
