#pragma once
//// The elementwise route of var_value matrices (Stan's var<Matrix>: one node holding every value and adjoint),
//// chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): each function's own file
//// (functions/elt_multiply.hpp, elt_divide.hpp, fma.hpp) runs Stan's own Eigen expressions of that name on each chunk
//// of the calculator's chunks (rows_of_a_chunk_by_the_calculator, chunk_size_of), its partials stored one an element
//// in the store of the evaluation made once (numbers_of_the_evaluation). The operands are the helper's
//// operand_run_by_chunks (functions/operands_of_a_function_run_by_chunks.hpp): a var_value read in place as a block of
//// values and adjoints, a plain matrix of numbers read in place, a number, or a var. The result is a var_value whose
//// values and adjoints are two pieces of the same store (vari_value's two matrices are made from the Maps by
//// arena_matrix(const Map&), a view, nothing copied; the same as fixed-width part 2's route). One node, made right
//// after the result (as Stan's reverse_pass_callback is), adds the result's adjoint times each element's partial into
//// each operand, chunk by chunk: Stan's own reverse of that name.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (one operand: a var_value is a block of values and adjoints read in place, with a store of its partials; a plain
////  matrix of numbers is read in place; a var has a store of its partials, one an element, summed in the reverse)
template <typename T>
inline operand_run_by_chunks operand_of_an_elementwise_operand(const T& x,
                                                              const long elements) {

      operand_run_by_chunks o;
      using D = std::decay_t<T>;
      if constexpr (is_a_var_value_of_a_plain_matrix<D>::value) {
            //// (cut BC1: its adjoints written in place; one made before the open loop chunk is outer and not in the
            ////  chunk's reads, so flagged)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
                && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(::nico::auto_chunking::off_tls_aux().c09_mem_cp, static_cast<const void*>(x.vi_->adj_.data()))) {
                  ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
            }
            o.is_a_column = true;
            o.has_vars = true;
            o.reads_the_block = true;
            o.block_values = x.vi_->val_.data();
            o.block_gradient = x.vi_->adj_.data();
            o.stride = 1;
            o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(elements);
      } else if constexpr (is_a_plain_matrix_of_numbers<D>::value) {
            o.is_a_column = true;
            o.numbers = const_cast<double*>(x.data());
      } else if constexpr (stan::is_var<D>::value) {
            o.has_vars = true;
            o.node = x.vi_;
            o.number = x.val();
            o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(elements);
      } else {
            o.number = static_cast<double>(x);
      }
      return o;

}
//// (one chunk of an operand's values, as Stan's own body reads them: a number, or an Eigen array of the chunk mapped
////  where it is)
template <typename T>
inline auto values_of_an_elementwise_chunk(operand_run_by_chunks& o,
                                           const T& x,
                                           const long s,
                                           const long n) {

      using D = std::decay_t<T>;
      (void)x;
      //// (a var_value of a matrix first: stan::is_var is true of every var_value, of a matrix too)
      if constexpr (is_a_var_value_of_a_plain_matrix<D>::value) {
            return array_of_a_chunk(o.block_values + s, n);
      } else if constexpr (std::is_arithmetic<D>::value || std::is_same<D, stan::math::var_value<double>>::value) {
            (void)s;
            (void)n;
            return o.number;
      } else {
            return array_of_a_chunk(o.numbers + s, n);
      }

}
//// (the partials of rows [s, s + n) of an operand of vars, d an Eigen expression of the chunk or a number, into its
////  store, one an element)
template <typename E>
inline void store_the_partials_of_the_chunk(operand_run_by_chunks& o,
                                            const long s,
                                            const long n,
                                            const E& d) {

      if (!o.has_vars) return;
      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            //// (cut DV1: a column whose every row's partial is one number (x / c's 1 / c, a .* b's b, a ./ b's 1 / b with
            ////  b one number, fma's 1 for c) keeps it once, the operand's kind 1 with its factor
            ////  (operands_of_a_function_run_by_chunks.hpp, kind_of_the_partial), as Stan's own reverse keeps inv_c once
            ////  (rev/core/operator_division.hpp, m.adj() += res.adj() * inv_c), so no row of the store is written here
            ////  or read in the reverse; should a later chunk give another number, the rows before it are written
            ////  with the kept one and the column goes back to kind 0, its partials one a row as before)
            if (o.is_a_column) {
                  const double number = static_cast<double>(d);
                  if (s == 0 && o.kind_of_the_partial == 0) {
                        o.kind_of_the_partial = 1;
                        o.factor_of_the_partials = number;
                        return;
                  }
                  if (o.kind_of_the_partial == 1) {
                        if (number == o.factor_of_the_partials) return;
                        partials_of_a_chunk(o.partials, s).setConstant(o.factor_of_the_partials);
                        o.kind_of_the_partial = 0;
                        o.factor_of_the_partials = 1.0;
                  }
            }
            partials_of_a_chunk(o.partials + s, n).setConstant(d);
      } else {
            partials_of_a_chunk(o.partials + s, n) = d;
      }

}
//// (the rows and columns of the result: those of the first operand that is a matrix)
template <typename T, typename... R>
inline void dimensions_of_the_first_matrix(long& rows,
                                           long& cols,
                                           const T& x,
                                           const R&... rest) {

      using D = std::decay_t<T>;
      if constexpr (is_a_var_value_of_a_plain_matrix<D>::value || is_a_plain_matrix_of_numbers<D>::value) {
            rows = static_cast<long>(x.rows());
            cols = static_cast<long>(x.cols());
      } else if constexpr (sizeof...(R) > 0) {
            dimensions_of_the_first_matrix(rows, cols, rest...);
      }

}
//// (the result: its values and adjoints in two pieces of the store of the evaluation, the var_value's node made over
////  them, a view)
template <typename M>
inline stan::math::var_value<M> var_value_over_two_stores(double* values,
                                                         double* adjoints,
                                                         const long rows,
                                                         const long cols) {

      using map_t = Eigen::Map<M>;
      return stan::math::var_value<M>(
          new stan::math::vari_value<M>(map_t(values, rows, cols), map_t(adjoints, rows, cols)));

}
//// (one operand's part of the reverse: the result's adjoint times each element's partial into it, chunk by chunk; a
////  var takes the sum over the elements)
inline void reverse_of_one_elementwise_operand(const operand_run_by_chunks& o,
                                               const double* adjoints_of_the_result,
                                               const long elements,
                                               const long rows_of_a_chunk) {

      if (o.has_vars == false) return;
      double sum_of_the_scalar = 0.0;
      stan::math::vari* const* nodes = nullptr;
      double* direct_adds = nullptr;
      bool chunks_decide = false;
      auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (o.is_a_column && o.of_operand == nullptr) {
            if (o.replayed_operation >= 0) {
                  if (o.replay_adjoints != nullptr) {
                        direct_adds = o.replay_adjoints;
                  }
            } else if (o.reads_the_block && o.stride == 1 && o.block_gradient != nullptr) {
                  direct_adds = o.block_gradient;
                  if (o.rows_of_the_read > 0 && o.gradient_zeroed_where_first_written == false) {
                        chunks_decide = (block != nullptr && o.rows_of_the_read == elements);
                        if (chunks_decide == false) {
                              o.zero_the_gradient_of_the_rows_where_first_written(0, o.rows_of_the_read);
                              o.gradient_zeroed_where_first_written = true;
                        }
                  }
            } else if (o.reads_the_block == false && o.vars == nullptr && o.plain_adds == nullptr && o.nodes != nullptr) {
                  nodes = o.nodes;
            }
      }
      for (long s = 0; s < elements; s += rows_of_a_chunk) {
            const long e = std::min(elements, s + rows_of_a_chunk);
            const long len = e - s;
            if (len <= 0) continue;
            const bool assigned = chunks_decide
                                  && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, direct_adds + s, len);
            if (o.is_a_column && o.kind_of_the_partial == 1) {
                  const double number = o.factor_of_the_partials;
                  if (direct_adds != nullptr) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> dst(direct_adds + s, len);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result + s, len);
                        if (assigned) {
                              dst = res_adj * number;
                        } else {
                              dst += res_adj * number;
                        }
                  } else if (nodes != nullptr) {
                        for (long i = s; i < e; i += 1L) nodes[i]->adj_ += adjoints_of_the_result[i] * number;
                  } else {
                        for (long i = s; i < e; i += 1L) o.add_to_the_adjoint(i, adjoints_of_the_result[i] * number);
                  }
            } else if (o.is_a_column && direct_adds != nullptr && o.partials != nullptr) {
                  Eigen::Map<Eigen::Array<double, -1, 1>> dst(direct_adds + s, len);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> res_adj(adjoints_of_the_result + s, len);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> parts(o.partials + s, len);
                  if (assigned) {
                        dst = res_adj * parts;
                  } else {
                        dst += res_adj * parts;
                  }
            } else if (o.is_a_column && nodes != nullptr && o.partials != nullptr) {
                  for (long i = s; i < e; i += 1L) nodes[i]->adj_ += adjoints_of_the_result[i] * o.partials[i];
            } else if (o.is_a_column) {
                  for (long i = s; i < e; i += 1L) o.add_to_the_adjoint(i, adjoints_of_the_result[i] * o.partials[i]);
            } else if (o.partials != nullptr) {
                  sum_of_the_scalar += (Eigen::Map<const Eigen::Array<double, -1, 1>>(adjoints_of_the_result + s, len)
                                        * Eigen::Map<const Eigen::Array<double, -1, 1>>(o.partials + s, len))
                                           .sum();
            }
      }
      if (chunks_decide) {
            o.gradient_zeroed_where_first_written = true;
      }
      if (o.is_a_column == false) o.node->adj_ += sum_of_the_scalar * o.factor_of_the_partials;

}
//// The one node of an elementwise function of var_value matrices, of up to three operands (the second and third
//// left without vars when the function has fewer)
class node_of_an_elementwise_result_run_by_chunks final : public stan::math::vari {

public:
      //// (cut NE1: the three operand records in the store of the evaluation made once, as
      ////  node_of_a_function_run_by_chunks keeps its K (operands_of_a_function_run_by_chunks.hpp:911-947), so the node
      ////  itself is a few numbers on the arena; held by value they made it about 87 numbers, a request to Stan's arena
      ////  that the container rule stops during sampling)
      operand_run_by_chunks* operands_ = nullptr;
      const double* adjoints_of_the_result_;
      const long elements_;
      const long rows_of_a_chunk_;

      node_of_an_elementwise_result_run_by_chunks(const operand_run_by_chunks& first,
                                                  const operand_run_by_chunks& second,
                                                  const operand_run_by_chunks& third,
                                                  const double* adjoints_of_the_result,
                                                  const long elements,
                                                  const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            adjoints_of_the_result_(adjoints_of_the_result),
            elements_(elements),
            rows_of_a_chunk_(rows_of_a_chunk) {

            static_assert(alignof(operand_run_by_chunks) <= alignof(double),
                          "an operand record fits the alignment of the numbers of the store");
            static_assert(std::is_trivially_destructible<operand_run_by_chunks>::value,
                          "an operand record in the store needs no destructor");
            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(3 * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            ::new (static_cast<void*>(operands_)) operand_run_by_chunks(first);
            ::new (static_cast<void*>(operands_ + 1)) operand_run_by_chunks(second);
            ::new (static_cast<void*>(operands_ + 2)) operand_run_by_chunks(third);

      }

      void chain() final {

            reverse_of_one_elementwise_operand(operands_[0], adjoints_of_the_result_, elements_, rows_of_a_chunk_);
            reverse_of_one_elementwise_operand(operands_[1], adjoints_of_the_result_, elements_, rows_of_a_chunk_);
            reverse_of_one_elementwise_operand(operands_[2], adjoints_of_the_result_, elements_, rows_of_a_chunk_);

      }

};

}  // namespace chunked_functions
}  // namespace nico
