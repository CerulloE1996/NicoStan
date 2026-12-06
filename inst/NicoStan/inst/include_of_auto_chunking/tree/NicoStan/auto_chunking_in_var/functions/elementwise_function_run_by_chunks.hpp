#pragma once
//// One elementwise (vectorised scalar) function of a column of vars, chunk by chunk (the one design, his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): each name's own file (functions/<name>.hpp) gives Stan's own scalar
//// maths of that name (its rev/fun file: the value, and the partial its reverse adds); this file runs it over the
//// rows chunk by chunk. The result's values, the result's adjoints and each row's partial sit in the store of the
//// evaluation made once (numbers_of_the_evaluation); the result is returned as a vector the engine holds over the
//// values and adjoints (hold_an_arena_column_with_adjoints), so the next function reads it row by row with no var per
//// row. One node, made before the result is returned (so its reverse runs after every reader of the result): its
//// reverse adds the result's adjoint times the partial into x, chunk by chunk. No per-element recorded call.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <stan/math/prim/err/check_matching_dims.hpp>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

namespace nico {
namespace chunked_functions {

//// (cut ZP1: a function whose stock rev body makes a leaf, no node and no reverse (floor, ceil, round, trunc, step:
////  var(std::floor(a.val())) and the like), declares static constexpr bool has_no_partial = true; the routes below
////  then make no node and no reverse callback for it, as stock makes none)
template <typename Of, typename = void>
struct of_has_no_partial : std::false_type {};
template <typename Of>
struct of_has_no_partial<Of, std::void_t<decltype(Of::has_no_partial)>> : std::bool_constant<Of::has_no_partial> {};
//// (cut EW1, cdb946f3's general fix: a function whose stock rev line is not adj * partial (a division, adj / d, or a
////  product grouped (adj * a) * b) gives static double adjoint(adj, x, v), stock's own expression for what it adds;
////  the routes below add that, and adj * partial for every other function, as before)
template <typename Of, typename = void>
struct of_has_its_own_adjoint : std::false_type {};
template <typename Of>
struct of_has_its_own_adjoint<Of, std::void_t<decltype(Of::adjoint(0.0, 0.0, 0.0))>> : std::true_type {};
template <typename Of>
__attribute__((always_inline)) inline double adjoint_of_an_element(const double adj,
                                                                   const double x,
                                                                   const double v) {

      if constexpr (of_has_its_own_adjoint<Of>::value) {
            return Of::adjoint(adj, x, v);
      } else {
            return adj * Of::partial(x, v);
      }

}
//// (cut EW4, cdb946f3's 17:0x: a function whose stock var_value arm groups its line apart from the scalar arm (cbrt's
////  adj / (3.0 * v^2) against adj / (3.0 * v * v)) gives static double adjoint_of_a_var_value(adj, x, v); the var_value
////  route adds that, and adjoint_of_an_element for every other function)
template <typename Of, typename = void>
struct of_has_its_own_var_value_adjoint : std::false_type {};
template <typename Of>
struct of_has_its_own_var_value_adjoint<Of, std::void_t<decltype(Of::adjoint_of_a_var_value(0.0, 0.0, 0.0))>> : std::true_type {};
template <typename Of>
__attribute__((always_inline)) inline double adjoint_of_a_var_value_element(const double adj,
                                                                            const double x,
                                                                            const double v) {

      if constexpr (of_has_its_own_var_value_adjoint<Of>::value) {
            return Of::adjoint_of_a_var_value(adj, x, v);
      } else {
            return adjoint_of_an_element<Of>(adj, x, v);
      }

}
template <typename Of, typename = void>
struct of_has_value_chunk : std::false_type {};
template <typename Of>
struct of_has_value_chunk<Of, std::void_t<decltype(Of::value_chunk(static_cast<const double*>(nullptr),
                                                                   static_cast<double*>(nullptr),
                                                                   0L))>> : std::true_type {};
template <typename Of, typename = void>
struct of_has_adjoint_chunk : std::false_type {};
template <typename Of>
struct of_has_adjoint_chunk<Of, std::void_t<decltype(Of::adjoint_chunk(static_cast<const double*>(nullptr),
                                                                       static_cast<const double*>(nullptr),
                                                                       static_cast<const double*>(nullptr),
                                                                       static_cast<double*>(nullptr),
                                                                       0L,
                                                                       false))>> : std::true_type {};

//// (the partial is taken in the reverse, from the row's own x and its value, Stan's own partial of that name: one
////  number a row fewer written and read than a stored partial, the same maths, computed once)
template <typename Of>
class node_of_an_elementwise_function_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks x_;
      const double* result_values_;
      const double* result_adjoints_;
      const long rows_;
      const long rows_of_a_chunk_;

      node_of_an_elementwise_function_run_by_chunks(const operand_run_by_chunks& x,
                                                    const double* result_values,
                                                    const double* result_adjoints,
                                                    const long rows,
                                                    const long rows_of_a_chunk)
          : stan::math::vari(0.0),
            x_(x),
            result_values_(result_values),
            result_adjoints_(result_adjoints),
            rows_(rows),
            rows_of_a_chunk_(rows_of_a_chunk) {}

      void chain() final {

            //// (x an arena column at stride 1 (its values and gradient where they are, the gradient zeroed where first
            ////  written once before the adds, as add_to_the_adjoint does at its first add) or a read of the parameters at
            ////  stride 1 (vars[i].vi_->val_ and ->adj_): read and added through one pointer taken once, what value() and
            ////  add_to_the_adjoint do after their tests (operands :142-171); every other kind keeps them an element)
            const bool x_is_a_plain_kind = x_.is_a_column && x_.stride == 1 && x_.of_operand == nullptr
                                           && x_.replayed_operation < 0;
            const double* x_values = nullptr;
            double* x_gradient = nullptr;
            //// (cut EF1: true when the block read's rows are zeroed where first written by the chunks below, one engine
            ////  call a chunk; set in the block branch alone, so the replay keeps its adds with no call)
            bool the_chunks_zero_where_first_written = false;
            const stan::math::var* x_vars = nullptr;
            //// (cut UN1, #3's design: a replayed operation (a bounded parameter held by the engine) read and added through
            ////  replay_values and replay_adjoints, what value() and add_to_the_adjoint read and add for it, in their own
            ////  order (no function of an operand, then a replay); no zeroing, as add_to_the_adjoint makes none for it)
            if (x_.is_a_column && x_.of_operand == nullptr && x_.replayed_operation >= 0) {
                  x_values = x_.replay_values;
                  x_gradient = x_.replay_adjoints;
            } else if (x_is_a_plain_kind && x_.reads_the_block) {
                  //// (cut EF1: in place of the zeroing of the whole read here when its flag was not yet set
                  ////  (zero_the_gradient_of_the_rows_where_first_written(0, rows_of_the_read), then the flag), each chunk's
                  ////  call below zeroes its rows where first written, or records them for this node to assign)
                  the_chunks_zero_where_first_written = x_.gradient_zeroed_where_first_written == false;
                  x_values = x_.block_values;
                  x_gradient = x_.block_gradient;
            } else if (x_is_a_plain_kind && x_.vars != nullptr) {
                  x_vars = x_.vars;
            }
            //// (cut UN2: a plain column of nodes, value()'s and add_to_the_adjoint()'s own last case (operands :155-205),
            ////  read and added through its node pointers, chosen once here as UN1's kinds above)
            stan::math::vari* const* x_nodes = nullptr;
            if (x_gradient == nullptr && x_vars == nullptr && x_.is_a_column && x_.has_vars && x_.of_operand == nullptr
                && x_.replayed_operation < 0 && !x_.reads_the_block && x_.vars == nullptr && x_.plain_values == nullptr
                && x_.plain_adds == nullptr && x_.nodes != nullptr) {
                  x_nodes = x_.nodes;
            }
            //// (the case chosen once, before the chunks, not an element: each loop makes the same adds as before)
            if (x_gradient != nullptr) {
                  //// (cut EF1: a chunk's rows first written are assigned, the engine's call having recorded them and
                  ////  written no zeros; every other chunk's rows are zeroed where first written by the same call, then
                  ////  added into; 0 + d is d, so every gradient is the same double)
                  auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                        const long e = std::min(rows_, s + rows_of_a_chunk_);
                        const long chunk_len = e - s;
                        const bool assigned = the_chunks_zero_where_first_written
                                              && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, x_gradient + s, chunk_len);
                        if constexpr (of_has_adjoint_chunk<Of>::value) {
                              if (x_values != nullptr) {
                                    Of::adjoint_chunk(result_adjoints_ + s,
                                                      x_values + s,
                                                      result_values_ + s,
                                                      x_gradient + s,
                                                      chunk_len,
                                                      assigned);
                                    continue;
                              }
                        }
                        if (assigned) {
                              for (long i = s; i < e; i += 1L) {
                                    x_gradient[i] = adjoint_of_an_element<Of>(result_adjoints_[i], x_values[i], result_values_[i]);
                              }
                        } else {
                              for (long i = s; i < e; i += 1L) {
                                    x_gradient[i] += adjoint_of_an_element<Of>(result_adjoints_[i], x_values[i], result_values_[i]);
                              }
                        }
                  }
                  if (the_chunks_zero_where_first_written) x_.gradient_zeroed_where_first_written = true;
            } else if (x_vars != nullptr) {
                  for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                        const long e = std::min(rows_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              x_vars[i].vi_->adj_ += adjoint_of_an_element<Of>(result_adjoints_[i], x_vars[i].vi_->val_, result_values_[i]);
                        }
                  }
            } else if (x_nodes != nullptr) {
                  for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                        const long e = std::min(rows_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              x_nodes[i]->adj_ += adjoint_of_an_element<Of>(result_adjoints_[i], x_nodes[i]->val_, result_values_[i]);
                        }
                  }
            } else {
                  for (long s = 0; s < rows_; s += rows_of_a_chunk_) {
                        const long e = std::min(rows_, s + rows_of_a_chunk_);
                        for (long i = s; i < e; i++) {
                              x_.add_to_the_adjoint(i, adjoint_of_an_element<Of>(result_adjoints_[i], x_.value(i), result_values_[i]));
                        }
                  }
            }

      }

};

template <typename T>
bool elementwise_runs_by_chunks(const T& x) {

      //// (test switch, read once per process: with NICO_ELEMENTWISE_THROUGH_THE_ENGINES_OPERATIONS set, this route is
      ////  not taken, so the call goes on to every_call_taken, the engine's operation pool; to measure whether that
      ////  route keeps less of the whole result's values and adjoints over the gradient than this one does)
      static const bool through_the_engines_operations =
            std::getenv("NICO_ELEMENTWISE_THROUGH_THE_ENGINES_OPERATIONS") != nullptr;
      if (through_the_engines_operations) return false;
      if constexpr (stan::is_eigen_col_vector<T>::value && stan::is_var<stan::value_type_t<T>>::value
                    && std::is_same<std::decay_t<T>, stan::plain_type_t<T>>::value) {
            const long R = static_cast<long>(x.size());
            //// (cut EF_HELD1, of 4be88fe1's catch: a column that holds a computed engine operation (not a read of the
            ////  nuisance block, not a read of the parameters, not an elementwise of an operand made here) is left to
            ////  every_call_taken, the engine's chunked route, instead of this route's values and adjoints of R; the leaf
            ////  reads keep this route)
            namespace ac = ::nico::auto_chunking;
            //// (cut EF_HELD1b, of 4be88fe1's Bug #5: inside an open c09 loop chunk this route is not taken, the call goes
            ////  on to every_call_taken, as the held routes' open-chunk test (weibull_lcdf.hpp EX1b))
            if (::nico::made_once_per_chain::this_thread_has_a_chain() && (ac::c09_chunk_active_of_this_chain() & 1) != 0) return false;
            const auto& storage_of_x = ac::storage_of(const_cast<std::decay_t<T>&>(x));
            if (storage_of_x.nico_holds_an_operation()) {
                  const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(storage_of_x.nico_operation()) - 1];
                  //// (cut EF_HELD1b: a read of the nuisance block counts as a leaf only when its values lie inside the block
                  ////  itself, the range test of max.hpp:24-31; a column held with reads_the_nuisance_block set over another
                  ////  store (hold_an_arena_column_with_adjoints) is a computed operation, left to every_call_taken)
                  const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                  const bool reads_the_real_block = op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr
                                                    && block != nullptr && block->values != nullptr && block->size > 0
                                                    && op.nuisance_values >= block->values && op.nuisance_values < block->values + block->size;
                  const bool a_leaf = reads_the_real_block || is_a_read_of_the_parameters(op) || op.forward == &forward_of_an_elementwise_of_an_operand;
                  if (!a_leaf) return false;
            }
            return R > 0 && runs_by_chunks(R) && ::nico::auto_chunking::rows_are_cut(R) && rows_are_read_by_chunks(x);
      } else {
            return false;
      }

}

//// (Of: the name's maths, static double value(double x) and static double partial(double x, double value), both
////  Stan's own scalar maths of that name)
template <typename Of, typename T>
stan::plain_type_t<T> elementwise_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T>() + 16);
      //// (A/B test switch, read once per process: with NICO_ELEMENTWISE_RESULT_AT_FULL_N set, the route before the
      ////  record of the result, word for word: the result's values and adjoints in the store, and its node; the
      ////  result below then holds that instead of the record)
      //// (the A/B on the six-functions model on the laptop: the record was slower at both N, 0.0673 against 0.0433 s an
      ////  iteration at 14355 and 0.3215 against 0.2518 at 71775, with the same sealed-gradient memory, so the route
      ////  before it is the default; the record only with NICO_ELEMENTWISE_RESULT_AS_A_RECORD set)
      static const bool the_result_at_full_N = std::getenv("NICO_ELEMENTWISE_RESULT_AS_A_RECORD") == nullptr;
      std::uintptr_t held_at_full_N = 0;
      if (the_result_at_full_N) {
            //// (kind 1: the partial is taken in the reverse from the row's x and value (:20-21), so x takes no partials
            ////  store of R, as the record below takes none)
            operand_run_by_chunks x_at_full_N = operand_of(x, R, 1);
            double* const result_values = ac::numbers_of_the_evaluation(R);
            double* const result_adjoints = ac::numbers_of_the_evaluation(R);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  const long n = e - s;
                  fill_the_rows_of(x_at_full_N, x, s, n);
                  //// (the chunk's values as Stan's own body reads them, values_of_the_chunk: one Map in place (an arena
                  ////  column at stride 1) or the operand's piece of the one workspace, taken once a chunk, so no element
                  ////  pays value()'s tests)
                  const auto x_of_the_chunk = values_of_the_chunk(x_at_full_N, x, s, n);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(result_adjoints + s, n).setZero();
                  if constexpr (of_has_value_chunk<Of>::value
                                && (stan::is_stan_scalar<std::decay_t<T>>::value == false)) {
                        Of::value_chunk(x_of_the_chunk.data(), result_values + s, n);
                  } else {
                        for (long i = 0; i < n; i += 1L) {
                              result_values[s + i] = Of::value(x_of_the_chunk[i]);
                        }
                  }
            }
            if constexpr (!of_has_no_partial<Of>::value) {
                  (void)(new node_of_an_elementwise_function_run_by_chunks<Of>(x_at_full_N, result_values, result_adjoints,
                                                                              R, rows_of_a_chunk));
            }
            held_at_full_N = ac::hold_an_arena_column_with_adjoints(result_values, result_adjoints, R, 1);
      }
      //// (x's record, kind 1: no store of partials. A plain column of vars, not the nuisance block and not a read of
      ////  the parameters, still keeps x's node pointers in the store, 8 bytes an element, as stock keeps x's varis; a
      ////  read of the block or of the parameters keeps none)
      //// (built only when the result is not already held at full N: built anyway, it was a second operand_of(x, R, 1),
      ////  a second pass over every chunk of x and two records in the store at every gradient, none of them read, and
      ////  for a held operand with a replay a second node_that_replays_a_held_operand)
      if (held_at_full_N == 0) {
      operand_run_by_chunks x_o = operand_of(x, R, 1);
      for (long s = 0; s < R; s += rows_of_a_chunk) fill_the_rows_of(x_o, x, s, std::min(R, s + rows_of_a_chunk) - s);
      //// (the two records in the store of the evaluation, so they live until the reverse, as
      ////  node_of_a_function_run_by_chunks keeps its records: x's, and the function's of it. No values or adjoints of
      ////  the result are kept: each reader works them out a chunk at a time through the record)
      const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                         / sizeof(double));
      operand_run_by_chunks* const records
          = reinterpret_cast<operand_run_by_chunks*>(ac::numbers_of_the_evaluation(2 * numbers_of_a_record));
      ::new (static_cast<void*>(records)) operand_run_by_chunks(x_o);
      operand_run_by_chunks f_o;
      f_o.is_a_column = true;
      f_o.has_vars = true;
      f_o.of_operand = records;
      f_o.value_of = &Of::value;
      f_o.partial_of = &Of::partial;
      //// (cut EW1: the function's own stock line for the record's readers, when it gives one)
      if constexpr (of_has_its_own_adjoint<Of>::value) {
            f_o.adjoint_of = &adjoint_of_an_element<Of>;
      }
      ::new (static_cast<void*>(records + 1)) operand_run_by_chunks(f_o);
      held_at_full_N = hold_an_elementwise_of_an_operand(records + 1, R);
      }
      stan::plain_type_t<T> result;
      ac::storage_of(result).nico_hold(held_at_full_N, R);
      return result;

}

////
//// ---- The same route for a var_value matrix (Stan's var<Matrix>: one node holding every value and adjoint), in place
//// ---- of the old route of the rev/fun files with a fixed width of 32 elements and two whole arena results made in the
//// ---- call (removed 25 Nov). The same structs of functions/<name>.hpp give Stan's own scalar maths; the elements run
//// ---- chunk by chunk at the chunk size of the one calculator (rows_of_a_chunk_by_the_calculator, chunk_size_of); the
//// ---- result's values and adjoints sit in the store of the evaluation made once (numbers_of_the_evaluation), the
//// ---- var_value's node made over them (its two matrices are views of a Map, nothing copied, nothing on the arena).
//// ---- Its reverse adds the result's adjoint times each element's partial into the operand's adjoints, chunk by chunk.
////
template <typename T>
bool var_matrix_runs_by_chunks(const T& x) {

      using D = std::decay_t<T>;
      if constexpr (stan::is_var_matrix<D>::value) {
            if (!runs_by_chunks(static_cast<long>(x.size()))) return false;
            using M = typename values_of_a_var_matrix<D>::type;
            if constexpr (std::is_same<D, stan::math::var_value<M>>::value) {
                  return true;
            } else {
                  //// (a view of a var_value matrix, not one plain block: no Stan's whole-size body during sampling, his
                  ////  rules B03 / G04)
                  throw std::domain_error(
                      "auto-chunking: a view of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
            }
      } else {
            (void)x;
            return false;
      }

}

//// (the result: its values and adjoints in two pieces of the store of the evaluation, the var_value's node made over
////  them: vari_value's two matrices are made from the Maps by arena_matrix(const Map&), a view, nothing copied)
template <typename M>
inline stan::math::var_value<M> var_matrix_over_two_stores_of_the_evaluation(double* values,
                                                                           double* adjoints,
                                                                           const long rows,
                                                                           const long cols) {

      using map_t = Eigen::Map<M>;
      return stan::math::var_value<M>(
          new stan::math::vari_value<M>(map_t(values, rows, cols), map_t(adjoints, rows, cols)));

}
inline double* numbers_in_the_store_of_the_evaluation(const long n) {

      return ::nico::auto_chunking::numbers_of_the_evaluation(n);

}
template <typename M>
stan::math::var_value<M> var_matrix_in_the_store_of_the_evaluation(const long rows,
                                                                  const long cols,
                                                                  double*& values,
                                                                  double*& adjoints) {

      namespace ac = ::nico::auto_chunking;
      const long R = rows * cols;
      values = ac::numbers_of_the_evaluation(R);
      adjoints = ac::numbers_of_the_evaluation(R);
      double* const a = adjoints;
      ac::for_each_chunk(R, [a](const long b, const long len) {
            for (long i = b; i < b + len; i++) a[i] = 0.0;
      });
      return var_matrix_over_two_stores_of_the_evaluation<M>(values, adjoints, rows, cols);

}

template <typename Of, typename T>
stan::math::var_value<stan::plain_type_t<T>> var_matrix_elementwise_by_chunks(const stan::math::var_value<T>& a) {

      namespace ac = ::nico::auto_chunking;
      using M = stan::plain_type_t<T>;
      const long R = static_cast<long>(a.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 32);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      const double* const x = a.val().data();
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long chunk_len = e - s;
            Eigen::Map<Eigen::Array<double, -1, 1>>(result_adjoints + s, chunk_len).setZero();
            if constexpr (of_has_value_chunk<Of>::value) {
                  Of::value_chunk(x + s, result_values + s, chunk_len);
            } else {
                  for (long i = s; i < e; i += 1L) {
                        result_values[i] = Of::value(x[i]);
                  }
            }
      }
      stan::math::var_value<M> result
          = var_matrix_over_two_stores_of_the_evaluation<M>(result_values, result_adjoints, a.rows(), a.cols());
      if constexpr (of_has_no_partial<Of>::value == false) {
            stan::math::reverse_pass_callback([a, result_values, result_adjoints, R, rows_of_a_chunk]() mutable {
                  const double* const x_of_the_reverse = a.val().data();
                  double* const d = a.adj().data();
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long e = std::min(R, s + rows_of_a_chunk);
                        const long chunk_len = e - s;
                        if constexpr (of_has_adjoint_chunk<Of>::value
                                      && (of_has_its_own_var_value_adjoint<Of>::value == false)) {
                              Of::adjoint_chunk(result_adjoints + s,
                                                x_of_the_reverse + s,
                                                result_values + s,
                                                d + s,
                                                chunk_len,
                                                false);
                        } else {
                              for (long i = s; i < e; i += 1L) {
                                    //// (cut EW4: stock's var_value arm's own line where the name gives one)
                                    // d[i] += adjoint_of_an_element<Of>(result_adjoints[i], x_of_the_reverse[i], result_values[i]);
                                    d[i] += adjoint_of_a_var_value_element<Of>(result_adjoints[i], x_of_the_reverse[i], result_values[i]);
                              }
                        }
                  }
            });
      }
      return result;

}

//// One operand of a function of a pair with a var_value matrix: a var_value matrix (its values and adjoints where they
//// are), a plain matrix of numbers (its numbers copied into the store of the evaluation chunk by chunk, as the reverse
//// reads them after the caller's matrix may be gone, as Stan's own body copies it to the arena), a column of vars (the
//// one operand of the column route, operand_of: a read of the nuisance block or of the parameters where it is, else its
//// nodes in the store of the evaluation), a var or a number
struct operand_of_a_var_matrix_pair {

      bool is_a_column = false;
      bool has_vars = false;
      double number = 0.0;
      stan::math::vari* node = nullptr;
      double* values = nullptr;
      double* adjoints = nullptr;
      bool is_a_column_of_vars = false;
      operand_run_by_chunks column_of_vars;

      __attribute__((always_inline)) inline double value(const long i) const {

            if (is_a_column_of_vars) return column_of_vars.value(i);
            return is_a_column ? values[i] : number;

      }
      __attribute__((always_inline)) inline void add_to_the_adjoint(const long i,
                                                                    const double d) const {

            if (is_a_column_of_vars) {
                  column_of_vars.add_to_the_adjoint(i, d);
            } else {
                  adjoints[i] += d;
            }

      }

};
template <typename X>
inline operand_of_a_var_matrix_pair operand_of_a_var_matrix_pair_of(const X& x,
                                                                     const long R,
                                                                     const bool keep_numbers_in_store) {

      using D = std::decay_t<X>;
      operand_of_a_var_matrix_pair o;
      if constexpr (stan::is_var_matrix<D>::value) {
            o.is_a_column = true;
            o.has_vars = true;
            o.values = const_cast<double*>(x.val().data());
            o.adjoints = x.adj().data();
      } else if constexpr (stan::is_eigen<D>::value && stan::is_var<stan::value_type_t<D>>::value) {
            o.is_a_column = true;
            o.has_vars = true;
            o.is_a_column_of_vars = true;
            //// (cut VP1: kind 1, read only by value(i) and add_to_the_adjoint, never by its partials, so no R-long
            ////  partials store is made)
            o.column_of_vars = operand_of(x, R, 1);
      } else if constexpr (stan::is_eigen<D>::value) {
            o.is_a_column = true;
            o.values = keep_numbers_in_store ? ::nico::auto_chunking::numbers_of_the_evaluation(R)
                                             : const_cast<double*>(x.data());
      } else if constexpr (stan::is_var<D>::value) {
            o.has_vars = true;
            o.number = x.val();
            o.node = x.vi_;
      } else {
            o.number = static_cast<double>(x);
      }
      return o;

}
//// (elements [s, e) of a matrix of numbers into its store, in the chunk that reads them)
template <typename X>
inline void fill_the_rows_of_a_var_matrix_pair(operand_of_a_var_matrix_pair& o,
                                               const X& x,
                                               const long s,
                                               const long e) {

      using D = std::decay_t<X>;
      if constexpr (stan::is_eigen<D>::value && stan::is_var<stan::value_type_t<D>>::value) {
            fill_the_rows_of(o.column_of_vars, x, s, e - s);
      } else if constexpr (stan::is_eigen<D>::value && !stan::is_var_matrix<D>::value) {
            const double* const first = x.data();
            if (o.values != first && e > s) {
                  std::memcpy(o.values + s, first + s, static_cast<std::size_t>(e - s) * sizeof(double));
            }
      } else {
            (void)o;
            (void)x;
            (void)s;
            (void)e;
      }

}
template <typename X>
constexpr bool is_an_operand_of_a_var_matrix_pair() {

      using D = std::decay_t<X>;
      if constexpr (stan::is_var_matrix<D>::value) {
            using M = typename values_of_a_var_matrix<D>::type;
            return std::is_same<D, stan::math::var_value<M>>::value;
      } else if constexpr (stan::is_eigen<D>::value && stan::is_var<stan::value_type_t<D>>::value) {
            //// (a column of vars: the column route's own operand)
            return std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value;
      } else if constexpr (stan::is_eigen<D>::value) {
            //// (cut EM1: also a Map of a plain column-major matrix or vector of numbers with the default stride, as stanc
            ////  passes data, one contiguous block read through x.data() at fill_the_rows_of_a_var_matrix_pair, as a
            ////  plain matrix is)
            constexpr bool column_major_or_a_vector
                = !static_cast<bool>(stan::plain_type_t<D>::IsRowMajor && stan::plain_type_t<D>::RowsAtCompileTime != 1);
            return std::is_arithmetic<stan::value_type_t<D>>::value
                   && (std::is_same<D, stan::plain_type_t<D>>::value
                       || (column_major_or_a_vector
                           && (std::is_same<D, Eigen::Map<stan::plain_type_t<D>>>::value
                               || std::is_same<D, Eigen::Map<const stan::plain_type_t<D>>>::value)));
      } else {
            return stan::is_stan_scalar<D>::value;
      }

}
template <typename X>
inline bool operand_of_a_var_matrix_pair_is_read_by_chunks(const X& x) {

      using D = std::decay_t<X>;
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            return rows_are_read_by_chunks(x);
      } else {
            (void)x;
            return true;
      }

}
template <typename X>
inline long elements_of_an_operand_of_a_var_matrix_pair(const X& x) {

      if constexpr (stan::is_stan_scalar<std::decay_t<X>>::value) {
            (void)x;
            return -1;
      } else {
            return static_cast<long>(x.size());
      }

}
template <typename A, typename B>
bool var_matrix_pair_runs_by_chunks(const A& a,
                                    const B& b) {

      const long ra = elements_of_an_operand_of_a_var_matrix_pair(a);
      const long rb = elements_of_an_operand_of_a_var_matrix_pair(b);
      const long R = ra >= 0 ? ra : rb;
      if (!runs_by_chunks(R)) return false;
      if constexpr (is_an_operand_of_a_var_matrix_pair<A>() && is_an_operand_of_a_var_matrix_pair<B>()) {
            if (operand_of_a_var_matrix_pair_is_read_by_chunks(a) && operand_of_a_var_matrix_pair_is_read_by_chunks(b)) {
                  return true;
            }
            throw std::domain_error(
                "auto-chunking: a function of a pair with a var_value matrix and a vector the engine holds for another "
                "operation, bigger than min(50, chunk_size), cannot run by chunks yet");
      } else {
            //// (a view of a var_value matrix or an expression of numbers: no Stan's whole-size body during sampling,
            ////  his rules B03 / G04)
            throw std::domain_error(
                "auto-chunking: a function of a pair with a view of a var_value matrix or an expression bigger than "
                "min(50, chunk_size) cannot run by chunks yet");
      }

}

//// (cut PR3: the name's own adds, of_gives_stans_own_adds, declared here and defined with its default in
////  functions/elementwise_function_of_a_pair_run_by_chunks.hpp, read before any instantiation; and whether stock adds
////  b's adjoint once, as the sum over a divided by b, when b is one parameter of a var_value call (lmultiply,
////  multiply_log))
template <typename Of, typename>
struct of_gives_stans_own_adds;
//// (cut PR4: the name's own adds of its both-parameters arm, declared here and defined in the same pair file)
template <typename Of, typename>
struct of_gives_stans_own_pair_adds;
template <typename Of, typename = void>
struct of_b_of_one_var_divides_the_sum : std::false_type {};
template <typename Of>
struct of_b_of_one_var_divides_the_sum<Of, std::void_t<decltype(Of::b_of_one_var_divides_the_sum)>>
    : std::bool_constant<Of::b_of_one_var_divides_the_sum> {};
struct operator_addition_run_by_chunks;
struct operator_subtraction_run_by_chunks;
template <typename Of>
struct of_reverse_needs_values : std::true_type {};
template <>
struct of_reverse_needs_values<operator_addition_run_by_chunks> : std::false_type {};
template <>
struct of_reverse_needs_values<operator_subtraction_run_by_chunks> : std::false_type {};
template <typename Of>
struct of_is_direct_add : std::false_type {};
template <>
struct of_is_direct_add<operator_addition_run_by_chunks> : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_value_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_value_chunk<
    Of,
    std::void_t<decltype(Of::value_chunk_vv(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L)),
                decltype(Of::value_chunk_vs(static_cast<const double*>(nullptr), 0.0, static_cast<double*>(nullptr), 0L)),
                decltype(Of::value_chunk_sv(0.0, static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L))>>
    : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_adjoint_col_col_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_adjoint_col_col_chunk<
    Of,
    std::void_t<decltype(Of::adjoint_a_chunk_vv(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L, false)),
                decltype(Of::adjoint_b_chunk_vv(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L, false))>>
    : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_adjoint_col_scalar_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_adjoint_col_scalar_chunk<
    Of,
    std::void_t<decltype(Of::adjoint_a_chunk_vs(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), 0.0, static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L, false))>>
    : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_adjoint_scalar_col_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_adjoint_scalar_col_chunk<
    Of,
    std::void_t<decltype(Of::adjoint_b_chunk_sv(static_cast<const double*>(nullptr), 0.0, static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0L, false))>>
    : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_adjoint_scalar_a_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_adjoint_scalar_a_chunk<
    Of,
    std::void_t<decltype(Of::adjoint_scalar_a_chunk_sv(static_cast<const double*>(nullptr), 0.0, static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), 0L))>>
    : std::true_type {};

template <typename Of, typename = void>
struct vm_of_has_pair_adjoint_scalar_b_chunk : std::false_type {};
template <typename Of>
struct vm_of_has_pair_adjoint_scalar_b_chunk<
    Of,
    std::void_t<decltype(Of::adjoint_scalar_b_chunk_vs(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), 0.0, static_cast<const double*>(nullptr), 0L))>>
    : std::true_type {};

template <typename Of, typename A, typename B>
stan::math::var_value<values_of_the_result_of_a_pair_t<A, B>> var_matrix_elementwise_of_a_pair_by_chunks(const A& a,
                                                                                                         const B& b) {

      namespace ac = ::nico::auto_chunking;
      using M = values_of_the_result_of_a_pair_t<A, B>;
      const long ra = elements_of_an_operand_of_a_var_matrix_pair(a);
      const long R = ra >= 0 ? ra : elements_of_an_operand_of_a_var_matrix_pair(b);
      long rows = 0;
      long cols = 0;
      if constexpr (stan::is_var_matrix<std::decay_t<A>>::value) {
            rows = a.rows();
            cols = a.cols();
      } else {
            rows = b.rows();
            cols = b.cols();
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, 48);
      constexpr bool keep_numbers = of_reverse_needs_values<Of>::value;
      operand_of_a_var_matrix_pair a_o = operand_of_a_var_matrix_pair_of(a, R, keep_numbers);
      operand_of_a_var_matrix_pair b_o = operand_of_a_var_matrix_pair_of(b, R, keep_numbers);
      double* const result_values = ac::numbers_of_the_evaluation(R);
      if constexpr (of_is_direct_add<Of>::value) {
            const bool a_direct = a_o.is_a_column && a_o.has_vars && !a_o.is_a_column_of_vars && a_o.adjoints != nullptr
                                  && !b_o.has_vars;
            const bool b_direct = b_o.is_a_column && b_o.has_vars && !b_o.is_a_column_of_vars && b_o.adjoints != nullptr
                                  && !a_o.has_vars;
            if (a_direct || b_direct) {
                  for (long s = 0; s < R; s += rows_of_a_chunk) {
                        const long e = std::min(R, s + rows_of_a_chunk);
                        fill_the_rows_of_a_var_matrix_pair(a_o, a, s, e);
                        fill_the_rows_of_a_var_matrix_pair(b_o, b, s, e);
                        const long len = e - s;
                        if constexpr (vm_of_has_pair_value_chunk<Of>::value) {
                              if (len > 0 && a_o.is_a_column_of_vars == false && b_o.is_a_column_of_vars == false) {
                                    if (a_o.is_a_column && b_o.is_a_column && a_o.values != nullptr && b_o.values != nullptr) {
                                          Of::value_chunk_vv(a_o.values + s, b_o.values + s, result_values + s, len);
                                          continue;
                                    } else if (a_o.is_a_column && b_o.is_a_column == false && a_o.values != nullptr) {
                                          Of::value_chunk_vs(a_o.values + s, b_o.number, result_values + s, len);
                                          continue;
                                    } else if (a_o.is_a_column == false && b_o.is_a_column && b_o.values != nullptr) {
                                          Of::value_chunk_sv(a_o.number, b_o.values + s, result_values + s, len);
                                          continue;
                                    }
                              }
                        }
                        for (long i = s; i < e; i += 1L) {
                              result_values[i] = Of::value(a_o.value(i), b_o.value(i));
                        }
                  }
                  double* const shared_adjoints = a_direct ? a_o.adjoints : b_o.adjoints;
                  return var_matrix_over_two_stores_of_the_evaluation<M>(result_values, shared_adjoints, rows, cols);
            }
      }
      double* const result_adjoints = ac::numbers_of_the_evaluation(R);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            fill_the_rows_of_a_var_matrix_pair(a_o, a, s, e);
            fill_the_rows_of_a_var_matrix_pair(b_o, b, s, e);
            const long len = e - s;
            if (len > 0) {
                  std::memset(result_adjoints + s, 0, static_cast<std::size_t>(len) * sizeof(double));
            }
            if constexpr (vm_of_has_pair_value_chunk<Of>::value) {
                  if (len > 0 && a_o.is_a_column_of_vars == false && b_o.is_a_column_of_vars == false) {
                        if (a_o.is_a_column && b_o.is_a_column && a_o.values != nullptr && b_o.values != nullptr) {
                              Of::value_chunk_vv(a_o.values + s, b_o.values + s, result_values + s, len);
                              continue;
                        } else if (a_o.is_a_column && b_o.is_a_column == false && a_o.values != nullptr) {
                              Of::value_chunk_vs(a_o.values + s, b_o.number, result_values + s, len);
                              continue;
                        } else if (a_o.is_a_column == false && b_o.is_a_column && b_o.values != nullptr) {
                              Of::value_chunk_sv(a_o.number, b_o.values + s, result_values + s, len);
                              continue;
                        }
                  }
            }
            for (long i = s; i < e; i += 1L) {
                  result_values[i] = Of::value(a_o.value(i), b_o.value(i));
            }
      }
      stan::math::var_value<M> result
          = var_matrix_over_two_stores_of_the_evaluation<M>(result_values, result_adjoints, rows, cols);
      //// (the two operands, as the forward left them, in the store of the evaluation, as elementwise_by_chunks keeps its
      ////  records above: the reverse's closure holds two pointers to them. Held in the closure by value, the two
      ////  operands (248 bytes each) made the closure's node 536 bytes on Stan's arena, 67 elements, which the
      ////  container rule stops; now the node is 56 bytes, 7 elements)
      const long numbers_of_an_operand = static_cast<long>((sizeof(operand_of_a_var_matrix_pair) + sizeof(double) - 1)
                                                           / sizeof(double));
      operand_of_a_var_matrix_pair* const operands
          = reinterpret_cast<operand_of_a_var_matrix_pair*>(ac::numbers_of_the_evaluation(2 * numbers_of_an_operand));
      ::new (static_cast<void*>(operands)) operand_of_a_var_matrix_pair(a_o);
      ::new (static_cast<void*>(operands + 1)) operand_of_a_var_matrix_pair(b_o);
      const operand_of_a_var_matrix_pair* const a_kept = operands;
      const operand_of_a_var_matrix_pair* const b_kept = operands + 1;
      // stan::math::reverse_pass_callback([a_o, b_o, result_values, result_adjoints, R, rows_of_a_chunk]() mutable {
      stan::math::reverse_pass_callback([a_kept, b_kept, result_values, result_adjoints, R, rows_of_a_chunk]() {
            const operand_of_a_var_matrix_pair& a_o = *a_kept;
            const operand_of_a_var_matrix_pair& b_o = *b_kept;
            double sum_of_a = 0.0;
            double sum_of_b = 0.0;
            constexpr bool needs_vals = of_reverse_needs_values<Of>::value;
            const bool a_has_vals = (needs_vals == false) || (a_o.values != nullptr);
            const bool b_has_vals = (needs_vals == false) || (b_o.values != nullptr);
            const bool plain_pair = (a_o.is_a_column_of_vars == false) && (b_o.is_a_column_of_vars == false);
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  const long len = e - s;
                  if (len <= 0) continue;
                  if (plain_pair) {
                        const double* const av_ptr = (needs_vals && a_o.values != nullptr) ? (a_o.values + s) : static_cast<const double*>(nullptr);
                        const double* const bv_ptr = (needs_vals && b_o.values != nullptr) ? (b_o.values + s) : static_cast<const double*>(nullptr);
                        if constexpr (vm_of_has_pair_adjoint_col_col_chunk<Of>::value) {
                              if (a_o.is_a_column && b_o.is_a_column && a_has_vals && b_has_vals) {
                                    if (a_o.has_vars && b_o.has_vars && a_o.adjoints != nullptr && b_o.adjoints != nullptr) {
                                          Of::adjoint_a_chunk_vv(result_adjoints + s, av_ptr, bv_ptr, result_values + s,
                                                                 a_o.adjoints + s, len, false);
                                          Of::adjoint_b_chunk_vv(result_adjoints + s, av_ptr, bv_ptr, result_values + s,
                                                                 b_o.adjoints + s, len, false);
                                          continue;
                                    } else if (a_o.has_vars && b_o.has_vars == false && a_o.adjoints != nullptr) {
                                          Of::adjoint_a_chunk_vv(result_adjoints + s, av_ptr, bv_ptr, result_values + s,
                                                                 a_o.adjoints + s, len, false);
                                          continue;
                                    } else if (a_o.has_vars == false && b_o.has_vars && b_o.adjoints != nullptr) {
                                          Of::adjoint_b_chunk_vv(result_adjoints + s, av_ptr, bv_ptr, result_values + s,
                                                                 b_o.adjoints + s, len, false);
                                          continue;
                                    }
                              }
                        }
                        if (a_o.is_a_column && b_o.is_a_column == false && a_has_vals) {
                              if constexpr (vm_of_has_pair_adjoint_col_scalar_chunk<Of>::value
                                            && vm_of_has_pair_adjoint_scalar_b_chunk<Of>::value
                                            && of_b_of_one_var_divides_the_sum<Of>::value == false) {
                                    if (a_o.has_vars && b_o.has_vars && a_o.adjoints != nullptr) {
                                          Of::adjoint_a_chunk_vs(result_adjoints + s, av_ptr, b_o.number, result_values + s,
                                                                 a_o.adjoints + s, len, false);
                                          sum_of_b += Of::adjoint_scalar_b_chunk_vs(result_adjoints + s, av_ptr, b_o.number,
                                                                                    result_values + s, len);
                                          continue;
                                    }
                              }
                              if constexpr (vm_of_has_pair_adjoint_col_scalar_chunk<Of>::value) {
                                    if (a_o.has_vars && b_o.has_vars == false && a_o.adjoints != nullptr) {
                                          Of::adjoint_a_chunk_vs(result_adjoints + s, av_ptr, b_o.number, result_values + s,
                                                                 a_o.adjoints + s, len, false);
                                          continue;
                                    }
                              }
                              if constexpr (vm_of_has_pair_adjoint_scalar_b_chunk<Of>::value
                                            && of_b_of_one_var_divides_the_sum<Of>::value == false) {
                                    if (a_o.has_vars == false && b_o.has_vars) {
                                          sum_of_b += Of::adjoint_scalar_b_chunk_vs(result_adjoints + s, av_ptr, b_o.number,
                                                                                    result_values + s, len);
                                          continue;
                                    }
                              }
                        }
                        if (a_o.is_a_column == false && b_o.is_a_column && b_has_vals) {
                              if constexpr (vm_of_has_pair_adjoint_scalar_col_chunk<Of>::value
                                            && vm_of_has_pair_adjoint_scalar_a_chunk<Of>::value) {
                                    if (a_o.has_vars && b_o.has_vars && b_o.adjoints != nullptr) {
                                          sum_of_a += Of::adjoint_scalar_a_chunk_sv(result_adjoints + s, a_o.number, bv_ptr,
                                                                                    result_values + s, len);
                                          Of::adjoint_b_chunk_sv(result_adjoints + s, a_o.number, bv_ptr, result_values + s,
                                                                 b_o.adjoints + s, len, false);
                                          continue;
                                    }
                              }
                              if constexpr (vm_of_has_pair_adjoint_scalar_col_chunk<Of>::value) {
                                    if (a_o.has_vars == false && b_o.has_vars && b_o.adjoints != nullptr) {
                                          Of::adjoint_b_chunk_sv(result_adjoints + s, a_o.number, bv_ptr, result_values + s,
                                                                 b_o.adjoints + s, len, false);
                                          continue;
                                    }
                              }
                              if constexpr (vm_of_has_pair_adjoint_scalar_a_chunk<Of>::value) {
                                    if (a_o.has_vars && b_o.has_vars == false) {
                                          sum_of_a += Of::adjoint_scalar_a_chunk_sv(result_adjoints + s, a_o.number, bv_ptr,
                                                                                    result_values + s, len);
                                          continue;
                                    }
                              }
                        }
                  }
                  for (long i = s; i < e; i += 1L) {
                        const double av = of_reverse_needs_values<Of>::value ? a_o.value(i) : 0.0;
                        const double bv = of_reverse_needs_values<Of>::value ? b_o.value(i) : 0.0;
                        const double r = result_adjoints[i];
                        if constexpr (of_gives_stans_own_pair_adds<Of, void>::value) {
                              //// (cut PR4: both operands hold parameters: the name's own adds of its both-parameters
                              ////  arm, adj_val = adj * value first, as stock's)
                              if (a_o.has_vars && b_o.has_vars) {
                                    double da = 0.0;
                                    double db = 0.0;
                                    Of::adjoints_of_a_and_b(r, av, bv, result_values[i], da, db);
                                    if (a_o.is_a_column) {
                                          a_o.add_to_the_adjoint(i, da);
                                    } else {
                                          sum_of_a += da;
                                    }
                                    if (b_o.is_a_column) {
                                          b_o.add_to_the_adjoint(i, db);
                                    } else {
                                          sum_of_b += db;
                                    }
                                    continue;
                              }
                        }
                        if (a_o.has_vars) {
                              //// (cut PR3 (i): the name's own add when it gives one, else r times its partial)
                              double d;
                              if constexpr (of_gives_stans_own_adds<Of, void>::value) {
                                    d = Of::adjoint_of_a(r, av, bv, result_values[i]);
                              } else {
                                    d = r * Of::partial_of_a(av, bv, result_values[i]);
                              }
                              if (a_o.is_a_column) {
                                    a_o.add_to_the_adjoint(i, d);
                              } else {
                                    sum_of_a += d;
                              }
                        }
                        if (b_o.has_vars) {
                              if constexpr (of_b_of_one_var_divides_the_sum<Of>::value) {
                                    //// (cut PR3 (ii): b one parameter, stock's (res.adj() * a.val()).sum() / b.val():
                                    ////  the sum of r * a here, divided once below)
                                    if (b_o.is_a_column == false) {
                                          sum_of_b += r * av;
                                          continue;
                                    }
                              }
                              double d;
                              if constexpr (of_gives_stans_own_adds<Of, void>::value) {
                                    d = Of::adjoint_of_b(r, av, bv, result_values[i]);
                              } else {
                                    d = r * Of::partial_of_b(av, bv, result_values[i]);
                              }
                              if (b_o.is_a_column) {
                                    b_o.add_to_the_adjoint(i, d);
                              } else {
                                    sum_of_b += d;
                              }
                        }
                  }
            }
            if (a_o.has_vars && !a_o.is_a_column) a_o.node->adj_ += sum_of_a;
            if (b_o.has_vars && !b_o.is_a_column) {
                  if constexpr (of_b_of_one_var_divides_the_sum<Of>::value) {
                        b_o.node->adj_ += sum_of_b / b_o.value(0);
                  } else {
                        b_o.node->adj_ += sum_of_b;
                  }
            }
      });
      return result;

}

//// ---- A matrix of vars the engine holds in columns or rows, in a function of a pair (e.g. A + I_N, A held by the
//// ---- deserializer, I_N a plain matrix of numbers, which stopped at operator_addition.hpp:222). The held matrix is read once through the held reader, matrix_operand_of
//// ---- (read_a_matrix_held_in_columns_or_rows; in loop 2 its own node, made before this one, gives the matrix's vars
//// ---- their adjoints), as a var_value matrix over its values and adjoints (var_matrix_over_two_stores_of_the_evaluation
//// ---- above: Maps, nothing copied); then the var_value pair route above (Stan's own value and partials of the name,
//// ---- chunk by chunk); the result held over its two stores, as functions/add_diag.hpp:180-182 returns its result
//// ---- (Result: the caller's own plain type). Nothing about a model.
template <typename X>
inline bool a_matrix_of_vars_held_in_columns_or_rows(const X& x) {

      if constexpr (std::is_same<std::decay_t<X>, Eigen::Matrix<stan::math::var, -1, -1>>::value) {
            return ::nico::chunked_var::aov_is_held_var_eigen(x);
      } else {
            (void)x;
            return false;
      }

}
//// (the other operand of a held matrix: an operand of the var_value pair route, or a Map of a plain matrix of numbers,
////  as stanc writes data, whose numbers the route copies into its store chunk by chunk through x.data())
template <typename X>
constexpr bool is_an_operand_beside_a_held_matrix() {

      return is_an_operand_of_a_var_matrix_pair<std::decay_t<X>>()
             || std::is_same<std::decay_t<X>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
             || std::is_same<std::decay_t<X>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value;

}
//// (cut FIX-7: pure read-only check mirroring read_a_matrix_held_in_columns_or_rows loop 1 with zero mutation and zero
////  allocations, so an unreadable held matrix yields to every_call_is_taken instead of throwing in
////  var_matrix_view_of_a_held_matrix)
template <typename X>
inline bool a_held_matrix_is_read_by_chunks(const X& x) {

      if constexpr (std::is_same<std::decay_t<X>, ::nico::auto_chunking::var_matrix>::value) {
            namespace ac = ::nico::auto_chunking;
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            const bool in_columns = st.nico_in_columns();
            const bool in_rows = st.nico_in_rows();
            if (in_columns == false && in_rows == false) return false;
            if (ac::is_gp_tagged_storage(st)) return false;
            const long R = static_cast<long>(x.rows());
            const long C = static_cast<long>(x.cols());
            const long lines = in_columns ? C : R;
            const long length = in_columns ? R : C;
            for (long l = 0; l < lines; l++) {
                  const std::uintptr_t h
                      = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
                  if (h == 0) return false;
                  ac::var_vector line;
                  ac::storage_of(line).nico_hold(h, length);
                  if (rows_are_read_by_chunks(line) == false) return false;
            }
            return true;
      } else {
            (void)x;
            return false;
      }

}
template <typename A, typename B>
inline bool held_matrix_pair_runs_by_chunks(const A& a,
                                            const B& b) {

      //// (cut FIX-6c: inside an open c09 loop chunk, yield to every_call_taken as EF_HELD1b / EFP_HELD1 do)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
            return false;
      }
      const bool a_is_held = a_matrix_of_vars_held_in_columns_or_rows(a);
      const bool b_is_held = a_matrix_of_vars_held_in_columns_or_rows(b);
      if (a_is_held == false && b_is_held == false) return false;
      if (a_is_held == false && is_an_operand_beside_a_held_matrix<A>() == false) return false;
      if (b_is_held == false && is_an_operand_beside_a_held_matrix<B>() == false) return false;
      if (a_is_held && a_held_matrix_is_read_by_chunks(a) == false) return false;
      if (b_is_held && a_held_matrix_is_read_by_chunks(b) == false) return false;
      return runs_by_chunks(a_is_held ? elements_of_an_operand_of_a_var_matrix_pair(a)
                                      : elements_of_an_operand_of_a_var_matrix_pair(b));

}
//// (the held matrix as a var_value over its two stores: Maps only, no element of its own; M its plain matrix of numbers)
template <typename M, typename X>
inline auto var_matrix_view_of_a_held_matrix(const X& x) {

      const matrix_operand_run_by_chunks held = matrix_operand_of(x);
      if (!held.held_in_columns_or_rows) {
            throw std::domain_error("auto-chunking: a function of a pair with a matrix the engine holds in columns or rows "
                                    "that its held reader cannot read, bigger than min(50, chunk_size), cannot run by "
                                    "chunks yet");
      }
      //// (adjoints read where the nuisance block keeps its gradient are zeroed and recorded first, as
      ////  csr_extract_w.hpp:88 and rearrangement_run_by_chunks.hpp:171 do; a span outside the block is left as it is)
      if (held.rows * held.cols > 0) {
            ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(held.adjoints, held.rows * held.cols);
      }
      return var_matrix_over_two_stores_of_the_evaluation<M>(const_cast<double*>(held.values), held.adjoints, held.rows,
                                                             held.cols);

}
//// (the pair's var_value result as the caller's plain matrix of vars: held over the result's values and adjoints, the
////  two stores of the evaluation the pair route made, no element of its own)
template <typename Result, typename M>
inline Result held_matrix_over_a_var_matrix(const stan::math::var_value<M>& r) {

      Result out;
      hold_a_matrix_over_two_stores_of_the_evaluation(out, r.vi_->val_.data(), r.vi_->adj_.data(),
                                                      static_cast<long>(r.rows()), static_cast<long>(r.cols()));
      return out;

}
template <typename Result, typename Of, typename A, typename B>
Result held_matrix_elementwise_of_a_pair_by_chunks(const char* name,
                                                   const A& a,
                                                   const B& b) {

      constexpr bool a_is_a_matrix_of_vars = std::is_same<std::decay_t<A>, Result>::value;
      constexpr bool b_is_a_matrix_of_vars = std::is_same<std::decay_t<B>, Result>::value;
      //// (stock's own check of the two sizes, as the caller's Stan body runs it first)
      if constexpr (!stan::is_stan_scalar<std::decay_t<A>>::value && !stan::is_stan_scalar<std::decay_t<B>>::value) {
            stan::math::check_matching_dims(name, "a", a, "b", b);
      }
      //// (held_matrix_pair_runs_by_chunks said yes: each matrix of vars here is held; the other operand is one the
      ////  var_value pair route reads)
      if constexpr (a_is_a_matrix_of_vars && b_is_a_matrix_of_vars) {
            const auto a_view = var_matrix_view_of_a_held_matrix<stan::math::promote_scalar_t<double, Result>>(a);
            const auto b_view = var_matrix_view_of_a_held_matrix<stan::math::promote_scalar_t<double, Result>>(b);
            return held_matrix_over_a_var_matrix<Result>(var_matrix_elementwise_of_a_pair_by_chunks<Of>(a_view, b_view));
      } else if constexpr (a_is_a_matrix_of_vars && is_an_operand_beside_a_held_matrix<B>()) {
            const auto a_view = var_matrix_view_of_a_held_matrix<stan::math::promote_scalar_t<double, Result>>(a);
            return held_matrix_over_a_var_matrix<Result>(var_matrix_elementwise_of_a_pair_by_chunks<Of>(a_view, b));
      } else if constexpr (b_is_a_matrix_of_vars && is_an_operand_beside_a_held_matrix<A>()) {
            const auto b_view = var_matrix_view_of_a_held_matrix<stan::math::promote_scalar_t<double, Result>>(b);
            return held_matrix_over_a_var_matrix<Result>(var_matrix_elementwise_of_a_pair_by_chunks<Of>(a, b_view));
      } else {
            (void)a;
            (void)b;
            throw std::domain_error("auto-chunking: a function of a pair with a held matrix and an operand the var_value "
                                    "pair route does not read cannot run by chunks yet");
      }

}

}  // namespace chunked_functions
}  // namespace nico
