#pragma once
//// One rearrangement, chunk by chunk (the one design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): every
//// element k of the result is one element j of one operand, as Stan's own body copies it (select, sort_asc,
//// sort_desc, sub_col, sub_row, symmetrize_from_lower_tri, symmetrize_from_upper_tri, tail, to_array_1d, to_matrix,
//// to_row_vector, to_vector, transpose, vec_concat: the value of the element is the operand's value; its reverse adds
//// the result's adjoint into the operand's adjoint). Each name's own file gives its index map (k -> the operand and
//// its element j). The result's values, its adjoints and, for every element, the place its adjoint goes (the
//// operand's vari's adjoint, a var_value's adjoint, or the nuisance block's / a store's gradient) sit in the store of
//// the evaluation made once (numbers_of_the_evaluation), filled chunk by chunk at the calculator's chunk length
//// (chunk_size_of); the result holds no element of its own, a handle onto the two stores
//// (hold_an_arena_column_with_adjoints), so the next function reads it row by row with no var per row. One node,
//// made before the result is returned (so its reverse runs after every reader of the result): its reverse adds each
//// element's adjoint into its place, chunk by chunk. Nothing bigger than min(50, chunk_size) is made outside the
//// store of the evaluation.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
#include <algorithm>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// One operand of a rearrangement, as the forward reads it: a number or a var (every element the same), numbers in
//// place, a var_value's values and adjoints, the nuisance block's (or a store's) values and gradient at a stride, or
//// vars in place (a plain buffer of vars, or a read of the parameters), read only in the forward (the places of their
//// adjoints are taken into the store then, so the reverse never reads the caller's buffer)
struct operand_of_a_rearrangement {

      bool has_vars = false;
      bool is_a_scalar = false;
      double number = 0.0;
      stan::math::vari* node = nullptr;
      const double* values = nullptr;
      double* adjoints = nullptr;
      const stan::math::var* vars = nullptr;
      long stride = 1;

      __attribute__((always_inline)) inline double value(const long j) const {

            if (is_a_scalar) return number;
            if (vars != nullptr) return vars[j * stride].vi_->val_;
            return values[j * stride];

      }
      //// (where element j's adjoint is added: its vari's adjoint, or its place in an array of adjoints; none for numbers)
      __attribute__((always_inline)) inline double* place_of_the_adjoint(const long j) const {

            if (!has_vars) return nullptr;
            if (is_a_scalar) return &node->adj_;
            if (vars != nullptr) return &vars[j * stride].vi_->adj_;
            return adjoints + j * stride;

      }

};

//// (an operation the engine holds over two stores, or a read of the parameters: the operand reads it in place)
inline bool read_an_operation_of_the_engine(const std::uintptr_t number,
                                            operand_of_a_rearrangement& o) {

      namespace ac = ::nico::auto_chunking;
      if (number == 0) return false;
      const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(number) - 1];
      if (is_a_read_of_the_parameters(op)) {
            o.vars = op.operands[0].vars;
            o.stride = op.operands[0].stride;
            return true;
      }
      if (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr) {
            o.values = op.nuisance_values;
            o.adjoints = op.nuisance_gradient;
            o.stride = op.nuisance_stride;
            return true;
      }
      return false;

}
inline bool read_the_nuisance_block_at(const std::size_t position,
                                       operand_of_a_rearrangement& o) {

      if ((position & (std::size_t{1} << 60)) != 0) return false;
      auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
      if (block == nullptr) return false;
      //// (cut BC1: a direct write into the block's gradient, bound inside an open loop chunk: piece_07 stops before a
      ////  reverse seeded at a slot)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
            ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
      }
      o.values = block->values + position;
      o.adjoints = block->gradient + position;
      o.stride = 1;
      return true;

}
//// (the operand as the forward reads it; read is false when its elements cannot be read chunk by chunk. cut SM1 part 1:
////  the read alone, without the whole-span zeroing of its adjoints, for a reader that zeroes its own contiguous rows
////  where first written; operand_of_a_rearrangement_of below is this read and then that zeroing, as before)
template <typename X>
inline operand_of_a_rearrangement operand_of_a_rearrangement_unzeroed_of(const X& x,
                                                                         bool& read) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<X>;
      using V = stan::math::var_value<double>;
      operand_of_a_rearrangement o;
      read = true;
      if constexpr (std::is_same<D, double>::value) {
            o.is_a_scalar = true;
            o.number = x;
      } else if constexpr (std::is_same<D, V>::value) {
            o.is_a_scalar = true;
            o.has_vars = true;
            o.number = x.val();
            o.node = x.vi_;
      } else if constexpr (stan::is_var_matrix<D>::value) {
            o.has_vars = true;
            o.values = x.vi_->val_.data();
            o.adjoints = x.vi_->adj_.data();
      } else if constexpr (std::is_same<stan::value_type_t<D>, double>::value) {
            o.values = x.data();
      } else if constexpr (std::is_same<D, std::vector<V>>::value) {
            o.has_vars = true;
            if (ac::is_a_held_array(x)) {
                  if (ac::is_a_nuisance_array(x)) {
                        read = read_the_nuisance_block_at(ac::nuisance_position_of_array(x), o);
                  } else if (ac::is_a_held_op_array(x)) {
                        read = read_an_operation_of_the_engine(ac::operation_of_a_held_array(x), o);
                  } else {
                        read = false;
                  }
            } else {
                  o.vars = x.data();
            }
      } else if constexpr (D::RowsAtCompileTime == 1) {
            //// (a row of vars, Eigen's row storage of NicoStan)
            o.has_vars = true;
            const auto& st = reinterpret_cast<const Eigen::DenseStorage<V, -1, 1, -1, Eigen::RowMajor>&>(x);
            if (st.nico_waits()) {
                  read = false;
            } else if (st.nico_is_a_nuisance_row()) {
                  read = read_the_nuisance_block_at(st.nico_nuisance_position(), o);
            } else if (st.nico_holds_an_operation()) {
                  read = read_an_operation_of_the_engine(st.nico_operation(), o);
            } else {
                  o.vars = x.data();
            }
      } else if constexpr (D::ColsAtCompileTime == 1) {
            //// (a column of vars, Eigen's column storage of NicoStan)
            o.has_vars = true;
            const auto& st = reinterpret_cast<const ac::var_vector_storage&>(x);
            if (st.nico_waits()) {
                  read = false;
            } else if (st.nico_is_a_nuisance()) {
                  read = read_the_nuisance_block_at(st.nico_nuisance_position(), o);
            } else if (st.nico_holds_an_operation()) {
                  read = read_an_operation_of_the_engine(st.nico_operation(), o);
            } else {
                  o.vars = x.data();
            }
      } else if constexpr (std::is_same<D, Eigen::Map<Eigen::Matrix<V, -1, -1>>>::value
                           || std::is_same<D, Eigen::Map<const Eigen::Matrix<V, -1, -1>>>::value) {
            //// (cut CR2: a Map of a plain matrix of vars, as stanc gives a matrix parameter: its vars read where they
            ////  are, column-major and contiguous, as stock's body reads the Map; it is not NicoStan's matrix storage, so
            ////  the branch below, which reads that storage, never takes it)
            o.has_vars = true;
            o.vars = x.data();
      } else {
            //// (a matrix of vars: read in place when it holds its own vars. Held by the engine in columns or rows: read
            ////  where it is when it is ONE column-major block of parameter vars (a_held_matrix_as_one_block_of_vars) or
            ////  ONE store of arena columns with adjoints (a_held_matrix_as_one_store_of_arena_columns, every line's
            ////  operation then marked shared as read_a_matrix_held_in_columns_or_rows marks it), element (r, c) at
            ////  r + c R in both, as stock's rearrangement reads a matrix of vars where it is; any other held matrix is
            ////  left to the engine's route)
            o.has_vars = true;
            const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
            if (st.nico_in_columns() || st.nico_in_rows() || ac::is_gp_tagged_storage(st)) {
                  read = false;
                  if constexpr (std::is_same<D, ac::var_matrix>::value) {
                        const stan::math::var* const first = a_held_matrix_as_one_block_of_vars(x);
                        const double* values_of_the_store = nullptr;
                        double* adjoints_of_the_store = nullptr;
                        if (first != nullptr) {
                              o.vars = first;
                              read = true;
                        } else if (a_held_matrix_as_one_store_of_arena_columns(x, values_of_the_store, adjoints_of_the_store)) {
                              const bool in_columns = st.nico_in_columns();
                              const long lines = in_columns ? static_cast<long>(x.cols()) : static_cast<long>(x.rows());
                              for (long l = 0; l < lines; l++) {
                                    ac::operation_is_shared(in_columns ? st.nico_operation_of_the_column(l)
                                                                       : st.nico_operation_of_the_row(l));
                              }
                              o.values = values_of_the_store;
                              o.adjoints = adjoints_of_the_store;
                              read = true;
                        }
                  }
            } else {
                  o.vars = x.data();
            }
      }
      return o;

}
//// (the operand as the forward reads it, its adjoints' span zeroed where first written: the read above, then the
////  zeroing below, the two steps of this function before SM1 part 1, so every caller gets the same as before)
template <typename X>
inline operand_of_a_rearrangement operand_of_a_rearrangement_of(const X& x,
                                                                bool& read) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<X>;
      operand_of_a_rearrangement o = operand_of_a_rearrangement_unzeroed_of(x, read);
      //// (adjoints read where the nuisance block keeps its gradient: when NicoStan's sampler zeroes the block lazily
      ////  (bridgestan.cpp, zeroed_lazily), the span is zeroed and recorded as written before any element is added
      ////  into it, as the engine's own reverse_of_a_nuisance_column does (operations_piece_02.hpp); a span outside the
      ////  block, a var_value's or a store's, is left as it is by the call)
      if constexpr (!stan::is_stan_scalar<D>::value) {
            if (read && o.adjoints != nullptr && x.size() > 0) {
                  ac::zero_the_nuisance_gradient_first_written(o.adjoints,
                                                               (static_cast<long>(x.size()) - 1) * o.stride + 1);
            }
      }
      return o;

}
template <typename X>
bool a_rearrangement_reads_by_chunks(const X& x) {

      bool read = false;
      //// (cut SM1 part 1: the gate only asks whether the elements read by chunks, so it takes the read without the
      ////  zeroing; the reader's own operand_of_a_rearrangement_of zeroes the span after it, as before, and a reader that
      ////  assigns its own rows where first written (softmax) finds them unrecorded. Before, kept:)
      // (void)operand_of_a_rearrangement_of(x, read);
      (void)operand_of_a_rearrangement_unzeroed_of(x, read);
      return read;

}
template <typename... X>
bool rearrangement_runs_by_chunks(const long n,
                                  const X&... x) {

      return n > 0 && runs_by_chunks(n) && (a_rearrangement_reads_by_chunks(x) && ...);

}

//// The one node of a rearrangement: its reverse adds each element's adjoint into its place, chunk by chunk
class node_of_a_rearrangement_run_by_chunks final : public stan::math::vari {

public:
      double* const* places_;
      const double* result_adjoints_;
      const long n_;
      const long elements_of_a_chunk_;
      //// (cut RA1, #3's design: a copy over a read of the nuisance block keeps no places; element k's adjoint goes to
      ////  block_adds_[k stride_], what place_of_the_adjoint(k) gives that operand, :46-52)
      double* const block_adds_;
      const long stride_;
      //// (cut SY1: symmetrize of a K x K block read, its element k = (r, c) read from j = r + c K in the triangle and
      ////  c + r K across it (functions/symmetrize_from_lower_tri.hpp :24-25), so no places are kept; 0 when not this mode)
      const long symmetric_K_;
      const bool symmetric_lower_;
      //// (cut TR1: a transposed copy of a block read, element k = (r, c) with r stepped to Q, read from j = c + r P
      ////  (transpose: Q the columns and P the rows of m, functions/transpose.hpp :20-31; to_matrix in rows: Q = m and
      ////  P = n, functions/to_matrix.hpp :23-34), so no places are kept; 0 when not this mode)
      const long transposed_Q_ = 0;
      const long transposed_P_ = 0;

      node_of_a_rearrangement_run_by_chunks(double* const* places,
                                            const double* result_adjoints,
                                            const long n,
                                            const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            places_(places),
            result_adjoints_(result_adjoints),
            n_(n),
            elements_of_a_chunk_(elements_of_a_chunk),
            block_adds_(nullptr),
            stride_(1),
            symmetric_K_(0),
            symmetric_lower_(false) {}
      node_of_a_rearrangement_run_by_chunks(double* const block_adds,
                                            const long stride,
                                            const double* result_adjoints,
                                            const long n,
                                            const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            places_(nullptr),
            result_adjoints_(result_adjoints),
            n_(n),
            elements_of_a_chunk_(elements_of_a_chunk),
            block_adds_(block_adds),
            stride_(stride),
            symmetric_K_(0),
            symmetric_lower_(false) {}
      node_of_a_rearrangement_run_by_chunks(double* const block_adds,
                                            const long stride,
                                            const double* result_adjoints,
                                            const long K,
                                            const long elements_of_a_chunk,
                                            const bool lower)
          : stan::math::vari(0.0),
            places_(nullptr),
            result_adjoints_(result_adjoints),
            n_(K * K),
            elements_of_a_chunk_(elements_of_a_chunk),
            block_adds_(block_adds),
            stride_(stride),
            symmetric_K_(K),
            symmetric_lower_(lower) {}
      node_of_a_rearrangement_run_by_chunks(double* const block_adds,
                                            const long stride,
                                            const double* result_adjoints,
                                            const long n,
                                            const long elements_of_a_chunk,
                                            const long Q,
                                            const long P)
          : stan::math::vari(0.0),
            places_(nullptr),
            result_adjoints_(result_adjoints),
            n_(n),
            elements_of_a_chunk_(elements_of_a_chunk),
            block_adds_(block_adds),
            stride_(stride),
            symmetric_K_(0),
            symmetric_lower_(false),
            transposed_Q_(Q),
            transposed_P_(P) {}

      void chain() final {

            if (transposed_Q_ > 0) {
                  //// (cut TR1: (r, c) stepped with k, as index_of_transpose / index_of_a_matrix_in_rows step them; the
                  ////  same adds in the same order as the places would give)
                  const long Q = transposed_Q_;
                  const long P = transposed_P_;
                  for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                        const long e = std::min(n_, s + elements_of_a_chunk_);
                        long r = s % Q;
                        long c = s / Q;
                        for (long k = s; k < e; k++) {
                              block_adds_[(c + r * P) * stride_] += result_adjoints_[k];
                              if (++r == Q) {
                                    r = 0;
                                    c++;
                              }
                        }
                  }
                  return;
            }
            if (symmetric_K_ > 0) {
                  //// (cut SY1: (r, c) stepped with k, as index_of_symmetrize steps them; the same adds in the same order
                  ////  as the places would give)
                  const long K = symmetric_K_;
                  for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                        const long e = std::min(n_, s + elements_of_a_chunk_);
                        long r = s % K;
                        long c = s / K;
                        for (long k = s; k < e; k++) {
                              const bool in_the_triangle = symmetric_lower_ ? (r >= c) : (r <= c);
                              const long j = in_the_triangle ? (r + c * K) : (c + r * K);
                              block_adds_[j * stride_] += result_adjoints_[k];
                              if (++r == K) {
                                    r = 0;
                                    c++;
                              }
                        }
                  }
                  return;
            }
            if (places_ == nullptr) {
                  for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                        const long e = std::min(n_, s + elements_of_a_chunk_);
                        for (long k = s; k < e; k++) block_adds_[k * stride_] += result_adjoints_[k];
                  }
                  return;
            }
            for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                  const long e = std::min(n_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        double* const p = places_[k];
                        if (p != nullptr) *p += result_adjoints_[k];
                  }
            }

      }

};

//// (the result R, rows x cols in column-major order, held over the two stores: a column or a std::vector one handle,
////  a row one handle, a matrix one handle for each column or each row, as the engine's own matrices)
template <typename R>
inline R result_held_over_the_two_stores(double* values,
                                         double* adjoints,
                                         const long rows,
                                         const long cols) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<R>;
      using V = stan::math::var_value<double>;
      const long n = rows * cols;
      if constexpr (std::is_same<D, std::vector<V>>::value) {
            return ac::make_a_held_op_array(ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
      } else if constexpr (D::RowsAtCompileTime == 1) {
            D result;
            reinterpret_cast<Eigen::DenseStorage<V, -1, 1, -1, Eigen::RowMajor>&>(result).nico_hold(
                ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            return result;
      } else if constexpr (D::ColsAtCompileTime == 1) {
            D result;
            reinterpret_cast<ac::var_vector_storage&>(result).nico_hold(
                ac::hold_an_arena_column_with_adjoints(values, adjoints, n, 1), n);
            return result;
      } else {
            D result;
            hold_a_matrix_over_two_stores_of_the_evaluation(reinterpret_cast<ac::var_matrix&>(result), values,
                                                            adjoints, rows, cols);
            return result;
      }

}
//// (cut TM2b: the test to_matrix makes before its reshape is held, the operation hold_an_arena_column_with_adjoints
////  makes, operations_piece_02.hpp :430-455; defined here, after the engine, so its names exist)
template <typename X>
inline bool a_column_held_as_one_arena_column_with_adjoints(const X& x,
                                                            const long m,
                                                            const long n,
                                                            double*& values,
                                                            double*& adjoints) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(x);
      if (!ac::more_than_one_chunk() || m <= 0 || n <= 0 || m * n != static_cast<long>(x.size())
          || !st.nico_holds_an_operation()) {
            return false;
      }
      const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(st.nico_operation()) - 1];
      if (op.n_operands == 0 && op.reads_the_nuisance_block && op.rows == nullptr && op.nuisance_values != nullptr
          && op.nuisance_gradient != nullptr && op.nuisance_stride == 1 && op.forward == &ac::forward_of_a_nuisance_column
          && op.R == static_cast<long>(x.size()) && op.replay == &ac::replay_of_arena_column_with_adjoints) {
            values = const_cast<double*>(op.nuisance_values);
            adjoints = op.nuisance_gradient;
            return true;
      }
      return false;

}

//// (cut RV1: an index map that holds ONE fixed operand, a const member o: index_of_a_copy, transpose, to_matrix, tail,
////  sub_row, sub_col, sort_asc, symmetrize_from_lower_tri, csr_extract_w. An index map whose operand changes with k
////  (to_array_1d's mutable o) or that holds two or more (select, vec_concat, gp_matern32_cov) has none)
//// (cut RA1: the copy's index map, defined below, named here for the copy's own path in rearrangement_by_chunks)
struct index_of_a_copy;
template <typename Index, typename = void>
struct index_holds_one_fixed_operand : std::false_type {};
template <typename Index>
struct index_holds_one_fixed_operand<Index, std::void_t<decltype(std::declval<const Index&>().o)>>
    : std::bool_constant<std::is_const<std::remove_reference_t<decltype((std::declval<const Index&>().o))>>::value
                         && std::is_same<std::decay_t<decltype(std::declval<const Index&>().o)>,
                                         operand_of_a_rearrangement>::value> {};
//// (cut RA3, #3's affine form: an index map whose operand element is j = offset + k step, one fixed operand, marked by
////  a static is_an_affine_copy and giving offset_of_the_copy() and step_of_the_copy(): index_of_a_copy (0, 1), tail and
////  sub_col (first, 1), sub_row (first, rows))
template <typename Index, typename = void>
struct index_is_an_affine_copy : std::false_type {};
template <typename Index>
struct index_is_an_affine_copy<Index, std::void_t<decltype(Index::is_an_affine_copy)>>
    : std::bool_constant<Index::is_an_affine_copy> {};

//// The route: the result rows x cols; index_of(k, j) gives the operand of the result's element k (a reference to
//// the operand its index map holds) and that operand's element j
template <typename R, typename Index>
inline R rearrangement_by_chunks(const long rows,
                                 const long cols,
                                 const bool has_vars,
                                 const Index& index_of) {

      namespace ac = ::nico::auto_chunking;
      const long n = rows * cols;
      //// (cut RV1: stock's own body of every name with one fixed operand of vars in place (a plain buffer of vars, a read
      ////  of the parameters, a held matrix as one block of vars) returns that operand's own vars, rearranged: Eigen's
      ////  transpose / block / segment / selfadjointView, and std::sort's copy, copy the vars' node pointers, with no node
      ////  of their own and no reverse. So the result keeps those vars, element k the operand's element j that index_of(k,
      ////  j) gives (sort_asc's sorted order, DIV4's stepped counters), as functions/diag_matrix.hpp:95-120 keeps v's vars:
      ////  no values, adjoints, places or node of our own. A std::vector result, or an operand read from stores, keeps the
      ////  route below)
      if constexpr (index_holds_one_fixed_operand<Index>::value
                    && !std::is_same<std::decay_t<R>, std::vector<stan::math::var_value<double>>>::value) {
            if (index_of.o.vars != nullptr) {
                  //// (the bytes of one element: the result's node pointer and the operand's, 8 each)
                  const long elements_of_the_chunk_of_vars = rows_of_a_chunk_by_the_calculator(n, 16);
                  static_assert(sizeof(stan::math::var) == sizeof(double), "a stan::math::var is one node's pointer");
                  stan::math::var* const x = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(n));
                  for (long s = 0; s < n; s += elements_of_the_chunk_of_vars) {
                        const long e = std::min(n, s + elements_of_the_chunk_of_vars);
                        for (long k = s; k < e; k++) {
                              long j = 0;
                              const operand_of_a_rearrangement& o = index_of(k, j);
                              new (&x[k]) stan::math::var(o.vars[j * o.stride]);
                        }
                  }
                  R result;
                  if constexpr (std::decay_t<R>::ColsAtCompileTime == 1 || std::decay_t<R>::RowsAtCompileTime == 1) {
                        ac::view_of_the_parameters(result, x, n);
                  } else {
                        ac::read_of_the_parameters(result, x, rows, cols);
                  }
                  return result;
            }
      }
      //// (cut RA1, #3's design: a copy (index_of_a_copy, j = k: head, to_vector, to_row_vector, to_matrix,
      ////  to_array_1d/2d, select) over a read of the nuisance block, or a var_value's values and adjoints: element k's
      ////  place is adjoints + k stride (place_of_the_adjoint, :46-52), so the n places are not stored; the forward copies
      ////  the values and the node adds into block_adds_[k stride_], k up, the same adds in the same order)
      //// (cut RA3, #3's affine form: the same block for every affine copy, element k the operand's element
      ////  j = offset + k step, so its value is values[(offset + k step) stride] (value(j), :42-44) and its place
      ////  adjoints + (offset + k step) stride (place_of_the_adjoint(j), :47-54): the values read from values + offset
      ////  stride at step stride, the node adds over adjoints + offset stride at step stride, k up, the same adds in the
      ////  same order; index_of_a_copy is (0, 1), RA1 as it was)
      // if constexpr (std::is_same<Index, index_of_a_copy>::value) {
      if constexpr (index_is_an_affine_copy<Index>::value) {
            const operand_of_a_rearrangement& o = index_of.o;
            if (!o.is_a_scalar && o.vars == nullptr && o.adjoints != nullptr && o.has_vars) {
                  const long elements_of_the_copy = rows_of_a_chunk_by_the_calculator(n, 24);
                  double* const values_of_the_copy = ac::numbers_of_the_evaluation(n);
                  double* const adjoints_of_the_copy = ac::numbers_of_the_evaluation(n);
                  // const double* const values_of_the_block = o.values;
                  // const long stride = o.stride;
                  const long offset_in_the_block = index_of.offset_of_the_copy() * o.stride;
                  const double* const values_of_the_block = o.values + offset_in_the_block;
                  const long stride = index_of.step_of_the_copy() * o.stride;
                  for (long s = 0; s < n; s += elements_of_the_copy) {
                        const long e = std::min(n, s + elements_of_the_copy);
                        for (long k = s; k < e; k++) {
                              values_of_the_copy[k] = values_of_the_block[k * stride];
                              adjoints_of_the_copy[k] = 0.0;
                        }
                  }
                  // (void)(new node_of_a_rearrangement_run_by_chunks(o.adjoints, stride, adjoints_of_the_copy, n,
                  //                                                  elements_of_the_copy));
                  (void)(new node_of_a_rearrangement_run_by_chunks(o.adjoints + offset_in_the_block, stride,
                                                                   adjoints_of_the_copy, n, elements_of_the_copy));
                  return result_held_over_the_two_stores<R>(values_of_the_copy, adjoints_of_the_copy, rows, cols);
            }
      }
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(n, 24);
      double* const values = ac::numbers_of_the_evaluation(n);
      double* const adjoints = ac::numbers_of_the_evaluation(n);
      static_assert(sizeof(double*) == sizeof(double), "a place fits in one number");
      double** const places = has_vars ? reinterpret_cast<double**>(ac::numbers_of_the_evaluation(n)) : nullptr;
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  long j = 0;
                  const operand_of_a_rearrangement& o = index_of(k, j);
                  values[k] = o.value(j);
                  adjoints[k] = 0.0;
                  if (places != nullptr) places[k] = o.place_of_the_adjoint(j);
            }
      }
      if (has_vars) {
            (void)(new node_of_a_rearrangement_run_by_chunks(places, adjoints, n, elements_of_a_chunk));
      }
      return result_held_over_the_two_stores<R>(values, adjoints, rows, cols);

}

//// (the index maps every name shares: element k of one operand; one operand's element 0 for every k)
struct index_of_a_copy {

      operand_of_a_rearrangement o;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            j = k;
            return o;

      }
      //// (cut RA3: j = k, the affine copy (0, 1))
      static constexpr bool is_an_affine_copy = true;
      long offset_of_the_copy() const { return 0; }
      long step_of_the_copy() const { return 1; }

};
template <typename R, typename X>
R copy_by_chunks(const X& x,
                 const long rows,
                 const long cols) {

      bool read = false;
      const index_of_a_copy index_of{operand_of_a_rearrangement_of(x, read)};
      return rearrangement_by_chunks<R>(rows, cols, index_of.o.has_vars, index_of);

}
struct index_of_a_broadcast {

      operand_of_a_rearrangement o;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            (void)k;
            j = 0;
            return o;

      }

};
template <typename R, typename S>
R broadcast_by_chunks(const S& scalar,
                      const long rows,
                      const long cols) {

      bool read = false;
      const index_of_a_broadcast index_of{operand_of_a_rearrangement_of(scalar, read)};
      return rearrangement_by_chunks<R>(rows, cols, index_of.o.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
