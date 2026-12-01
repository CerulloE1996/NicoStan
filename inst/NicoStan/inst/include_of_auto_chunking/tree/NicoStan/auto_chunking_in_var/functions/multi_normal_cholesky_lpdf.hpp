#pragma once
//// multi_normal_cholesky_lpdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/multi_normal_cholesky_lpdf.hpp, term
//// for term. Its rows are the N observations (the vectors of y, or of mu). The K x K factor's work is done once: its
//// numbers in the store of the evaluation, and, when it holds vars, its inverse inv_L (mdivide_left_tri, as Stan). Each
//// chunk runs Stan's own maths of each observation: diff = y - mu; half = inv_L diff (or L \ diff for a factor of
//// numbers, as Stan's mdivide_left_tri); scaled_diff = inv_L' half (or L' \ half); the log density
//// -0.5 sum(half^2), NEG_LOG_SQRT_TWO_PI K N, and N sum(log(diag(inv_L))) (or -N sum(log(diag(L))) when L is data);
//// the partials -scaled_diff of y and scaled_diff of mu, each observation's own in the store of the evaluation (one
//// mu: summed), and of the factor -N inv_L' plus the sum over the observations of scaled_diff half', summed across the
//// chunks. The vars of y, mu and L are ONE operand of the helper, their nodes and partials laid one after the other in
//// the store of the evaluation (y's, then mu's, then L's), so one node is made. The diff, half and scaled_diff of an
//// observation are three columns of K in the store of the evaluation, taken once before the chunk loop. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <cmath>
#include <string>

namespace nico {
namespace chunked_functions {

//// (a column of a multivariate density, or every column of an array of them, is a plain buffer: numbers, or vars made
////  one by one; never a read of the nuisance block, a column waiting or a column the engine holds for an operation,
////  whose vars are not there to be read)
template <typename T>
inline bool every_column_is_a_plain_buffer(const T& x) {

      using D = std::decay_t<T>;
      if constexpr (stan::is_std_vector<D>::value) {
            for (const auto& v : x) {
                  if (!every_column_is_a_plain_buffer(v)) return false;
            }
            return true;
      } else if constexpr (std::is_same<D, ::nico::auto_chunking::var_vector>::value) {
            const auto& s = ::nico::auto_chunking::storage_of(x);
            return !s.nico_is_a_nuisance() && !s.nico_waits() && !s.nico_holds_an_operation();
      } else {
            return true;
      }

}
//// (a K x K matrix of vars a gated route reads: a plain buffer (not held by the engine in columns or in rows), or, design
////  (B) of #2 16:44, one held in columns or rows and not GP-tagged, the engine's own test aov_is_held_var_eigen
////  (operations_piece_11.hpp:29-44), which every gated route reads once through read_a_matrix_held_in_columns_or_rows as
////  its own operand in block mode (a_held_matrix_read_as_its_own_operand below), never element by element. Its callers,
////  every one converted: the gates of prim/prob's lkj_corr, lkj_cov, inv_wishart, matrix_normal_prec, multi_gp,
////  multi_gp_cholesky, multi_normal, multi_normal_cholesky, multi_normal_prec, multi_student_t, multi_student_t_cholesky)
template <typename T>
inline bool a_matrix_is_a_plain_buffer(const T& m) {

      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, ::nico::auto_chunking::var_matrix>::value) {
            const auto& s = reinterpret_cast<const ::nico::auto_chunking::var_matrix_storage&>(m);
            return (!s.nico_in_columns() && !s.nico_in_rows()) || ::nico::chunked_var::aov_is_held_var_eigen(m);
      } else {
            return true;
      }

}
//// (the one operand of a multivariate density: the nodes and partials of the vars of its operands, one after the
////  other in the store of the evaluation; rows the sum of their numbers of vars)
inline operand_run_by_chunks one_operand_of_the_vars(const long rows) {

      operand_run_by_chunks o;
      o.is_a_column = true;
      o.has_vars = true;
      o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      o.nodes = reinterpret_cast<stan::math::vari**>(::nico::auto_chunking::numbers_of_the_evaluation(rows));
      return o;

}
//// (design (B), #2 16:44: a matrix the engine holds in columns or rows, not GP-tagged (aov_is_held_var_eigen), read once
////  as square_matrix_of_vars_run_by_columns.hpp reads one: matrix_operand_of, i.e. read_a_matrix_held_in_columns_or_rows
////  (operands_of_a_function_run_by_chunks.hpp:1039), never made whole. o becomes the matrix's own operand in block mode
////  over the two stores that read gives, element (i, j) at i + j rows (its values, and the adjoints its node's reverse
////  adds into, before the read's own node or the lub node passes them on); its partials kept when o has them (R of them),
////  else taken from the store. True when so read; false, o unchanged, for a plain matrix, numbers, or a held matrix that
////  read cannot read)
template <typename T>
inline bool a_held_matrix_read_as_its_own_operand(const T& m,
                                                  operand_run_by_chunks& o) {

      if constexpr (std::is_same<std::decay_t<T>, ::nico::auto_chunking::var_matrix>::value) {
            if (!::nico::chunked_var::aov_is_held_var_eigen(m)) return false;
            const matrix_operand_run_by_chunks held = matrix_operand_of(m);
            if (!held.held_in_columns_or_rows) {
                  //// (the gate let a held matrix in, but the reader cannot read it line by line: it stops by name, never
                  ////  read by .coeff() into R * C vars during sampling; #2's check of design (B), 17:3x)
                  stop_if_stans_whole_body_would_run("a held matrix of a gated route", held.rows * held.cols);
                  return false;
            }
            double* const partials = o.partials != nullptr
                                         ? o.partials
                                         : ::nico::auto_chunking::numbers_of_the_evaluation(held.rows * held.cols);
            o = operand_run_by_chunks();
            //// (cut BC1: adjoints written in place; outside the open loop chunk's window (the block, or a node made
            ////  before the chunk) no slot's table sees them, so flagged)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()
                && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
                && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(::nico::auto_chunking::off_tls_aux().c09_mem_cp, static_cast<const void*>(held.adjoints))) {
                  ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
            }
            o.is_a_column = true;
            o.has_vars = true;
            o.reads_the_block = true;
            o.block_values = held.values;
            o.block_gradient = held.adjoints;
            o.stride = 1;
            //// (its whole span, so the held adjoints are zeroed and recorded before the first add, operands :156-158)
            o.rows_of_the_read = held.rows * held.cols;
            o.partials = partials;
            return true;
      } else {
            (void)m;
            (void)o;
            return false;
      }

}
//// (the K numbers of observation i of a column or an array of columns, into a column of K; its K nodes into the one
////  operand at a place, when it holds vars)
template <typename T_seq>
inline void numbers_and_nodes_of_an_observation(const T_seq& seq,
                                                const long i,
                                                const long K,
                                                double* const numbers,
                                                stan::math::vari** const nodes) {

      const auto& v = seq[i];
      for (long k = 0; k < K; k++) {
            if constexpr (stan::is_var<stan::scalar_type_t<std::decay_t<decltype(v)>>>::value) {
                  numbers[k] = v.coeff(k).val();
                  if (nodes != nullptr) nodes[k] = v.coeff(k).vi_;
            } else {
                  numbers[k] = static_cast<double>(v.coeff(k));
            }
      }

}

//// (the place in the nuisance block of an array of columns of vars read from it, or of one column, when its N columns of
////  K are one after the other there (column i at the first one's place + i K); -1 otherwise)
template <typename T>
inline long place_of_columns_read_one_after_the_other_from_the_block(const T& x, const long K) {

      using D = std::decay_t<T>;
      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<D, ac::var_vector>::value) {
            const auto& s = ac::storage_of(x);
            if (!s.nico_is_a_nuisance() || static_cast<long>(x.size()) != K) return -1;
            //// (a column held as a row of the engine's column array: its place is the array's slot and row, not a place
            ////  in the block)
            if (ac::is_col_array_row_pos(s.nico_nuisance_position())) return -1;
            return static_cast<long>(s.nico_nuisance_position());
      } else if constexpr (stan::is_std_vector<D>::value) {
            if constexpr (std::is_same<std::decay_t<typename D::value_type>, ac::var_vector>::value) {
                  //// (the engine's own reading of an array of vectors from the block, as array_of_vectors_density_is_taken
                  ////  reads it (operations_piece_11, aov_check_vec_arg): its place, K columns and stride K, element (i, k)
                  ////  at the place + i K + k; the places of the columns themselves are the engine's, not element offsets)
                  if (x.empty()) return -1;
                  std::size_t place = 0;
                  Eigen::Index cols = 0;
                  std::size_t stride = 0;
                  if (!ac::match_nuisance_array_layout(x, place, cols, stride)) return -1;
                  if (static_cast<long>(cols) != K || static_cast<long>(stride) != K) return -1;
                  return static_cast<long>(place);
            } else {
                  return -1;
            }
      } else {
            return -1;
      }

}
//// (the values and the gradient in the nuisance block of an array of N columns of K, or of one column, as the engine
////  holds the read: element (i, k) at values[i K + k] and gradient[i K + k]. Two of the engine's layouts
////  (operations_piece_02, the reads of an array of vectors): the columns one after the other (its place, above), or,
////  with N more than min(50, chunk_size) and K not, the K columns each a strided read of the block (col_ops of the
////  column-array hint, column k reading the block at the first one's place + k with stride K); false otherwise)
template <typename T>
inline bool values_and_gradient_of_columns_read_from_the_block(const T& x,
                                                               const long K,
                                                               const double*& values,
                                                               double*& gradient) {

      namespace ac = ::nico::auto_chunking;
      const long place = place_of_columns_read_one_after_the_other_from_the_block(x, K);
      if (place >= 0) {
            auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if (block == nullptr) return false;
            values = block->values + place;
            gradient = block->gradient + place;
            return true;
      }
      using D = std::decay_t<T>;
      if constexpr (stan::is_std_vector<D>::value) {
            if constexpr (std::is_same<std::decay_t<typename D::value_type>, ac::var_vector>::value) {
                  if (x.empty()) return false;
                  const auto* const ch = ac::find_column_array_hint(x);
                  if (ch == nullptr || static_cast<long>(ch->cols) != K || ch->col_ops == nullptr) return false;
                  const auto& pool = ac::state_of_this_thread().pool;
                  const ac::operation& first = pool[static_cast<long>(ch->col_ops[0]) - 1];
                  if (!first.reads_the_nuisance_block || static_cast<long>(first.nuisance_stride) != K
                      || first.nuisance_values == nullptr || first.nuisance_gradient == nullptr) {
                        return false;
                  }
                  for (long k = 1; k < K; k++) {
                        const ac::operation& op = pool[static_cast<long>(ch->col_ops[k]) - 1];
                        if (!op.reads_the_nuisance_block || static_cast<long>(op.nuisance_stride) != K
                            || op.nuisance_values != first.nuisance_values + k
                            || op.nuisance_gradient != first.nuisance_gradient + k) {
                              return false;
                        }
                  }
                  values = first.nuisance_values;
                  gradient = first.nuisance_gradient;
                  return true;
            } else {
                  return false;
            }
      } else {
            return false;
      }

}
//// (cut MN1: ONE column of vars the engine holds for an operation that rows_are_read_by_chunks passes (a read of the
////  nuisance block, a read of the parameters, or an operation with replay_at_rows, as a bounded parameter's
////  lub_constrain), read as read_a_matrix_held_in_columns_or_rows reads one line (its loop 2): the line's operand once,
////  its K values into one store of the evaluation and its K adjoints, zeroed, into another, and the one node that gives
////  those adjoints to the line's operand in the reverse, made before the density's own node so its reverse runs after
////  the density has added into them. False, nothing made, for anything else)
template <typename T>
inline bool a_held_column_is_read_by_chunks(const T& x) {

      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, ::nico::auto_chunking::var_vector>::value) {
            return ::nico::auto_chunking::storage_of(const_cast<D&>(x)).nico_holds_an_operation() && rows_are_read_by_chunks(x);
      } else {
            (void)x;
            return false;
      }

}
template <typename T>
inline bool a_held_column_read_into_two_stores(const T& x,
                                               const long N,
                                               const long K,
                                               const double*& values,
                                               double*& gradient) {

      namespace ac = ::nico::auto_chunking;
      if constexpr (std::is_same<std::decay_t<T>, ac::var_vector>::value) {
            if (N != 1 || static_cast<long>(x.size()) != K || !a_held_column_is_read_by_chunks(x)) return false;
            constexpr long numbers_of_a_line = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1) / sizeof(double));
            operand_run_by_chunks* const line = reinterpret_cast<operand_run_by_chunks*>(ac::numbers_of_the_evaluation(numbers_of_a_line));
            new (line) operand_run_by_chunks(operand_of(x, K, 1));
            double* const values_of_the_store = ac::numbers_of_the_evaluation(K);
            double* const adjoints_of_the_store = ac::numbers_of_the_evaluation(K);
            //// (the line's values pointer picked once with loop 2's tests: a replay, a block read at stride 1, a column of
            ////  numbers; any other kind keeps value(i))
            const double* pv = nullptr;
            if (line->is_a_column && line->of_operand == nullptr) {
                  if (line->replayed_operation >= 0) {
                        pv = line->replay_values;
                  } else if (line->reads_the_block && line->stride == 1) {
                        pv = line->block_values;
                  } else if (!line->reads_the_block && line->vars == nullptr && !line->has_vars) {
                        pv = line->numbers;
                  }
            }
            for (long i = 0; i < K; i++) {
                  values_of_the_store[i] = pv != nullptr ? pv[i] : line->value(i);
                  adjoints_of_the_store[i] = 0.0;
            }
            (void)(new node_that_gives_a_held_matrix_its_adjoints(line, adjoints_of_the_store, K, 1, true));
            values = values_of_the_store;
            gradient = adjoints_of_the_store;
            return true;
      } else {
            (void)x;
            (void)N;
            (void)K;
            (void)values;
            (void)gradient;
            return false;
      }

}
//// (the columns of a multivariate density are read by its own file: plain buffers, or a read of the nuisance block
////  in one of the engine's layouts above, or one column held for an operation (cut MN1, above))
template <typename T>
inline bool columns_are_read_by_the_body(const T& x) {

      if (every_column_is_a_plain_buffer(x)) return true;
      if (a_held_column_is_read_by_chunks(x)) return true;
      using D = std::decay_t<T>;
      const double* values = nullptr;
      double* gradient = nullptr;
      if constexpr (stan::is_std_vector<D>::value) {
            if (x.empty()) return false;
            return values_and_gradient_of_columns_read_from_the_block(x, static_cast<long>(x[0].size()), values,
                                                                      gradient);
      } else {
            return values_and_gradient_of_columns_read_from_the_block(x, static_cast<long>(x.size()), values,
                                                                      gradient);
      }

}
//// (the operand of the helper that holds such a read: its N K rows read from the block in place, its partials in the
////  store of the evaluation, the engine's own kind for a read of the nuisance block; is_a_column false when the columns
////  are plain buffers, whose nodes go into the one operand of the vars)
template <typename T>
inline operand_run_by_chunks columns_read_from_the_block(const T& x, const long N, const long K) {

      operand_run_by_chunks o;
      const double* values = nullptr;
      double* gradient = nullptr;
      if (!values_and_gradient_of_columns_read_from_the_block(x, K, values, gradient)
          && !a_held_column_read_into_two_stores(x, N, K, values, gradient)) {
            return o;
      }
      //// (cut BC1: the gradient bound here is written in place; outside the open loop chunk's window it is flagged)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
          && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(::nico::auto_chunking::off_tls_aux().c09_mem_cp, static_cast<const void*>(gradient))) {
            ::nico::auto_chunking::off_tls_aux().c09_block_column_in_the_open_chunk = true;
      }
      o.is_a_column = true;
      o.has_vars = true;
      o.reads_the_block = true;
      o.block_values = values;
      o.block_gradient = gradient;
      //// (its whole span, so the block's gradient is zeroed and recorded before the first add, operands :156-158)
      o.rows_of_the_read = N * K;
      o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(N * K);
      return o;

}
//// (the K numbers of observation i, from the block when the columns are such a read (one column: its K rows for every
////  observation), or from the columns themselves with their nodes, as above)
template <typename T_seq>
inline void numbers_and_nodes_of_an_observation(const T_seq& seq,
                                                const long i,
                                                const long K,
                                                double* const numbers,
                                                stan::math::vari** const nodes,
                                                const operand_run_by_chunks& block,
                                                const long N) {

      if (block.is_a_column) {
            const long first = N > 1 ? i * K : 0;
            for (long k = 0; k < K; k++) numbers[k] = block.block_values[first + k];
            return;
      }
      numbers_and_nodes_of_an_observation(seq, i, K, numbers, nodes);

}
//// (the value of a multivariate density: the node of its one operand of the vars, and one node for each operand read
////  from the block, whose rows are another length, summed as two lengths are summed elsewhere in these files)
inline stan::math::var value_of_the_nodes(const double logp,
                                          const operand_run_by_chunks& o,
                                          const long rows_of_the_vars,
                                          const operand_run_by_chunks& y_block,
                                          const long y_rows,
                                          const operand_run_by_chunks& mu_block,
                                          const long mu_rows) {

      stan::math::var result(new node_of_a_function_run_by_chunks<1>(
          logp, &o, rows_of_the_vars, ::nico::auto_chunking::chunk_size_of(rows_of_the_vars)));
      if (y_block.is_a_column) {
            result += stan::math::var(new node_of_a_function_run_by_chunks<1>(
                0.0, &y_block, y_rows, ::nico::auto_chunking::chunk_size_of(y_rows)));
      }
      if (mu_block.is_a_column) {
            result += stan::math::var(new node_of_a_function_run_by_chunks<1>(
                0.0, &mu_block, mu_rows, ::nico::auto_chunking::chunk_size_of(mu_rows)));
      }
      return result;

}
//// (the same, with the density's matrix read as its own operand in block mode (design (B), a_held_matrix_read_as_its_own_
////  operand), its rows the matrix's elements: one more node when it was so read)
inline stan::math::var value_of_the_nodes(const double logp,
                                          const operand_run_by_chunks& o,
                                          const long rows_of_the_vars,
                                          const operand_run_by_chunks& y_block,
                                          const long y_rows,
                                          const operand_run_by_chunks& mu_block,
                                          const long mu_rows,
                                          const operand_run_by_chunks& matrix_block,
                                          const long matrix_rows) {

      stan::math::var result = value_of_the_nodes(logp, o, rows_of_the_vars, y_block, y_rows, mu_block, mu_rows);
      if (matrix_block.is_a_column) {
            result += stan::math::var(new node_of_a_function_run_by_chunks<1>(
                0.0, &matrix_block, matrix_rows, ::nico::auto_chunking::chunk_size_of(matrix_rows)));
      }
      return result;

}

template <bool propto, typename T_y, typename T_loc, typename T_covar>
stan::return_type_t<T_y, T_loc, T_covar> multi_normal_cholesky_lpdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_covar& L) {

      using stan::math::include_summand;
      static constexpr const char* function = "multi_normal_cholesky_lpdf";
      stan::math::check_consistent_sizes_mvt(function, "y", y, "mu", mu);
      const long N_y = static_cast<long>(stan::math::size_mvt(y));
      const long N_mu = static_cast<long>(stan::math::size_mvt(mu));
      stan::vector_seq_view<T_y> y_vec(y);
      stan::vector_seq_view<T_loc> mu_vec(mu);
      const long R = static_cast<long>(stan::math::max_size_mvt(y, mu));
      const long K = static_cast<long>(y_vec[0].size());
      //// (Stan's size checks, in Stan's order)
      for (long i = 1; i < N_y; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the random variable", y_vec[i].size(),
                                         "Size of the first vector of the random variable", K);
      }
      for (long i = 1; i < N_mu; i++) {
            stan::math::check_size_match(function, "Size of one of the vectors of the location variable",
                                         mu_vec[i].size(), "Size of the first vector of the location variable",
                                         mu_vec[0].size());
      }
      stan::math::check_size_match(function, "Size of random variable", K, "size of location parameter",
                                   mu_vec[0].size());
      stan::math::check_size_match(function, "Size of random variable", K, "rows of covariance parameter", L.rows());
      stan::math::check_size_match(function, "Size of random variable", K, "columns of covariance parameter",
                                   L.cols());
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool L_has_vars = !stan::is_constant_all<T_covar>::value;
      //// (y or mu read from the nuisance block, its columns one after the other: its own operand, read in place)
      const operand_run_by_chunks y_block = y_has_vars ? columns_read_from_the_block(y, N_y, K) : operand_run_by_chunks();
      const operand_run_by_chunks mu_block
          = mu_has_vars ? columns_read_from_the_block(mu, N_mu, K) : operand_run_by_chunks();
      const bool y_in_the_vars = y_has_vars && !y_block.is_a_column;
      const bool mu_in_the_vars = mu_has_vars && !mu_block.is_a_column;
      //// (design (B): an L the engine holds in columns or rows, read once as its own operand in block mode, not in the one
      ////  operand)
      operand_run_by_chunks L_held;
      const bool L_is_held = a_held_matrix_read_as_its_own_operand(L, L_held);
      //// (the one operand: y's vars, then mu's, then L's)
      const long y_place = 0;
      const long mu_place = y_place + (y_in_the_vars ? N_y * K : 0);
      const long L_place = mu_place + (mu_in_the_vars ? N_mu * K : 0);
      const long rows_of_the_vars = L_place + ((L_has_vars && !L_is_held) ? K * K : 0);
      operand_run_by_chunks o = one_operand_of_the_vars(rows_of_the_vars);
      double* const y_partials = y_block.is_a_column ? y_block.partials : o.partials + y_place;
      double* const mu_partials = mu_block.is_a_column ? mu_block.partials : o.partials + mu_place;
      double* const L_partials = L_is_held ? L_held.partials : o.partials + L_place;
      //// (the factor's numbers, once, in the store of the evaluation; when L is a plain data matrix of doubles, map its
      ////  own buffer directly without carving or copying K*K doubles)
      constexpr bool L_is_plain_double_matrix
          = !L_has_vars
            && (std::is_same<std::decay_t<T_covar>, Eigen::Matrix<double, -1, -1>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                || std::is_same<std::decay_t<T_covar>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value);
      double* const L_numbers_store
          = L_is_plain_double_matrix ? nullptr : ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      const double* const L_numbers = [&]() -> const double* {
            if constexpr (L_is_plain_double_matrix) {
                  return L.data();
            } else {
                  return L_numbers_store;
            }
      }();
      if constexpr (!L_is_plain_double_matrix) {
            if (L_is_held) {
                  for (long k = 0; k < K * K; k++) L_numbers_store[k] = L_held.block_values[k];
            } else {
                  for (long c = 0; c < K; c++) {
                        for (long r = 0; r < K; r++) {
                              if constexpr (L_has_vars) {
                                    L_numbers_store[r + c * K] = L.coeff(r, c).val();
                                    o.nodes[L_place + r + c * K] = L.coeff(r, c).vi_;
                              } else {
                                    L_numbers_store[r + c * K] = static_cast<double>(L.coeff(r, c));
                              }
                        }
                  }
            }
      }
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_val(L_numbers, K, K);
      //// (an observation's diff, half and scaled_diff: three columns of K in the store, taken once)
      double* const three_columns = ::nico::auto_chunking::numbers_of_the_evaluation(3 * K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> diff(three_columns, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> half(three_columns + K, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> scaled_diff(three_columns + 2 * K, K);
      double* const y_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      double* const mu_numbers = ::nico::auto_chunking::numbers_of_the_evaluation(K);
      //// (Stan's checks of each observation (mu finite, y not NaN), then of the factor: when the factor is not a
      ////  Cholesky factor, every observation is checked first, as Stan checks them first)
      auto check_an_observation = [&](const long i) {
            numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, nullptr, mu_block, N_mu);
            numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, nullptr, y_block, N_y);
            for (long k = 0; k < K; k++) {
                  if (!std::isfinite(mu_numbers[k])) {
                        const std::string name = "Location parameter[" + std::to_string(k + stan::error_index::value) + "]";
                        stan::math::check_finite(function, name.c_str(), mu_numbers[k]);
                  }
            }
            for (long k = 0; k < K; k++) {
                  if (std::isnan(y_numbers[k])) {
                        const std::string name = "Random variable[" + std::to_string(k + stan::error_index::value) + "]";
                        stan::math::check_not_nan(function, name.c_str(), y_numbers[k]);
                  }
            }
      };
      bool L_is_a_cholesky_factor = K > 0;
      for (long c = 0; c < K; c++) {
            L_is_a_cholesky_factor = L_is_a_cholesky_factor && L_numbers[c + c * K] > 0;
            for (long r = 0; r < c; r++) L_is_a_cholesky_factor = L_is_a_cholesky_factor && L_numbers[r + c * K] == 0;
      }
      if (!L_is_a_cholesky_factor) {
            for (long i = 0; i < R; i++) check_an_observation(i);
            stan::math::check_cholesky_factor(function, "Cholesky decomposition of a variance matrix", L_val);
      }
      //// (the factor's work, once: its inverse when it holds vars, as Stan's mdivide_left_tri, and the log of its
      ////  diagonal)
      double logp = 0.0;
      if constexpr (include_summand<propto>::value) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * K * R;
      }
      double* const inv_L_numbers = L_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * K) : nullptr;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_L(inv_L_numbers, L_has_vars ? K : 0, L_has_vars ? K : 0);
      if constexpr (L_has_vars) {
            inv_L.setIdentity();
            L_val.template triangularView<Eigen::Lower>().solveInPlace(inv_L);
            double sum_of_log_diagonal = 0.0;
            for (long k = 0; k < K; k++) sum_of_log_diagonal += std::log(inv_L(k, k));
            logp += sum_of_log_diagonal * R;
            for (long r = 0; r < K * K; r++) L_partials[r] = 0.0;
      } else {
            if constexpr (include_summand<propto>::value) {
                  double sum_of_log_diagonal = 0.0;
                  for (long k = 0; k < K; k++) sum_of_log_diagonal += std::log(L_val(k, k));
                  logp -= sum_of_log_diagonal * R;
            }
      }
      //// (one y or one mu of vars: its K nodes once, its partials summed from 0)
      if constexpr (y_has_vars) {
            if (N_y == 1) {
                  numbers_and_nodes_of_an_observation(y_vec, 0, K, y_numbers, y_in_the_vars ? o.nodes + y_place : nullptr,
                                                      y_block, N_y);
                  for (long k = 0; k < K; k++) y_partials[k] = 0.0;
            }
      }
      if constexpr (mu_has_vars) {
            if (N_mu == 1) {
                  numbers_and_nodes_of_an_observation(mu_vec, 0, K, mu_numbers,
                                                      mu_in_the_vars ? o.nodes + mu_place : nullptr, mu_block, N_mu);
                  for (long k = 0; k < K; k++) mu_partials[k] = 0.0;
            }
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1>> partials_of_L(L_has_vars ? L_partials : nullptr,
                                                               L_has_vars ? K : 0, L_has_vars ? K : 0);
      //// (the chunks: each observation's own maths, its nodes and partials in the one operand, or its partials in the
      ////  operand of the block)
      //// (cut MNC2, CC3's form as multi_normal_lpdf.hpp :174-176: R observations of K, so the calculator's elements of
      ////  one chunk over K elements an observation, and each K x c block below is one chunk of elements; a chunk list
      ////  given for R keeps its own boundaries. Before, kept: chunk_size_of(R))
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = ::nico::auto_chunking::first_rows_given_for(R) != nullptr
                                       ? ::nico::auto_chunking::chunk_size_of(R)
                                       : std::max(1L, ::nico::auto_chunking::chunk_size_of(R * K) / std::max(1L, K));
      double sum_of_half_squared = 0.0;
      //// (cut MNC2: each chunk's c observations together, as stock does all of them in one product or solve: their
      ////  diffs into the K x c block D, then HH = inv_L D and SD = inv_L^T HH (L of vars; L's partials += SD HH^T as
      ////  one product), or HH = L \ D and SD = L^T \ HH (L of numbers), then each observation's squared norm and
      ////  partials from its column. D, HH and SD are chunk-sized blocks of the store of the evaluation, taken once
      ////  before the chunks; the loop of one observation at a time is kept below as a comment)
      const long columns_of_the_blocks = std::max(1L, std::min(R, rows_of_a_chunk));
      double* const diffs_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      double* const halves_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      double* const scaled_diffs_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_blocks);
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            const long c = e - s;
            for (long i = s; i < e; i++) {
                  stan::math::vari** const y_nodes = (y_in_the_vars && N_y > 1) ? o.nodes + y_place + i * K : nullptr;
                  stan::math::vari** const mu_nodes = (mu_in_the_vars && N_mu > 1) ? o.nodes + mu_place + i * K : nullptr;
                  numbers_and_nodes_of_an_observation(y_vec, i, K, y_numbers, y_nodes, y_block, N_y);
                  numbers_and_nodes_of_an_observation(mu_vec, i, K, mu_numbers, mu_nodes, mu_block, N_mu);
                  bool this_observation_checks = true;
                  double* const diff_i = diffs_of_a_chunk + (i - s) * K;
                  for (long k = 0; k < K; k++) {
                        this_observation_checks = this_observation_checks && std::isfinite(mu_numbers[k])
                                                  && !std::isnan(y_numbers[k]);
                        diff_i[k] = y_numbers[k] - mu_numbers[k];
                  }
                  if (!this_observation_checks) check_an_observation(i);
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> D(diffs_of_a_chunk, K, c);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> HH(halves_of_a_chunk, K, c);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> SD(scaled_diffs_of_a_chunk, K, c);
            if constexpr (L_has_vars) {
                  HH.noalias() = inv_L.template triangularView<Eigen::Lower>() * D;
                  SD.noalias() = inv_L.template triangularView<Eigen::Lower>().transpose() * HH;
                  partials_of_L.noalias() += SD * HH.transpose();
            } else {
                  HH = D;
                  L_val.template triangularView<Eigen::Lower>().solveInPlace(HH);
                  SD = HH;
                  L_val.template triangularView<Eigen::Lower>().transpose().solveInPlace(SD);
            }
            for (long i = s; i < e; i++) {
                  const long j = i - s;
                  sum_of_half_squared += HH.col(j).squaredNorm();
                  if constexpr (y_has_vars) {
                        if (N_y > 1) {
                              for (long k = 0; k < K; k++) y_partials[i * K + k] = -SD(k, j);
                        } else {
                              for (long k = 0; k < K; k++) y_partials[k] -= SD(k, j);
                        }
                  }
                  if constexpr (mu_has_vars) {
                        if (N_mu > 1) {
                              for (long k = 0; k < K; k++) mu_partials[i * K + k] = SD(k, j);
                        } else {
                              for (long k = 0; k < K; k++) mu_partials[k] += SD(k, j);
                        }
                  }
            }
      }
      //// (the loop of one observation at a time MNC2 replaces, kept)
      // for (long i = s; i < e; i++) {
      //       ... the observation's numbers and nodes, its checks, diff[k] = y - mu ...
      //       if constexpr (L_has_vars) {
      //             half.noalias() = inv_L.template triangularView<Eigen::Lower>() * diff;
      //             scaled_diff.noalias() = inv_L.template triangularView<Eigen::Lower>().transpose() * half;
      //             partials_of_L.noalias() += scaled_diff * half.transpose();
      //       } else {
      //             half = diff; L_val lower solveInPlace(half); scaled_diff = half; its transpose solveInPlace(scaled_diff);
      //       }
      //       sum_of_half_squared += half.squaredNorm();
      //       ... y partials -scaled_diff, mu partials +scaled_diff ...
      // }
      (void)diff;
      (void)half;
      (void)scaled_diff;
      logp -= 0.5 * sum_of_half_squared;
      if constexpr (L_has_vars) {
            partials_of_L.noalias() -= static_cast<double>(R) * inv_L.transpose();
      }
      return value_of_the_nodes(logp, o, rows_of_the_vars, y_block, N_y * K, mu_block, N_mu * K, L_held, K * K);

}

}  // namespace chunked_functions
}  // namespace nico
