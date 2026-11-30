#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_MODEL_WORKSPACE_OF_THE_CHUNKS_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_MODEL_WORKSPACE_OF_THE_CHUNKS_HPP

#include <Eigen/Dense>
#include <stan/math/rev/core/vectors_of_the_chain_workspace.hpp>
#include <algorithm>

namespace nicostan {
namespace auto_chunking {

// Persistent chunk-sized workspace adapted from BayesMVP's LC_MVP_workspace_struct
// (BayesMVP/inst/include/BayesMVP/model_workspace.hpp & MVOP_lp_grad_MD_AD_fns.hpp).
struct chunk_workspace_struct {
  chunk_workspace_struct() = default;

  // Persistent O(1)-cleared stamp lookup buffers for write_a_vector_index
  // (eliminates per-evaluation std::sort + std::unique + std::lower_bound).
  //// (their numbers taken from the one workspace of the chain)
  ::nico::made_once_per_chain::matrix_of_the_workspace<int, -1, 1> write_stamp_of_row;
  ::nico::made_once_per_chain::matrix_of_the_workspace<int, -1, 1> write_pos_of_row;
  int current_write_stamp = 0;

  // Cached last-evaluated values for rank() / sort_indices_asc() / sort_indices_desc().
  ::nico::made_once_per_chain::matrix_of_the_workspace<double, -1, 1> values_of_every_row_of_a_held_vector;
#ifdef NICOSTAN_A4_FUSED
  long last_evaluated_vec_op = -1;
  long last_evaluated_vec_eval = -1;
  long last_evaluated_vec_rows = 0;
#endif

  bool is_allocated = false;
  int allocated_chunk_size = 0;
  int current_chunk_size = 0;
  int allocated_max_rows = 0;

  inline void allocate(const int chunk_size,
                       const int,
                       const int,
                       const int) noexcept {
    const int cs = chunk_size;
    if (cs > allocated_chunk_size) allocated_chunk_size = cs;
    current_chunk_size = cs;
    is_allocated = true;
  }

  inline void restore_sizes() noexcept {
    current_chunk_size = allocated_chunk_size;
  }

  inline void reset_sizes() noexcept {
    if (is_allocated && current_chunk_size != allocated_chunk_size) {
      restore_sizes();
    }
  }

  inline void resize_for_chunk(const int chunk_size) noexcept {
    if (current_chunk_size != chunk_size) {
      current_chunk_size = chunk_size;
    }
  }

  // Advance O(1) stamp for write_a_vector_index row table (zeroes only on int32 wraparound).
  inline int next_write_stamp(const int needed_rows) {
    if (needed_rows > allocated_max_rows) {
      const int grown = std::max(needed_rows, allocated_max_rows * 2);
      write_stamp_of_row.setZero(grown);
      write_pos_of_row.setZero(grown);
      allocated_max_rows = grown;
      current_write_stamp = 1;
      return 1;
    }
    ++current_write_stamp;
    if (current_write_stamp <= 0) {
      write_stamp_of_row.head(allocated_max_rows).setZero();
      current_write_stamp = 1;
    }
    return current_write_stamp;
  }
};

}  // namespace auto_chunking
}  // namespace nicostan

#endif
