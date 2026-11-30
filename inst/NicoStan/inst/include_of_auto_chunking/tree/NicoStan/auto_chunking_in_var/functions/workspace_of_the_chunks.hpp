#pragma once
//// The workspace of the chunks of a function run chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-550, and his rule "resize once, at the start"): for the R rows of a call, one block of values and one of
//// adjoints, `numbers_of_a_row` numbers a row, for each distinct size of chunk the engine's own visitor makes of R
//// rows (for_each_chunk_of(R, chunk_size_of(R), ...), the stack-free halving, its boundaries unchanged): the normal
//// (largest) chunk's block, and a block of exactly each remainder chunk's size when it differs (as BayesMVP's
//// ws_of_the_last_chunk; the halving makes at most three sizes). Each block is the chain's vector of its own kind
//// (made_once_per_chain::vector_of_the_chain), carved from the one workspace of the chain, sized at the chain's first
//// call (the sizing and filling gradients of the setup, EHMC_pb_multi_thread_samp_fns_RCPP.hpp 774-801 /
//// EHMC_burn_multi_thread_samp_fns_RCPP.hpp 1029-1067, before the seal) and the same block at every later call; a
//// block larger than it was made before the seal is take()'s named error, never a new allocation during sampling.
////
//// Use: scratch of one call only (a chunk's values and adjoints while that chunk runs, forward or reverse); a result
//// the reverse reads later is kept in numbers_of_the_evaluation, never here. Tag is a type of the call site, so two
//// functions never share a block; a function that keeps a block live across two calls of itself in one evaluation
//// must not use this.
////
//// When the R rows are cut at a list's first rows (first_rows_given_for, chunks of many sizes) there is one block, of
//// the list's largest chunk, and every chunk uses its leading rows (a view, nothing resized).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>

namespace nico {
namespace chunked_functions {

//// (the kinds of the blocks of a call site: Tag, which of its sizes, values or adjoints)
template <typename Tag, int Which, bool Adjoints>
struct block_of_the_chunks_of {};

template <typename Tag>
struct workspace_of_the_chunks {

      long numbers_of_a_row = 0;
      //// (the distinct chunk sizes, the normal (largest) first, at most three; a block of values and of adjoints
      ////  for each)
      int count = 0;
      long rows_0 = 0;
      long rows_1 = 0;
      long rows_2 = 0;
      double* values_0 = nullptr;
      double* values_1 = nullptr;
      double* values_2 = nullptr;
      double* adjoints_0 = nullptr;
      double* adjoints_1 = nullptr;
      double* adjoints_2 = nullptr;

      //// (the values / adjoints block of a chunk of n rows: its own size's block, else the leading rows of the largest)
      inline double* values_for(const long n) const {

            if (count > 1 && n == rows_1) return values_1;
            if (count > 2 && n == rows_2) return values_2;
            return values_0;

      }
      inline double* adjoints_for(const long n) const {

            if (count > 1 && n == rows_1) return adjoints_1;
            if (count > 2 && n == rows_2) return adjoints_2;
            return adjoints_0;

      }
      inline Eigen::Map<Eigen::Matrix<double, -1, -1>> values_of_a_chunk(const long n) const {

            return Eigen::Map<Eigen::Matrix<double, -1, -1>>(values_for(n), n, numbers_of_a_row);

      }
      inline Eigen::Map<Eigen::Matrix<double, -1, -1>> adjoints_of_a_chunk(const long n) const {

            return Eigen::Map<Eigen::Matrix<double, -1, -1>>(adjoints_for(n), n, numbers_of_a_row);

      }

};

//// (one size's blocks, from the chain's vectors of their kinds)
template <typename Tag, int Which>
inline double* block_of(const long rows,
                        const long numbers_of_a_row,
                        const bool adjoints) {

      namespace mo = ::nico::made_once_per_chain;
      const Eigen::Index size = static_cast<Eigen::Index>(rows * numbers_of_a_row);
      //// (the block is made at the call site's first call and only borrowed after: the chain's vector is asked for
      ////  its size only when it must grow, which take() allows only before the seal and refuses after it with its
      ////  named error; a block already as large is borrowed as it is, nothing resized or remapped)
      using values_kind = block_of_the_chunks_of<Tag, Which, false>;
      using adjoints_kind = block_of_the_chunks_of<Tag, Which, true>;
      //// (a call site whose block was never made before the seal: stopped here with a named error, before any object
      ////  or memory is made; a stop is uncovered, never a route)
      {
            mo::state_of_a_chain& chain = mo::state_of_this_chain();
            const std::size_t place
                = adjoints ? mo::place_of_the_object<mo::matrix_of_the_workspace<double, -1, 1>, adjoints_kind>()
                           : mo::place_of_the_object<mo::matrix_of_the_workspace<double, -1, 1>, values_kind>();
            if (chain.is_sealed && chain.objects[place] == nullptr) {
                  throw std::runtime_error(std::string("auto-chunking: a block of the chunks of ")
                                           + typeid(Tag).name()
                                           + " first asked for during sampling: it is made only before the seal");
            }
      }
      if (adjoints) {
            auto& block = mo::object_made_once<mo::matrix_of_the_workspace<double, -1, 1>, adjoints_kind>();
            if (block.size() >= size) return block.data();
            return mo::vector_of_the_chain<double, adjoints_kind>(size).data();
      }
      auto& block = mo::object_made_once<mo::matrix_of_the_workspace<double, -1, 1>, values_kind>();
      if (block.size() >= size) return block.data();
      return mo::vector_of_the_chain<double, values_kind>(size).data();

}

//// The workspace of the chunks of R rows, numbers_of_a_row numbers a row: the sizes found by walking the engine's own
//// visitor once, then each size's block taken from the chain's vector of its kind
template <typename Tag>
inline workspace_of_the_chunks<Tag> workspace_of_the_chunks_of(const long R,
                                                               const long numbers_of_a_row,
                                                               const bool with_adjoints) {

      namespace ac = ::nico::auto_chunking;
      workspace_of_the_chunks<Tag> w;
      w.numbers_of_a_row = numbers_of_a_row;
      long largest = 0;
      long last = 0;
      bool more_sizes_than_blocks = false;
      ac::for_each_chunk_of(R, ac::chunk_size_of(R), [&](const long b, const long n) {
            (void)b;
            if (n > largest) largest = n;
            last = n;
            if ((w.count > 0 && n == w.rows_0) || (w.count > 1 && n == w.rows_1) || (w.count > 2 && n == w.rows_2)) {
                  return;
            }
            if (w.count == 0) {
                  w.rows_0 = n;
            } else if (w.count == 1) {
                  w.rows_1 = n;
            } else if (w.count == 2) {
                  w.rows_2 = n;
            } else {
                  more_sizes_than_blocks = true;
                  return;
            }
            ++w.count;
      });
      if (more_sizes_than_blocks || ac::first_rows_given_for(R) != nullptr) {
            //// (a list's chunks, its boundaries as given: one block of the largest, which every chunk but the last uses
            ////  by its leading rows, and the final chunk's own block of exactly its size when that size differs)
            w.count = (last != largest) ? 2 : 1;
            w.rows_0 = largest;
            w.rows_1 = (last != largest) ? last : 0;
            w.rows_2 = 0;
      } else {
            //// (the normal (largest) size first)
            if (w.count > 1 && w.rows_1 > w.rows_0) std::swap(w.rows_0, w.rows_1);
            if (w.count > 2 && w.rows_2 > w.rows_0) std::swap(w.rows_0, w.rows_2);
      }
      if (w.count > 0) {
            w.values_0 = block_of<Tag, 0>(w.rows_0, numbers_of_a_row, false);
            if (with_adjoints) w.adjoints_0 = block_of<Tag, 0>(w.rows_0, numbers_of_a_row, true);
      }
      if (w.count > 1) {
            w.values_1 = block_of<Tag, 1>(w.rows_1, numbers_of_a_row, false);
            if (with_adjoints) w.adjoints_1 = block_of<Tag, 1>(w.rows_1, numbers_of_a_row, true);
      }
      if (w.count > 2) {
            w.values_2 = block_of<Tag, 2>(w.rows_2, numbers_of_a_row, false);
            if (with_adjoints) w.adjoints_2 = block_of<Tag, 2>(w.rows_2, numbers_of_a_row, true);
      }
      return w;

}

}  // namespace chunked_functions
}  // namespace nico
