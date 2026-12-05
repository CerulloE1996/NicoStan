#pragma once
//// The operands of a function run chunk by chunk, and its chunks (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): one store for the evaluation, carved from the workspace of the chain made once before sampling
//// (numbers_of_the_evaluation), filled chunk by chunk in the forward and read chunk by chunk in the reverse. Nothing
//// bigger than min(50, chunk_size) is made during sampling outside it.
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <type_traits>
#include <unistd.h>

namespace nico {
namespace chunked_functions {

//// (doubles in a cache line of this machine, read once at the first gradient, before the seal: one hint of the next
////  chunk a line)
inline const long doubles_of_a_cache_line = std::max(1L, static_cast<long>(sysconf(_SC_LEVEL1_DCACHE_LINESIZE)) / 8);
//// (cut NT2: a call of a few rows, 2 to min(49, chunk_size) - 1, runs by chunks when its elements take more than the
////  bytes of one chunk: its rows times the nested bytes an element of its chunked route took (NT1), read from the slot
////  of its call site (the return address, unique as runs_by_chunks is inlined into each function file), whose second
////  word is the site of the calculator its chunked route called first. Before the seal a site with no slot yet runs
////  by chunks once, so the calculator links it; after the seal the table is only read, and a site with no slot, or
////  none linked, keeps the count's answer: Stan's own body)
__attribute__((noinline)) inline bool a_few_rows_run_by_chunks(const long rows) {

      namespace ac = ::nico::auto_chunking;
      //// (cut NT2 c / FIX-7i: inside stans_own_body (stan_bodies > 0), runs_by_chunks is only checked by the throw
      ////  guards inside Stan bodies, never by a chunked dispatch site; sizes >= min(49, chunk_size) already returned
      ////  true in runs_by_chunks before reaching here, so B03/G04 is unchanged)
      if (ac::evaluation_runs() == false || ac::inside_a_chunk() || ac::state_of_this_thread().stan_bodies > 0
          || ::nico::made_once_per_chain::this_thread_has_a_chain() == false
          || ac::the_bytes_of_one_chunk_are_set() == false || ac::chunks.N_chunks <= 1) {
            return false;
      }
      ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      const std::uintptr_t site = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
      std::uintptr_t calculator = 0;
      if (chain.nt1_table != nullptr) {
            const long mask = chain.nt1_capacity - 1;
            long place = static_cast<long>(((site >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(mask));
            while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != site) place = (place + 1) & mask;
            if (chain.nt1_table[3 * place] == site) calculator = chain.nt1_table[3 * place + 1];
      }
      if (calculator == 0) {
            if (chain.is_sealed) return false;
            chain.nt2_open_site = site;
            chain.nt2_open_rows = rows;
            return true;
      }
      const long mask = chain.nt1_capacity - 1;
      long place = static_cast<long>(((calculator >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(mask));
      while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != calculator) place = (place + 1) & mask;
      if (chain.nt1_table[3 * place] != calculator) return false;
      return static_cast<double>(rows) * static_cast<double>(chain.nt1_table[3 * place + 2])
             > ac::chunks.bytes_of_one_chunk;

}
__attribute__((always_inline)) inline bool runs_by_chunks(const long rows) {

      namespace ac = ::nico::auto_chunking;
      //// (the size first: the same tests, all reads, in another order)
      if (ac::bigger_than_min_of_50_and_chunk_size(rows)) return ac::evaluation_runs() && !ac::inside_a_chunk();
      //// (cut NT2: a few rows by their bytes; one row never)
      return rows >= 2 && ac::chunking_is_on() && a_few_rows_run_by_chunks(rows);

}
//// (the one calculator: the rows of a chunk of the bytes of one chunk NicoStan's calculator sets for the run
////  (M_bytes_per_chain / N_chunks, chunks.bytes_of_one_chunk; never the model's N), over the bytes of one row the
////  caller passes (cut MW1, form (ii)), so a chunk is his calculator's bytes whatever a row holds; X/2, X, 2X are timed
////  by setting N_chunks and the bytes. 0 bytes means the caller counts its own elements, and one chunk or a list of
////  first rows given for these rows keep the engine's chunk_size_of(R), as before; the floor is 1 and the cap the rows)
__attribute__((noinline)) inline long rows_of_a_chunk_by_the_calculator(const long rows,
                                                                        const long bytes_of_a_row) {

      if (rows <= 0) return rows;
      //// (cut NT1: the slot of this call site (the return address; the calculator is noinline so each site has its
      ////  own). Before the seal the site's slot is found or made, the length handed out put in it, and it is left open,
      ////  so a nested scope of its chunks records the bytes its nested tape takes for an element
      ////  (stan/math/rev/core/nested_rev_autodiff.hpp); after the seal those bytes join the bytes of one row, and a site
      ////  not met before the seal stops by name. The bytes of an element are the site's own, whatever its elements)
      long call = -1;
      double nested_bytes_of_an_element = 0.0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain() && ::nico::auto_chunking::chunking_is_on()
          && ::nico::auto_chunking::evaluation_runs()) {
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            const std::uintptr_t site = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
            //// (room for this site and, cut NT2, a waiting site of runs_by_chunks)
            if (!chain.is_sealed && 2 * (chain.nt1_used + 2) > chain.nt1_capacity) {
                  const long capacity = std::max(64L, 2 * chain.nt1_capacity);
                  const std::size_t bytes_of_the_table = static_cast<std::size_t>(3 * capacity) * sizeof(std::uintptr_t);
                  std::uintptr_t* const table = static_cast<std::uintptr_t*>(::nico::made_once_per_chain::take(64, bytes_of_the_table,
                                                                                                               "the table of the nested bytes of each call site of the calculator of a chunk (cut NT1)"));
                  for (long q = 0; q < 3 * capacity; q++) table[q] = 0;
                  for (long q = 0; q < chain.nt1_capacity; q++) {
                        const std::uintptr_t old_site = chain.nt1_table[3 * q];
                        if (old_site == 0) continue;
                        long place = static_cast<long>(((old_site >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(capacity - 1));
                        while (table[3 * place] != 0) place = (place + 1) & (capacity - 1);
                        table[3 * place] = old_site;
                        table[3 * place + 1] = chain.nt1_table[3 * q + 1];
                        table[3 * place + 2] = chain.nt1_table[3 * q + 2];
                        if (chain.nt1_open_call == q) chain.nt1_open_call = place;
                  }
                  //// (cut NT1 b: the old table given back, as grow_keeping gives back its old block)
                  if (chain.nt1_table != nullptr) ::nico::made_once_per_chain::release(static_cast<void*>(chain.nt1_table));
                  chain.nt1_table = table;
                  chain.nt1_capacity = capacity;
            }
            long slot = -1;
            if (chain.nt1_table != nullptr) {
                  long place = static_cast<long>(((site >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(chain.nt1_capacity - 1));
                  while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != site) {
                        place = (place + 1) & (chain.nt1_capacity - 1);
                  }
                  if (chain.nt1_table[3 * place] == site) {
                        slot = place;
                  } else if (!chain.is_sealed) {
                        chain.nt1_table[3 * place] = site;
                        chain.nt1_used += 1;
                        slot = place;
                  }
            }
            if (chain.is_sealed) {
                  if (slot < 0) {
                        throw std::logic_error("auto-chunking: a call site of the calculator of a chunk (" + std::to_string(rows)
                                               + " elements) was not met in this chain's gradients before the seal, so the "
                                               + "nested tape of its chunks was never taken (cut NT1); it is never run unchunked");
                  }
                  nested_bytes_of_an_element = static_cast<double>(chain.nt1_table[3 * slot + 2]);
            } else {
                  call = slot;
                  //// (cut NT1 c: before the seal too, the bytes taken by the gradients before this one, so the gradients
                  ////  that size the workspace cut their chunks by them; 0 at the site's first call)
                  if (slot >= 0) nested_bytes_of_an_element = static_cast<double>(chain.nt1_table[3 * slot + 2]);
                  //// (cut NT2: a site of runs_by_chunks waiting for its first calculator call takes this site in its slot;
                  ////  cut NT2 b: only a call of its own rows, else the wait ends unlinked, so another function's
                  ////  calculator never links it)
                  const bool links_the_waiting_site = chain.nt2_open_site != 0 && rows == chain.nt2_open_rows;
                  const std::uintptr_t waiting = chain.nt2_open_site;
                  chain.nt2_open_site = 0;
                  if (links_the_waiting_site && chain.nt1_table != nullptr) {
                        long place = static_cast<long>(((waiting >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(chain.nt1_capacity - 1));
                        while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != waiting) {
                              place = (place + 1) & (chain.nt1_capacity - 1);
                        }
                        if (chain.nt1_table[3 * place] == 0) {
                              chain.nt1_table[3 * place] = waiting;
                              chain.nt1_used += 1;
                        }
                        chain.nt1_table[3 * place + 1] = site;
                  }
            }
      }
      long length = rows;
      //// (cut NT1: a caller that counts its own elements (0 bytes) still takes its measured nested bytes)
      if ((bytes_of_a_row <= 0 && nested_bytes_of_an_element <= 0.0) || !::nico::auto_chunking::the_bytes_of_one_chunk_are_set()
          || ::nico::auto_chunking::chunks.N_chunks <= 1 || ::nico::auto_chunking::first_rows_given_for(rows) != nullptr) {
            const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(rows);
            length = rows_of_a_chunk > 0 ? rows_of_a_chunk : rows;
      } else {
            //// (compared in doubles before the cast, so a budget past a long never reaches it)
            const double fit = ::nico::auto_chunking::chunks.bytes_of_one_chunk
                               / (static_cast<double>(std::max(0L, bytes_of_a_row)) + nested_bytes_of_an_element);
            if (fit < static_cast<double>(rows)) {
                  //// (cut EQ1: the count taken down to a multiple of 4 at this source, as at chunk_size_of; it is below rows
                  ////  here)
                  const long n = std::max(1L, static_cast<long>(fit));
                  length = n > 4 ? n & ~3L : n;
            }
      }
      if (call >= 0) {
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            chain.nt1_table[3 * call + 1] = static_cast<std::uintptr_t>(length);
            chain.nt1_open_call = call;
            chain.nt1_open_length = length;
      }
      return length;

}
//// (cut NT3: the open calculator slot and the waiting site of runs_by_chunks of a caller, kept while the engine's own
////  calculator call and chunks run inside it, and put back when they end, a throw included: the caller's later nested
////  scopes then measure into the caller's slot, and the engine's calculator never links the caller's waiting site.
////  Before the seal only; after it both are only read)
struct the_callers_open_calculator_slot_kept {

      bool kept = false;
      std::uintptr_t site = 0;
      long length = 0;
      std::uintptr_t waiting_site = 0;
      long waiting_rows = 0;

      the_callers_open_calculator_slot_kept() {

            if (!::nico::made_once_per_chain::this_thread_has_a_chain()) return;
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (chain.is_sealed) return;
            kept = true;
            site = (chain.nt1_table != nullptr && chain.nt1_open_call >= 0 && chain.nt1_open_call < chain.nt1_capacity)
                       ? chain.nt1_table[3 * chain.nt1_open_call]
                       : 0;
            length = chain.nt1_open_length;
            waiting_site = chain.nt2_open_site;
            waiting_rows = chain.nt2_open_rows;
            chain.nt2_open_site = 0;

      }
      //// (cut NT4: the same, and then the slot of a site the forward's calculator gave (the table word at nt1_open_call
      ////  read right after that call, kept on the node) opened with the forward's chunk length, so a chain()'s nested
      ////  scopes measure into the forward's own site; a site of 0, or one not found, opens none, so they charge nothing)
      the_callers_open_calculator_slot_kept(const std::uintptr_t site_to_open,
                                            const long length_to_open)
          : the_callers_open_calculator_slot_kept() {

            if (!kept) return;
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            long slot = -1;
            if (site_to_open != 0 && chain.nt1_table != nullptr) {
                  const long mask = chain.nt1_capacity - 1;
                  long place = static_cast<long>(((site_to_open >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(mask));
                  while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != site_to_open) place = (place + 1) & mask;
                  if (chain.nt1_table[3 * place] == site_to_open) slot = place;
            }
            chain.nt1_open_call = slot;
            chain.nt1_open_length = slot >= 0 ? length_to_open : 0;

      }
      ~the_callers_open_calculator_slot_kept() {

            if (!kept || !::nico::made_once_per_chain::this_thread_has_a_chain()) return;
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (chain.is_sealed) return;
            //// (the slot found again by its site: the engine's calculator call may have grown the table and moved it)
            long slot = -1;
            if (site != 0 && chain.nt1_table != nullptr) {
                  const long mask = chain.nt1_capacity - 1;
                  long place = static_cast<long>(((site >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(mask));
                  while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != site) place = (place + 1) & mask;
                  if (chain.nt1_table[3 * place] == site) slot = place;
            }
            chain.nt1_open_call = slot;
            chain.nt1_open_length = length;
            chain.nt2_open_site = waiting_site;
            chain.nt2_open_rows = waiting_rows;

      }
      the_callers_open_calculator_slot_kept(const the_callers_open_calculator_slot_kept&) = delete;
      the_callers_open_calculator_slot_kept& operator=(const the_callers_open_calculator_slot_kept&) = delete;

};
//// One operand, as the reverse reads it: a number or a var (one for every row), or a column of numbers or of vars
//// whose numbers / nodes sit in the store of the evaluation
struct operand_run_by_chunks {

      bool is_a_column = false;
      bool has_vars = false;
      double number = 0.0;
      stan::math::vari* node = nullptr;
      double* numbers = nullptr;
      stan::math::vari** nodes = nullptr;
      //// (a column read from the nuisance block, as the engine reads it: its values and its gradient in the block,
      ////  no node of its own; row i at i x stride)
      bool reads_the_block = false;
      const double* block_values = nullptr;
      double* block_gradient = nullptr;
      long stride = 1;
      //// (the elements the operand was given, so a hint of the next chunk stops at the last one)
      long rows_of_the_operand = 0;
      //// (a column of parameters the engine holds as a read of the parameters (past the nuisance block): its own vars,
      ////  read in place, row i at i x stride; no store)
      const stan::math::var* vars = nullptr;
      //// (#3 26 Nov, design passed by #2 03:18: a column the engine holds as the result of another operation that is
      ////  neither a read of the nuisance block nor a read of the parameters, read through that operation's own
      ////  replay_at_rows (operations_piece_00.hpp 1071): Stan's own call re-run at a chunk's elements in a nested
      ////  scope, recovered at once. replayed_operation is its place in the pool (-1: none); replay_values its values
      ////  and replay_adjoints the adjoints its readers add, one an element, in the store of the evaluation; the
      ////  adjoints go into the operation's own operands through node_that_replays_a_held_operand below, in a nested
      ////  scope a chunk at a time. Nothing is added into the held operation's own adjoints.)
      long replayed_operation = -1;
      double* replay_values = nullptr;
      double* replay_adjoints = nullptr;
      //// (a column that is Stan's own elementwise function of another operand, held with no store of its own:
      ////  element i's value is value_of(of_operand's value i), worked out where it is read, and an adjoint added at
      ////  element i goes into of_operand at i times partial_of(x_i, value_of(x_i)), Stan's own partial of that
      ////  function. of_operand is a record in the store of the evaluation; records compose, so a function of a
      ////  function is a chain of fixed-size records, never a column of R numbers)
      const struct operand_run_by_chunks* of_operand = nullptr;
      double (*value_of)(double) = nullptr;
      double (*partial_of)(double, double) = nullptr;
      //// (cut EW1: the function's own stock line for what an adjoint adj adds, adjoint_of(adj, x_i, value), when its
      ////  stock rev line is not adj * partial (functions/elementwise_function_run_by_chunks.hpp); else nullptr)
      double (*adjoint_of)(double, double, double) = nullptr;
      //// (the one density design: a column of vars has its partials, one a row, in the store of the evaluation, made
      ////  in the forward; a scalar var has the sum of its rows' partials)
      double* partials = nullptr;
      double partial_of_the_scalar = 0.0;
      //// (the operand's piece of the one workspace of the chunks: one chunk of its values, contiguous, as Stan's own
      ////  Eigen body reads them; taken once for the evaluation at the first chunk, reused for every chunk; only a
      ////  column whose values are not already one contiguous piece takes it)
      double* values_of_a_chunk = nullptr;
      long room_of_a_chunk = 0;
      //// (one number every partial of a column is multiplied by, applied in the reverse as it reads the partials: a
      ////  function whose every partial takes a last factor (Stan's partials *= P of a cdf, the 1 / sum of a softmax)
      ////  sets it once instead of a second pass over the store)
      double factor_of_the_partials = 1.0;
      //// (cut FWP1: the multiple of this column's own partials that its function's forward already added into the
      ////  block's gradient, 0 when none: the node's reverse adds only (adjoint factor - this multiple) times them)
      double multiple_of_the_partials_in_the_gradient = 0.0;
      //// (#3 26 Nov 09:3x, #2's lead 09:24: how a column's partial of row i is taken in the reverse of
      ////  node_of_a_function_run_by_chunks: 0, partials[i], as the forward stored it; 1, the factor alone (every row's
      ////  partial the same number, sum's 1), so no partial is stored; 2, the factor times row i's own value (dot_self's
      ////  2 v_i), read where the reverse reads the operand, so no partial is stored. Stock's callbacks of those
      ////  functions store none either (rev/fun/sum.hpp arena_m.adj() += vi.adj(); rev/fun/dot_self.hpp
      ////  arena_v.adj() += 2.0 * res.adj() * arena_v.val()))
      int kind_of_the_partial = 0;
      //// (a read of the nuisance block: its rows, for zeroing its gradient where first written, as the engine's own
      ////  reverse_of_a_nuisance_column does (operations_piece_02.hpp 432) before it adds; NicoStan's gradient call
      ////  zeroes the block's gradient that way (bridgestan.cpp, zeroed_lazily = true) and after the reverse zeroes
      ////  every place no writer recorded, so an add without the record is lost; set by operand_of, 0 for any other
      ////  operand; the flag set once the whole span is zeroed by add_to_the_adjoint; #2's fix, 25 Nov)
      long rows_of_the_read = 0;
      mutable bool gradient_zeroed_where_first_written = false;
      //// (cut PV1: the operand's values where value(i) reads them, set by node_of_a_function_run_by_chunks::chain()
      ////  at its top for the two plain kinds only (a block read at stride 1: block_values; a column of numbers:
      ////  numbers), from the fields as they stand; nullptr for every other kind and everywhere else, so value(i)
      ////  takes one test instead of five in the reverse's partial lines and returns the same element)
      //// (cut AA1: mutable, so value(i) also sets it at its first read of a plain kind)
      mutable const double* plain_values = nullptr;
      //// (cut PV3: a column of vars' place for its adds in the row-by-row reverse, set there for a replay
      ////  (replay_adjoints) or a block read at stride 1 (block_gradient); nullptr keeps add_to_the_adjoint's chain)
      //// (cut AA1: mutable, so add_to_the_adjoint also sets it at its first add of a replay, or of a block read at
      ////  stride 1 after that first add's zeroing)
      mutable double* plain_adds = nullptr;

      //// (rows [s, s + n) of a read of the block: its gradient zeroed where first written, before the reverse adds)
      __attribute__((always_inline)) inline void zero_the_gradient_of_the_rows_where_first_written(const long s,
                                                                                                    const long n) const {

            if (n > 0) ::nico::auto_chunking::zero_the_nuisance_gradient_first_written(block_gradient + s * stride,
                                                                                      (n - 1) * stride + 1);

      }

      //// (cut FWP1, the one copy of its gate for every density: this column takes its own partials in its function's
      ////  forward, into the block's gradient, when the partials are kind 3, it is a column read from the block at stride
      ////  1, the block is on its own main tape at its own depth, and no loop chunk is open on this chain)
      inline bool can_take_its_partials_in_the_forward(const int kind_of_the_partials) const {

            //// (cut FA1 (2), cdb946f3's ruling (ii): no forward add anywhere. The forward's multiple * p assumed the node's
            ////  adjoint is 1, which nothing on the tape can tell before sampling (3010afb6, the reader graph), so at any
            ////  other adjoint the total m p + (adj f - m) p is not stock's adj (p f). Every node keeps its partials and its
            ////  reverse adds adj * (p * factor), as stock's operands_and_partials. The test before, kept, never compiled)
            (void)kind_of_the_partials;
            return false;
#if 0
            const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            //// (cut GK1: kinds 1 and 2 too, whose reverse already takes a = adj * factor - multiple (:1322) and whose O(1)
            ////  return (:1091-1100) is kind-blind; kind 3 alone before, kept: `return kind_of_the_partials == 3 && ...`)
            return (kind_of_the_partials == 3 || kind_of_the_partials == 1 || kind_of_the_partials == 2) && is_a_column
                   && reads_the_block && stride == 1 && block != nullptr
                   && block->identity_of_the_main_tape == stan::math::ChainableStack::instance_
                   && block->nested_depth_of_the_main_tape == stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size()
                   && !(::nico::made_once_per_chain::this_thread_has_a_chain() && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0);
#endif  //// (end of the test before cut FA1 (2))

      }

      //// (cut FWP1-FW: the partials e of rows [s, s + n) of a read of the block at stride 1 (FWP1's gate) into the
      ////  block's gradient. The engine's one zeroing, told that this caller assigns, gives true only when the rows lie in
      ////  no range of this gradient's record: it records them and writes no zeros, and they are assigned. Otherwise it
      ////  has zeroed them where first written, as ever, and they are added into)
      template <typename E>
      inline void add_the_partials_of_the_rows(const long s,
                                               const long n,
                                               const E& e) const {

            Eigen::Map<Eigen::Array<double, -1, 1>> rows(block_gradient + s, n);
            stan::math::internal::nicostan_nuisance_block_t* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
            if (stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, block_gradient + s, n)) {
                  if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
                        rows.setConstant(e);
                  } else {
                        rows = e;
                  }
                  //// (cut CLM1 (O): rows first written by this assignment hold their whole gradient now, unless a later
                  ////  writer touches them, which the engine's span test sees and gives the run back. So, with the
                  ////  sampler's chunk-local leapfrog step set for this gradient call, the block's rows [first, end) of this
                  ////  column are stepped here, whilst they and their gradient are in the cache, by the sampler's own step
                  ////  function, but only when the engine's one gate takes them into the record's run; this code sets no
                  ////  field of the record itself)
                  if (__builtin_expect(block->chunk_local_leapfrog_step != nullptr, 0)) {
                        const long position = static_cast<long>(block_gradient - block->gradient);
                        const int first = static_cast<int>(position + s);
                        const int end = static_cast<int>(position + s + n);
                        if (::nico::auto_chunking::the_rows_may_be_stepped_inside_a_chunk(block, first, end)) {
                              ::nicostan_chunk_local_leapfrog_step_t* const step = block->chunk_local_leapfrog_step;
                              step->fn_make_the_step_of_the_values_first_to_end(step->NicoStan_pass_over_the_values, first, end);
                        }
                  }
            } else {
                  rows += e;
            }

      }

      //// (row i's partial: into its place, or added into the scalar's sum)
      //// (the three accessors of one element always inlined: in a big function's loop (wiener5_lpdf's) the
      ////  compiler had left value() as a call for every element and every operand)
      __attribute__((always_inline)) inline void take_the_partial(const long i,
                                   const double d) {

            if (is_a_column) {
                  partials[i] = d;
            } else {
                  partial_of_the_scalar += d;
            }

      }

      //// (every partial times f, once the forward has made f: a column keeps f for the reverse, a scalar its sum times f;
      ////  from speed_falls_tree's helper, the same as times_every_partial_of_one below)
      inline void multiply_every_partial_by(const double f) {

            if (is_a_column) {
                  factor_of_the_partials *= f;
            } else {
                  partial_of_the_scalar *= f;
            }

      }

      __attribute__((always_inline)) inline double value(const long i) const {

            //// (cut PV1: a plain kind's values, set by the node's reverse; the same element the tests below read)
            if (plain_values != nullptr) return plain_values[i];
            if (!is_a_column) return number;
            if (of_operand != nullptr) return value_of_the_function_of_an_operand(i);
            //// (cut AA1: a plain kind's place kept at its first read, so every later read is the one test above; the
            ////  same three kinds and places as PV1, PV2 and PV6)
            if (replayed_operation >= 0) {
                  plain_values = replay_values;
                  return replay_values[i];
            }
            if (reads_the_block) {
                  if (stride == 1) plain_values = block_values;
                  return block_values[i * stride];
            }
            if (vars != nullptr) return vars[i * stride].vi_->val_;
            if (has_vars) return nodes[i]->val_;
            plain_values = numbers;
            return numbers[i];

      }
      //// (row i of a column of vars takes x into its adjoint)
      __attribute__((always_inline)) inline void add_to_the_adjoint(const long i,
                                     const double x) const {

            //// (cut AA1: a replay's or a block read's place kept at its first add, so every later add is this one test;
            ////  the same place as the branches below)
            if (plain_adds != nullptr) {
                  plain_adds[i] += x;
                  return;
            }
            if (of_operand != nullptr) {
                  add_to_the_adjoint_of_the_operand_of_the_function(i, x);
            } else if (replayed_operation >= 0) {
                  plain_adds = replay_adjoints;
                  replay_adjoints[i] += x;
            } else if (reads_the_block) {
                  //// (the whole read zeroed where first written at its first add, then marked)
                  if (!gradient_zeroed_where_first_written) {
                        zero_the_gradient_of_the_rows_where_first_written(0, rows_of_the_read);
                        gradient_zeroed_where_first_written = true;
                  }
                  if (stride == 1) plain_adds = block_gradient;
                  block_gradient[i * stride] += x;
            } else if (vars != nullptr) {
                  vars[i * stride].vi_->adj_ += x;
            } else {
                  nodes[i]->adj_ += x;
            }

      }

      //// (the of_operand cases of value() and add_to_the_adjoint(), kept out of those always_inline accessors: records
      ////  compose, so the call reaches value() / add_to_the_adjoint() of the operand again, which cannot be inlined)
      inline double value_of_the_function_of_an_operand(const long i) const {

            return value_of(of_operand->value(i));

      }
      inline void add_to_the_adjoint_of_the_operand_of_the_function(const long i,
                                                                    const double x) const {

            const double x_i = of_operand->value(i);
            //// (cut EW1: the function's own stock line when it gives one)
            if (adjoint_of != nullptr) {
                  of_operand->add_to_the_adjoint(i, adjoint_of(x, x_i, value_of(x_i)));
            } else {
                  of_operand->add_to_the_adjoint(i, x * partial_of(x_i, value_of(x_i)));
            }

      }

};
//// (one operand record copied into the store of the evaluation made once, where it lives until the reverse: for a
////  node that keeps its operands' records, so that the node itself, on Stan's arena, is a few numbers. Two records
////  held inline made a node of about 55 numbers, which the container rule stops)
inline operand_run_by_chunks& a_record_in_the_store_of_the_evaluation(const operand_run_by_chunks& o) {

      const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                         / sizeof(double));
      return *::new (static_cast<void*>(::nico::auto_chunking::numbers_of_the_evaluation(numbers_of_a_record)))
          operand_run_by_chunks(o);

}
//// (the record of a column held as an elementwise function of an operand, in its operation's operands[0].object)
inline const operand_run_by_chunks* record_of_an_elementwise(const ::nico::auto_chunking::operation& op) {

      return static_cast<const operand_run_by_chunks*>(op.operands[0].object);

}
//// (the engine's own passes of such a held column, as forward_of_a_nuisance_column and reverse_of_a_nuisance_column
////  (operations_piece_02.hpp 404-447): a chunk's values into op.values, a chunk's adjoints from op.adjoints, both a
////  chunk's piece of the workspace (size_the_workspace))
inline void forward_of_an_elementwise_of_an_operand(::nico::auto_chunking::operation& op,
                                                    const long b,
                                                    const long n) {

      const operand_run_by_chunks* const r = record_of_an_elementwise(op);
      for (long i = 0; i < n; i++) op.values.coeffRef(i) = r->value(op.rows == nullptr ? b + i : op.rows[i]);

}
inline void reverse_of_an_elementwise_of_an_operand(::nico::auto_chunking::operation& op,
                                                    const long b,
                                                    const long n) {

      const operand_run_by_chunks* const r = record_of_an_elementwise(op);
      for (long i = 0; i < n; i++) r->add_to_the_adjoint(op.rows == nullptr ? b + i : op.rows[i], op.adjoints.coeff(i));

}
//// (one element of such a column as a stan::math::var, for Stan's own calls (a replay at a chunk's elements, max,
////  multinomial, poisson_binomial): its value the function's, its reverse the record's add; a few numbers on the
////  arena, as stock's one vari an element)
class element_of_an_elementwise_vari final : public stan::math::vari {

public:
      const operand_run_by_chunks* const of_;
      double (*const value_of_)(double);
      double (*const partial_of_)(double, double);
      //// (cut EW1: the function's own stock line, when it gives one)
      double (*const adjoint_of_)(double, double, double);
      const long element_;

      element_of_an_elementwise_vari(const operand_run_by_chunks& o,
                                     const long element)
          : stan::math::vari(o.value(element)),
            of_(o.of_operand),
            value_of_(o.value_of),
            partial_of_(o.partial_of),
            adjoint_of_(o.adjoint_of),
            element_(element) {}

      void chain() final {

            //// (cut BC2 a, NL2's form: in a loop chunk's seeded slot pass the element's add lands through a record (a
            ////  function of an operand), not a node: it is not made, the chunk's real reverse made it; a non-zero adjoint is
            ////  noted for the slot the pass seeds)
            ::nico::auto_chunking::off_tls_aux_tables& aux = ::nico::auto_chunking::off_tls_aux();
            if (__builtin_expect(aux.c09_seeded_pass_of_the_evaluation == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                  if (adj_ != 0.0) aux.c09_seeded_pass_reached_an_array = true;
                  return;
            }
            const double x_i = of_->value(element_);
            if (adjoint_of_ != nullptr) {
                  of_->add_to_the_adjoint(element_, adjoint_of_(adj_, x_i, value_of_(x_i)));
            } else {
                  of_->add_to_the_adjoint(element_, adj_ * partial_of_(x_i, value_of_(x_i)));
            }

      }

};
inline stan::math::var var_of_an_element_of_an_elementwise(const operand_run_by_chunks& o,
                                                           const long i) {

      return stan::math::var(new element_of_an_elementwise_vari(o, i));

}
inline const stan::math::var* replay_of_an_elementwise_at_rows(::nico::auto_chunking::operation& op,
                                                                const long* rows,
                                                                const long n) {

      stan::math::var* const x = ::nico::auto_chunking::vars_kept_for_a_read(n);
      const operand_run_by_chunks& r = *record_of_an_elementwise(op);
      for (long i = 0; i < n; i++) {
            new (&x[i]) stan::math::var(var_of_an_element_of_an_elementwise(r, rows == nullptr ? i : rows[i]));
      }
      return x;

}
//// (the whole column in one go: a small column, below min(49, chunk_size) elements, is made as Stan makes it; at that
////  size or more it would make R stan::math::var at once, so it is the named stop, never run (the engine stops before
////  it calls this for a cut column; the test is kept here too); a chunk's elements are replayed by
////  replay_of_an_elementwise_at_rows)
inline const stan::math::var* replay_of_an_elementwise(::nico::auto_chunking::operation& op) {

      if (::nico::auto_chunking::rows_are_cut(op.R)) {
            ::nico::auto_chunking::never_run_unchunked("an elementwise of an operand, replayed whole", op.R);
      }
      return replay_of_an_elementwise_at_rows(op, nullptr, op.R);

}
//// (the hold, as hold_an_arena_column_with_adjoints (operations_piece_02.hpp 244-274) with no values or adjoints of
////  its own: the record says how each element is made; one_piece only below min(49, chunk_size) elements, so its
////  room in the workspace is a chunk's)
inline std::uintptr_t hold_an_elementwise_of_an_operand(const operand_run_by_chunks* record,
                                                        const long m) {

      namespace ac = ::nico::auto_chunking;
      const long k = ac::next_operation();
      ac::operation& op = ac::state_of_this_thread().pool[k];
      op.name = -1;
      op.n_operands = 0;
      op.R = m;
      op.one_piece = !ac::rows_are_cut(m);
      op.folds = false;
      op.selects_one_row = false;
      op.whole = nullptr;
      op.part = nullptr;
      op.gathers = false;
      op.scans = false;
      op.rows = nullptr;
      op.reads_the_nuisance_block = false;
      op.position = 0;
      op.nuisance_stride = 1;
      op.nuisance_values = nullptr;
      op.nuisance_gradient = nullptr;
      op.operands[0].object = record;
      op.forward = &forward_of_an_elementwise_of_an_operand;
      op.reverse = &reverse_of_an_elementwise_of_an_operand;
      op.replay = &replay_of_an_elementwise;
      op.replay_at_rows = &replay_of_an_elementwise_at_rows;
      op.replay_at_rows_of = &replay_of_an_elementwise;
      ac::size_the_workspace(op, 0, 0);
      return static_cast<std::uintptr_t>(k + 1);

}
//// (cut KD1: stanc's data column, Eigen::Map<Eigen::Matrix<double, -1, 1>>, a member of the model over its own
////  storage, alive when the reverse reads it; a const Map, as Stan Math's own temporary ones are, is still copied.
////  Only a Map whose memory outlives the evaluation unchanged may take this path: a non-const Map of this type over
////  a store of the evaluation, which a later reverse may write into, must never be handed to a function as an operand)
template <typename D>
constexpr bool number_column_is_read_in_place_under_kind_3() {

      return std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value;

}
//// (cut KD1: 1 when an operand is a column of numbers that kind 3 copies into the store of the evaluation; the
////  densities choose kind 3 only when their columns of vars outnumber these)
template <typename T>
constexpr int number_column_copied_under_kind_3() {

      using D = std::decay_t<T>;
      return static_cast<int>(!stan::is_stan_scalar<D>::value && stan::is_constant_all<T>::value
                              && !number_column_is_read_in_place_under_kind_3<D>());

}
//// (an operation the engine holds that is only a read of the parameters: hold_a_read_of_the_parameters,
////  operations_piece_02.hpp, its one operand the parameters' own vars)
inline bool is_a_read_of_the_parameters(const ::nico::auto_chunking::operation& op) {

      namespace ac = ::nico::auto_chunking;
      return op.forward == &ac::forward_of_a_parameter_column && op.operands[0].vars != nullptr
             && (op.operands[0].kind == ac::cut_vars || op.operands[0].kind == ac::small_vars);

}
//// (a column of vars is read by a function run chunk by chunk when it is a read of the nuisance block, a read of the
////  parameters or a buffer of vars; a vector the engine holds for another operation is left to the engine's route)
template <typename T>
inline bool rows_are_read_by_chunks(const T& x) {

      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            namespace ac = ::nico::auto_chunking;
            const auto& s = ac::storage_of(const_cast<D&>(x));
            if (s.nico_is_a_nuisance()) return !ac::is_col_array_row_pos(s.nico_nuisance_position());
            if (s.nico_waits()) return false;
            if (s.nico_holds_an_operation()) {
                  const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1];
                  //// (#3 26 Nov: or any other operation with its own replay_at_rows, read through it chunk by chunk:
                  ////  operand_run_by_chunks::replayed_operation; cut RR1: never one with a scan or fold in its held
                  ////  DAG, which no replay reaches at arbitrary rows, so the caller's every_call_taken closes it)
                  return (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                         || is_a_read_of_the_parameters(op)
                         || (op.replay_at_rows != nullptr
                             && ac::op_has_scan_fold_or_concat(static_cast<long>(s.nico_operation()) - 1) == false);
            }
            return !ac::vec_collapse_has_probe_for(x.data(), static_cast<long>(x.size()));
      } else if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
            //// (cut OP1: a row of vars, Eigen's row storage of NicoStan read as rearrangement_run_by_chunks.hpp reads it,
            ////  through the same tests as a column; a nuisance row that is a row of an array of columns is not one
            ////  stretch of the block, so it is left to the named stop of Stan's body)
            namespace ac = ::nico::auto_chunking;
            const auto& s = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x);
            if (s.nico_waits()) return false;
            if (s.nico_is_a_nuisance_row()) return !ac::is_col_array_row_pos(s.nico_nuisance_position());
            if (s.nico_holds_an_operation()) {
                  const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1];
                  //// (cut RR1 / FIX-7m: as a column)
                  return (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                         || is_a_read_of_the_parameters(op)
                         || (op.replay_at_rows != nullptr
                             && ac::op_has_scan_fold_or_concat(static_cast<long>(s.nico_operation()) - 1) == false);
            }
            return !ac::vec_collapse_has_probe_for(x.data(), static_cast<long>(x.size()));
      } else if constexpr (std::is_same<D, std::vector<stan::math::var>>::value) {
            //// (a std::vector of vars the engine holds is read chunk by chunk where it is held, as a held column above,
            ////  never made whole: a read of the nuisance block at stride 1, or an operation the same test passes; the
            ////  strided read of the nuisance block is left to the named stop of Stan's body)
            namespace ac = ::nico::auto_chunking;
            if (!ac::is_a_held_array(x)) return !ac::vec_collapse_has_probe_for(x.data(), static_cast<long>(x.size()));
            if (ac::is_a_nuisance_array(x)) return (ac::nuisance_position_of_array(x) & (std::size_t{1} << 60)) == 0;
            if (!ac::is_a_held_op_array(x)) return false;
            const ac::operation& op
                = ac::state_of_this_thread().pool[static_cast<long>(ac::operation_of_a_held_array(x)) - 1];
            //// (cut RR1 / FIX-7m: as a column)
            return (op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                   || is_a_read_of_the_parameters(op)
                   || (op.replay_at_rows != nullptr
                       && ac::op_has_scan_fold_or_concat(static_cast<long>(ac::operation_of_a_held_array(x)) - 1) == false);
      } else {
            return true;
      }

}
template <typename T>
inline double number_of(const T& x) {

      if constexpr (stan::is_var<std::decay_t<T>>::value) {
            return x.val();
      } else {
            return static_cast<double>(x);
      }

}
//// (#3 26 Nov, design passed by #2 03:18: the reverse of a replayed operand. operand_of makes it before the function's
////  own node, so on the stack it sits under every reader of the operand and runs after all of them have added into
////  replay_adjoints. A chunk at a time, the calculator's chunks: in a nested scope, the held operation's own
////  replay_at_rows at the chunk's elements (Stan's own call, the forward's again), each var's adjoint takes the
////  chunk's adjoints, and the scope's own grad() (its nested part of the stack only; rev/core/grad.hpp starts at
////  end - nested_size()) adds through Stan's own reverse of the call into the operation's own operands; the scope is
////  recovered at once. No set_zero_all_adjoints; nothing added into the held operation's own adjoints.)
//// (cut T20: run a held operand's pure-numbers chunked kernels directly on connected_blocks instead of
////  replaying Stan's whole nested scope when every op in its DAG has forward and reverse on numbers)
inline bool collect_pure_numbers_held_dag(const ::nico::auto_chunking::state_of_the_thread& th,
                                          const long op_id,
                                          const long expected_R,
                                          long* const dag,
                                          int& dag_n,
                                          const int max_dag) {

      namespace ac = ::nico::auto_chunking;
      for (int i = 0; i < dag_n; i++) {
            if (dag[i] == op_id) return true;
      }
      if (op_id < 0 || op_id >= th.taken) return false;
      const ac::operation& op = th.pool[op_id];
      if (op.R != expected_R || op.scans || op.folds || op.selects_one_row || op.one_piece
          || op.concatenates || op.multi_sources != 0 || op.once
          || op.forward == nullptr || op.reverse == nullptr) {
            return false;
      }
      if (op.gathers) {
            if (op.source_rows_of == nullptr || op.source < 0 || op.source >= op.n_operands
                || op.operands[op.source].kind == ac::held_operation) {
                  return false;
            }
      }
      for (int j = 0; j < op.n_operands; j++) {
            const ac::operand& o = op.operands[j];
            if (o.positions != nullptr) return false;
            if (o.kind == ac::held_operation) {
                  if (!collect_pure_numbers_held_dag(th, o.operation, expected_R, dag, dag_n, max_dag)) {
                        return false;
                  }
            } else if (o.kind != ac::cut_numbers && o.kind != ac::cut_numbers_with_adjoints
                       && o.kind != ac::small_numbers && o.kind != ac::cut_integers
                       && o.kind != ac::small_integers && o.kind != ac::cut_vars
                       && o.kind != ac::small_vars && o.kind != ac::one_number
                       && o.kind != ac::one_integer && o.kind != ac::one_var) {
                  return false;
            }
      }
      if (dag_n >= max_dag) return false;
      dag[dag_n++] = op_id;
      return true;

}
inline void note_outer_ptr_if_chunk_open(const ::nico::made_once_per_chain::state_of_a_chain& state,
                                         const void* const vi) {

      if (vi == nullptr) return;
      const std::uintptr_t p_bits = reinterpret_cast<std::uintptr_t>(vi);
      if (p_bits - state.c09_row_window_lo >= state.c09_row_window_len) {
            const std::uintptr_t q
                = static_cast<std::uintptr_t>((static_cast<std::uint64_t>(p_bits >> 3) * 0x9E3779B97F4A7C15ULL) >> 53);
            if (state.c09_outer_mirror != nullptr && state.c09_outer_mirror[2 * q] == p_bits) {
                  state.c09_outer_mirror[2 * q + 1] = state.c09_row_window_lo;
            } else {
                  ::nico::auto_chunking::vec_collapse_note_read(vi, nullptr, true);
            }
      }

}
inline bool run_pure_numbers_held_forward(const long place,
                                          const long rows,
                                          double* const values) {

      namespace ac = ::nico::auto_chunking;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281624L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place, rows, dag, dag_n, 32)) return false;
      const bool chunk_open = ::nico::made_once_per_chain::this_thread_has_a_chain()
                              && (ac::c09_chunk_active_of_this_chain() & 1) != 0;
      if (chunk_open) {
            const ::nico::made_once_per_chain::state_of_a_chain& state
                = ::nico::made_once_per_chain::state_of_this_chain();
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        const ac::operand& o = dop.operands[j];
                        if (o.kind == ac::one_var && o.node != nullptr) {
                              note_outer_ptr_if_chunk_open(state, o.node);
                        } else if (o.kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                  }
            }
      }
      const the_callers_open_calculator_slot_kept the_callers_slot;
      //// (cut CB1: a value of each of the dag_n operations at each element, the calculator's bytes)
      // const long chunk_n = rows_of_a_chunk_by_the_calculator(rows, 0);
      const long chunk_n = rows_of_a_chunk_by_the_calculator(rows, 8L * dag_n);
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = false;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root = th.pool[place];
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  if (chunk_open) {
                        for (int j = 0; j < dop.n_operands; j++) {
                              const ac::operand& o = dop.operands[j];
                              if ((o.kind == ac::cut_vars || o.kind == ac::small_vars) && o.vars != nullptr) {
                                    if (dop.gathers && j == dop.source) {
                                          const long* const sr_list = dop.rows_of_the_source;
                                          const long sr_first = dop.first_of_the_source;
                                          for (long i = 0; i < n; i++) {
                                                const long sr = sr_list != nullptr ? sr_list[i] : sr_first + i;
                                                if (sr >= 0 && sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    } else {
                                          for (long i = 0; i < n; i++) {
                                                const long sr = b + i;
                                                if (sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    }
                              }
                        }
                  }
                  dop.forward(dop, b, n);
            }
            std::memcpy(values + b, root.values.data(), static_cast<std::size_t>(n) * sizeof(double));
      });
      return true;

}
//// (cut BZ_HELD1: zero and record every lazily-zeroed nuisance-block span read by the held DAG before any chunk's
////  reverse adds into block->gradient; without this, block->zeroed_count stays 0 so a later assigning reverse or
////  nicostan_zero_the_rest_of_the_nuisance_gradient overwrites the added nuisance derivatives with 0)
inline void zero_nuisance_reads_of_pure_numbers_held_dag(const ::nico::auto_chunking::state_of_the_thread& th,
                                                         const long* const dag,
                                                         const int dag_n,
                                                         const long rows) {

      namespace ac = ::nico::auto_chunking;
      ac::zero_the_bound_reads_of_a_chunk(rows, 0, rows);
      for (int di = 0; di < dag_n; di++) {
            const ac::operation& dop = th.pool[dag[di]];
            if (dop.reads_the_nuisance_block && dop.nuisance_gradient != nullptr && dop.R > 0) {
                  ac::zero_the_nuisance_gradient_first_written(dop.nuisance_gradient,
                                                               (dop.R - 1) * dop.nuisance_stride + 1);
            }
            for (int j = 0; j < dop.n_operands; j++) {
                  const ac::operand& o = dop.operands[j];
                  if (o.kind == ac::cut_numbers_with_adjoints && o.adjoints != nullptr && o.rows > 0) {
                        ac::zero_the_nuisance_gradient_first_written(o.adjoints,
                                                                     (o.rows - 1) * o.stride + 1);
                  }
            }
      }

}
inline bool run_pure_numbers_held_reverse(const long place,
                                          const long rows,
                                          const double* const adjoints) {

      namespace ac = ::nico::auto_chunking;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281625L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place, rows, dag, dag_n, 32)) return false;
      if (__builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations, 0)) {
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        if (dop.operands[j].kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                              break;
                        }
                  }
            }
      }
      const the_callers_open_calculator_slot_kept the_callers_slot;
      //// (cut CB1: a value and an adjoint of each of the dag_n operations at each element, the calculator's bytes)
      // const long chunk_n = rows_of_a_chunk_by_the_calculator(rows, 0);
      const long chunk_n = rows_of_a_chunk_by_the_calculator(rows, 16L * dag_n);
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = true;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root = th.pool[place];
      const bool single_index_gather
          = dag_n == 1 && root.gathers && root.name == static_cast<int>(::nico::chunked_var::call::of_an_index);
      zero_nuisance_reads_of_pure_numbers_held_dag(th, dag, dag_n, rows);
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  if (single_index_gather == false) dop.forward(dop, b, n);
                  if (di != dag_n - 1) {
                        std::fill(dop.adjoints.data(), dop.adjoints.data() + n, 0.0);
                  }
                  dop.written = true;
            }
            std::memcpy(root.adjoints.data(), adjoints + b, static_cast<std::size_t>(n) * sizeof(double));
            for (int di = dag_n; di-- > 0;) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.reverse(dop, b, n);
            }
      });
      return true;

}
//// (cut T20b: general O(chunk_size) streaming for any scalar density consuming a held pure-numbers DAG,
////  avoiding O(N) replay_values / replay_adjoints / partials stores while staying 100% c09/abort/adj safe)
template <typename T>
inline bool can_stream_pure_numbers_held_operand(const T& x,
                                                 const long rows,
                                                 long& out_place) {

      using D = std::decay_t<T>;
      if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
            namespace ac = ::nico::auto_chunking;
            const auto& s = ac::storage_of(const_cast<D&>(x));
            if (!s.nico_holds_an_operation()) return false;
            const long place = static_cast<long>(s.nico_operation()) - 1;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (place < 0 || place >= th.taken) return false;
            const ac::operation& op = th.pool[place];
            if ((op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                || is_a_read_of_the_parameters(op)) {
                  return false;
            }
            long* const dag
                = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281624L>>(32).data();
            int dag_n = 0;
            if (!collect_pure_numbers_held_dag(th, place, rows, dag, dag_n, 32)) return false;
            out_place = place;
            return true;
      }
      return false;

}
template <typename ChunkFn>
inline bool stream_pure_numbers_held_forward(const long place,
                                             const long rows,
                                             const long chunk_n_of_the_caller,
                                             ChunkFn&& on_chunk) {

      namespace ac = ::nico::auto_chunking;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281624L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place, rows, dag, dag_n, 32)) return false;
      //// (cut CB2: the chunk of the calculator's bytes, a value and an adjoint of each of the dag_n operations and the
      ////  caller's one number at each element, the same in the forward and the reverse of a stream; never longer than the
      ////  caller's, whose buffers were sized from it; cut CB2 b: the caller's open slot back before the chunks, so its
      ////  callbacks' nested scopes measure into the caller's own site)
      long chunk_n;
      {
            const the_callers_open_calculator_slot_kept the_callers_slot;
            chunk_n = std::max(1L, std::min(chunk_n_of_the_caller, rows_of_a_chunk_by_the_calculator(rows, 16L * dag_n + 8)));
      }
      const bool chunk_open = ::nico::made_once_per_chain::this_thread_has_a_chain()
                              && (ac::c09_chunk_active_of_this_chain() & 1) != 0;
      if (chunk_open) {
            ac::off_tls_aux().c09_replay_record_in_the_open_chunk = true;
            const ::nico::made_once_per_chain::state_of_a_chain& state
                = ::nico::made_once_per_chain::state_of_this_chain();
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        const ac::operand& o = dop.operands[j];
                        if (o.kind == ac::one_var && o.node != nullptr) {
                              note_outer_ptr_if_chunk_open(state, o.node);
                        } else if (o.kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                  }
            }
      }
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = false;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root = th.pool[place];
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  if (chunk_open) {
                        for (int j = 0; j < dop.n_operands; j++) {
                              const ac::operand& o = dop.operands[j];
                              if ((o.kind == ac::cut_vars || o.kind == ac::small_vars) && o.vars != nullptr) {
                                    if (dop.gathers && j == dop.source) {
                                          const long* const sr_list = dop.rows_of_the_source;
                                          const long sr_first = dop.first_of_the_source;
                                          for (long i = 0; i < n; i++) {
                                                const long sr = sr_list != nullptr ? sr_list[i] : sr_first + i;
                                                if (sr >= 0 && sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    } else {
                                          for (long i = 0; i < n; i++) {
                                                const long sr = b + i;
                                                if (sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    }
                              }
                        }
                  }
                  dop.forward(dop, b, n);
            }
            on_chunk(b, n, static_cast<const double*>(root.values.data()));
      });
      return true;

}
template <typename ChunkFn>
inline bool stream_pure_numbers_held_reverse(const long place,
                                             const long rows,
                                             const long chunk_n_of_the_caller,
                                             ChunkFn&& on_chunk) {

      namespace ac = ::nico::auto_chunking;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return true;
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281625L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place, rows, dag, dag_n, 32)) return false;
      //// (cut CB2, CB2 b: as in the forward)
      long chunk_n;
      {
            const the_callers_open_calculator_slot_kept the_callers_slot;
            chunk_n = std::max(1L, std::min(chunk_n_of_the_caller, rows_of_a_chunk_by_the_calculator(rows, 16L * dag_n + 8)));
      }
      if (__builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations, 0)) {
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        if (dop.operands[j].kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                              break;
                        }
                  }
            }
      }
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = true;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root = th.pool[place];
      zero_nuisance_reads_of_pure_numbers_held_dag(th, dag, dag_n, rows);
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  dop.forward(dop, b, n);
                  if (di != dag_n - 1) {
                        std::fill(dop.adjoints.data(), dop.adjoints.data() + n, 0.0);
                  }
                  dop.written = true;
            }
            on_chunk(b, n, static_cast<const double*>(root.values.data()), root.adjoints.data());
            for (int di = dag_n; di-- > 0;) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.reverse(dop, b, n);
            }
      });
      return true;

}
//// (cut TH2: the Task 20b pair for two held pure-numbers DAGs in one stream. One dag list, collected for place_a then
////  place_b into the same buffer: collect_pure_numbers_held_dag skips an operation already in it and appends in
////  post-order, so the list is the union of the two DAGs, each operation once, in topological order. Each chunk runs
////  the union's forward once; in the reverse both roots' adjoints are filled by the caller, then the union's reverse
////  runs once from the last back, so an operation of both DAGs takes the adjoints of both. The bodies are the single
////  helpers' lines; the same one place twice returns false)
template <typename ChunkFn>
inline bool stream_pure_numbers_two_held_forward(const long place_a,
                                                 const long place_b,
                                                 const long rows,
                                                 const long chunk_n_of_the_caller,
                                                 ChunkFn&& on_chunk) {

      namespace ac = ::nico::auto_chunking;
      if (place_a == place_b) return false;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281624L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place_a, rows, dag, dag_n, 32)) return false;
      if (!collect_pure_numbers_held_dag(th, place_b, rows, dag, dag_n, 32)) return false;
      //// (cut CB2, CB2 b: as for one held chain, dag_n counting both)
      long chunk_n;
      {
            const the_callers_open_calculator_slot_kept the_callers_slot;
            chunk_n = std::max(1L, std::min(chunk_n_of_the_caller, rows_of_a_chunk_by_the_calculator(rows, 16L * dag_n + 8)));
      }
      const bool chunk_open = ::nico::made_once_per_chain::this_thread_has_a_chain()
                              && (ac::c09_chunk_active_of_this_chain() & 1) != 0;
      if (chunk_open) {
            ac::off_tls_aux().c09_replay_record_in_the_open_chunk = true;
            const ::nico::made_once_per_chain::state_of_a_chain& state
                = ::nico::made_once_per_chain::state_of_this_chain();
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        const ac::operand& o = dop.operands[j];
                        if (o.kind == ac::one_var && o.node != nullptr) {
                              note_outer_ptr_if_chunk_open(state, o.node);
                        } else if (o.kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                  }
            }
      }
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = false;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root_a = th.pool[place_a];
      ac::operation& root_b = th.pool[place_b];
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  if (chunk_open) {
                        for (int j = 0; j < dop.n_operands; j++) {
                              const ac::operand& o = dop.operands[j];
                              if ((o.kind == ac::cut_vars || o.kind == ac::small_vars) && o.vars != nullptr) {
                                    if (dop.gathers && j == dop.source) {
                                          const long* const sr_list = dop.rows_of_the_source;
                                          const long sr_first = dop.first_of_the_source;
                                          for (long i = 0; i < n; i++) {
                                                const long sr = sr_list != nullptr ? sr_list[i] : sr_first + i;
                                                if (sr >= 0 && sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    } else {
                                          for (long i = 0; i < n; i++) {
                                                const long sr = b + i;
                                                if (sr < o.rows) {
                                                      const stan::math::var& v = o.vars[sr * o.stride];
                                                      const std::uintptr_t raw = v.vi_.raw();
                                                      if (raw != 0) {
                                                            if ((raw & 1U) == 0) v.vi_.note_the_read_in_an_open_chunk();
                                                            else (void)v.vi_.get();
                                                      }
                                                }
                                          }
                                    }
                              }
                        }
                  }
                  dop.forward(dop, b, n);
            }
            on_chunk(b, n, static_cast<const double*>(root_a.values.data()), static_cast<const double*>(root_b.values.data()));
      });
      return true;

}
template <typename ChunkFn>
inline bool stream_pure_numbers_two_held_reverse(const long place_a,
                                                 const long place_b,
                                                 const long rows,
                                                 const long chunk_n_of_the_caller,
                                                 ChunkFn&& on_chunk) {

      namespace ac = ::nico::auto_chunking;
      if (place_a == place_b) return false;
      ac::state_of_the_thread& th = ac::state_of_this_thread();
      if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return true;
      long* const dag
          = ::nico::made_once_per_chain::vector_of_the_chain<long, std::integral_constant<long, 2811281625L>>(32).data();
      int dag_n = 0;
      if (!collect_pure_numbers_held_dag(th, place_a, rows, dag, dag_n, 32)) return false;
      if (!collect_pure_numbers_held_dag(th, place_b, rows, dag, dag_n, 32)) return false;
      //// (cut CB2, CB2 b: as in the two-held forward)
      long chunk_n;
      {
            const the_callers_open_calculator_slot_kept the_callers_slot;
            chunk_n = std::max(1L, std::min(chunk_n_of_the_caller, rows_of_a_chunk_by_the_calculator(rows, 16L * dag_n + 8)));
      }
      if (__builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations, 0)) {
            for (int di = 0; di < dag_n; di++) {
                  const ac::operation& dop = th.pool[dag[di]];
                  for (int j = 0; j < dop.n_operands; j++) {
                        if (dop.operands[j].kind == ac::cut_numbers_with_adjoints) {
                              ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                              break;
                        }
                  }
            }
      }
      ac::inside_the_engine inside;
      ac::connected_workspace_scope ws_scope;
      const int d = th.inside;
      if (d >= 1 && d < ac::shared_closing_temps_of_the_thread::max_depths) {
            ac::shared_closing_temps().with_adjoints[d] = true;
      }
      for (int di = 0; di < dag_n; di++) {
            ac::operation& dop = th.pool[dag[di]];
            ac::size_the_workspace(dop, dop.small_values.rows(), chunk_n);
            ac::bind_the_connected_workspace(dop, chunk_n);
            dop.rows = nullptr;
            dop.count_of_the_rows = &dop.requested_rows;
            dop.reads_its_kept_values = false;
            dop.source_rows_given_once = false;
            dop.its_one_numbers_wait_for_the_seed = false;
            dop.one_numbers_waiting_for_the_seed = 0u;
            for (int j = 0; j < ac::operands_in_the_first_lines; j++) {
                  dop.columns_in_the_plan[j] = nullptr;
                  dop.helds_in_the_plan[j] = nullptr;
            }
      }
      ac::operation& root_a = th.pool[place_a];
      ac::operation& root_b = th.pool[place_b];
      zero_nuisance_reads_of_pure_numbers_held_dag(th, dag, dag_n, rows);
      ac::for_each_chunk_of(rows, chunk_n, [&](const long b, const long n) {
            ac::chunks_begun_in_the_thread++;
            for (int di = 0; di < dag_n; di++) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.requested_rows = n;
                  if (dop.gathers) {
                        dop.rows_of_the_source = dop.list_of_the_source;
                        dop.source_rows_of(dop, b, n);
                  }
                  dop.forward(dop, b, n);
                  std::fill(dop.adjoints.data(), dop.adjoints.data() + n, 0.0);
                  dop.written = true;
            }
            on_chunk(b, n, static_cast<const double*>(root_a.values.data()), root_a.adjoints.data(),
                     static_cast<const double*>(root_b.values.data()), root_b.adjoints.data());
            for (int di = dag_n; di-- > 0;) {
                  ac::operation& dop = th.pool[dag[di]];
                  dop.reverse(dop, b, n);
            }
      });
      return true;

}
class node_that_replays_a_held_operand final : public stan::math::vari {

public:
      const long operation_;
      const long rows_;
      //// (cut G11z: not const, its own chain() takes them back to zero once read)
      double* const adjoints_;

      node_that_replays_a_held_operand(const long operation,
                                       const long rows,
                                       double* const adjoints)
          : stan::math::vari(0.0), operation_(operation), rows_(rows), adjoints_(adjoints) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            //// (cut BC2 a: in a seeded slot pass the replay is not run again; its adjoints hold the real reverse's adds)
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == ac::state_of_this_thread().evaluations, 0)) return;
            if (rows_ <= 0) return;
            if (!run_pure_numbers_held_reverse(operation_, rows_, adjoints_)) {
                  const the_callers_open_calculator_slot_kept the_callers_slot;
                  //// (cut CB1 b: an index and an adjoint at each element, and the replay's nested tape measured (NT1) by
                  ////  the count inside_the_engine keeps, raised only while the nested scope opens)
                  ac::for_each_chunk_of(rows_, rows_of_a_chunk_by_the_calculator(rows_, 16), [&](const long s, const long n) {
                        const ac::place_of_the_store eng_place = ac::place_of_the_engine_store();
                        const long saved_ring_next = ac::ring_of_this_thread().next;
                        const long saved_taken = ac::state_of_this_thread().taken;
                        {
                              ac::operation& held = ac::state_of_this_thread().pool[operation_];
                              long* const elements = ac::rows_kept_for_a_read(n);
                              for (long i = 0; i < n; i++) elements[i] = s + i;
                              ::nico::made_once_per_chain::state_of_a_chain* const chain_of_the_replay
                                  = ::nico::made_once_per_chain::this_thread_has_a_chain() ? &::nico::made_once_per_chain::state_of_this_chain() : nullptr;
                              if (chain_of_the_replay != nullptr) chain_of_the_replay->nt1_inside += 1;
                              const stan::math::nested_rev_autodiff nested;
                              if (chain_of_the_replay != nullptr) chain_of_the_replay->nt1_inside -= 1;
                              const stan::math::var* const part = held.replay_at_rows(held, elements, n);
                              if (part == nullptr) {
                                    throw std::domain_error("auto-chunking (B03/G04): a held operand cannot be replayed at its "
                                                            "elements in the reverse (replay_at_rows gave none)");
                              }
                              for (long i = 0; i < n; i++) part[i].vi_->adj_ += adjoints_[s + i];
                              stan::math::grad();
                        }
                        if (ac::ring_of_this_thread().next == saved_ring_next
                            && ac::state_of_this_thread().taken == saved_taken) {
                              ac::back_to_the_engine_place(eng_place);
                        }
                  });
            }
            //// (cut G11z: its readers sit above it on the stack and have all added by now; taken
            ////  back to zero so a later reverse over the same window (a loop chunk's next seeded pass) starts clean)
            std::fill(adjoints_, adjoints_ + rows_, 0.0);

      }

};
//// (the operand's store, taken once for the evaluation: 8 bytes a row, its numbers or its nodes)
//// (#3 26 Nov 09:4x, #2's fix B: kind_of_the_partial as the operand's node will take it (see operand_run_by_chunks);
////  only kind 0 takes the store of the partials, so a partial taken in the reverse (sum 1, dot_self 2 v_i) takes no
////  store that grows with the rows. operand_of(x, rows) below is kind 0, as every caller had it)
template <typename T>
inline operand_run_by_chunks operand_of(const T& x,
                                        const long rows,
                                        const int kind_of_the_partial) {

      operand_run_by_chunks o;
      o.kind_of_the_partial = kind_of_the_partial;
      o.rows_of_the_operand = rows;
      using D = std::decay_t<T>;
      if constexpr (stan::is_stan_scalar<D>::value) {
            o.number = number_of(x);
            if constexpr (stan::is_var<D>::value) {
                  o.has_vars = true;
                  o.node = x.vi_;
            }
      } else {
            o.is_a_column = true;
            o.has_vars = stan::is_var<stan::scalar_type_t<D>>::value;
            //// (cut VV1: a var_value: its values and adjoints read in place as a block at stride 1, as source_of_a_gather
            ////  reads one; rows_of_the_read 0, so nothing of it is zeroed, its adjoints are added into)
            if constexpr (stan::is_var_matrix<D>::value) {
                  namespace ac = ::nico::auto_chunking;
                  //// (cut BC1: its adjoints written in place; one made before the open loop chunk is outer and not in the
                  ////  chunk's reads, so it is flagged as a column of the block is, as source_of_a_gather does)
                  if (::nico::made_once_per_chain::this_thread_has_a_chain()
                      && (ac::c09_chunk_active_of_this_chain() & 1) != 0 && stan::math::ChainableStack::instance_ != nullptr
                      && !stan::math::ChainableStack::instance_->memalloc_.c09_in_window(ac::off_tls_aux().c09_mem_cp, static_cast<const void*>(x.vi_->adj_.data()))) {
                        ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                  }
                  o.has_vars = true;
                  o.reads_the_block = true;
                  o.block_values = x.vi_->val_.data();
                  o.block_gradient = x.vi_->adj_.data();
                  o.stride = 1;
                  if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                  return o;
            }
            if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value
                          || std::is_same<D, Eigen::Matrix<stan::math::var, 1, -1>>::value
                          || std::is_same<D, std::vector<stan::math::var>>::value) {
                  namespace ac = ::nico::auto_chunking;
                  //// (where the operand is held, from a held column's storage or a held array's own header: a read of
                  ////  the nuisance block at its position, or the number of an operation; none when it is not held)
                  bool is_a_nuisance = false;
                  std::size_t position = 0;
                  std::uintptr_t number = 0;
                  if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                        const auto& s = ac::storage_of(const_cast<D&>(x));
                        is_a_nuisance = s.nico_is_a_nuisance();
                        if (is_a_nuisance) position = s.nico_nuisance_position();
                        if (is_a_nuisance && ac::is_col_array_row_pos(position)) {
                              ac::never_run_unchunked("operand_of a held column that no chunked reader reads", rows);
                        }
                        if (!is_a_nuisance && s.nico_holds_an_operation()) number = s.nico_operation();
                  } else if constexpr (std::is_same<D, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                        //// (cut OP1: a held row, read where it is held as a held column is; one no chunked reader reads
                        ////  stops by name here, as a held array does below)
                        const auto& s = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, 1, -1, Eigen::RowMajor>&>(x);
                        if (!rows_are_read_by_chunks(x)) {
                              ac::never_run_unchunked("operand_of a held row that no chunked reader reads", rows);
                        }
                        is_a_nuisance = s.nico_is_a_nuisance_row();
                        if (is_a_nuisance) position = s.nico_nuisance_position();
                        if (!is_a_nuisance && s.nico_holds_an_operation()) number = s.nico_operation();
                  } else {
                        is_a_nuisance = ac::is_a_nuisance_array(x);
                        if (is_a_nuisance) position = ac::nuisance_position_of_array(x);
                        if (ac::is_a_held_op_array(x)) number = ac::operation_of_a_held_array(x);
                        //// (a held array no chunked reader reads, the strided read of the nuisance block or an operation
                        ////  with no route below, stops by name here, whichever caller came)
                        if (ac::is_a_held_array(x) && !rows_are_read_by_chunks(x)) {
                              ac::never_run_unchunked("operand_of a held array that no chunked reader reads", rows);
                        }
                  }
                  if (is_a_nuisance) {
                        //// (cut BC1: inside an open loop chunk this record adds straight into the block's gradient, which
                        ////  no slot's table sees: the flush stops by name if a slot was written (c09_partials_of_the_slots))
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                        auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        o.reads_the_block = true;
                        o.block_values = block->values + position;
                        o.block_gradient = block->gradient + position;
                        o.rows_of_the_read = rows;
                        if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                        return o;
                  }
                  if (number != 0) {
                        const ac::operation& op
                            = ac::state_of_this_thread().pool[static_cast<long>(number) - 1];
                        //// (a column held as an elementwise function of an operand: its record, read where it is,
                        ////  with no store of its values or adjoints; only a reader of kind 0 takes its own partials)
                        if (op.forward == &forward_of_an_elementwise_of_an_operand) {
                              o = *record_of_an_elementwise(op);
                              o.kind_of_the_partial = kind_of_the_partial;
                              o.values_of_a_chunk = nullptr;
                              o.room_of_a_chunk = 0;
                              o.factor_of_the_partials = 1.0;
                              if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                              return o;
                        }
                        if (is_a_read_of_the_parameters(op)) {
                              o.vars = op.operands[0].vars;
                              o.stride = op.operands[0].stride;
                              if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                              return o;
                        }
                        //// (#3 26 Nov: any other held operation with its own replay_at_rows: its values, a chunk at a
                        ////  time in a nested scope recovered at once, into its store of the evaluation; its reverse by
                        ////  node_that_replays_a_held_operand, made here, before the function's own node)
                        if (!(op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                            && op.replay_at_rows != nullptr) {
                              o.replayed_operation = static_cast<long>(number) - 1;
                              //// (cut G11s v2: a replay record bound in an open loop chunk keeps its
                              ////  adjoints between the flush's seeded passes, whatever chunk made its operation)
                              if (::nico::made_once_per_chain::this_thread_has_a_chain()
                                  && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                                    ac::off_tls_aux().c09_replay_record_in_the_open_chunk = true;
                              }
                              o.replay_values = ac::numbers_of_the_evaluation(rows);
                              o.replay_adjoints = ac::numbers_of_the_evaluation(rows);
                              std::fill(o.replay_adjoints, o.replay_adjoints + rows, 0.0);
                              if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                              double* const values = o.replay_values;
                              const long place = o.replayed_operation;
                              if (!run_pure_numbers_held_forward(place, rows, values)) {
                                    const the_callers_open_calculator_slot_kept the_callers_slot;
                                    //// (cut CB1 b: an index and a value at each element, and the replay's nested tape
                                    ////  measured (NT1), as at the replay of the reverse)
                                    ac::for_each_chunk_of(rows, rows_of_a_chunk_by_the_calculator(rows, 16),
                                                          [&](const long b, const long n) {
                                          const ac::place_of_the_store eng_place = ac::place_of_the_engine_store();
                                          const long saved_ring_next = ac::ring_of_this_thread().next;
                                          const long saved_taken = ac::state_of_this_thread().taken;
                                          {
                                                //// (taken again for every chunk, never held across a replay; #2's note 03:2x)
                                                ac::operation& held = ac::state_of_this_thread().pool[place];
                                                long* const elements = ac::rows_kept_for_a_read(n);
                                                for (long i = 0; i < n; i++) elements[i] = b + i;
                                                ::nico::made_once_per_chain::state_of_a_chain* const chain_of_the_replay
                                                    = ::nico::made_once_per_chain::this_thread_has_a_chain() ? &::nico::made_once_per_chain::state_of_this_chain() : nullptr;
                                                if (chain_of_the_replay != nullptr) chain_of_the_replay->nt1_inside += 1;
                                                const stan::math::nested_rev_autodiff nested;
                                                if (chain_of_the_replay != nullptr) chain_of_the_replay->nt1_inside -= 1;
                                                const stan::math::var* const part = held.replay_at_rows(held, elements, n);
                                                if (part == nullptr) {
                                                      throw std::domain_error("auto-chunking (B03/G04): a held operand cannot be "
                                                                              "replayed at its elements (replay_at_rows gave none)");
                                                }
                                                for (long i = 0; i < n; i++) values[b + i] = part[i].val();
                                          }
                                          if (ac::ring_of_this_thread().next == saved_ring_next
                                              && ac::state_of_this_thread().taken == saved_taken) {
                                                ac::back_to_the_engine_place(eng_place);
                                          }
                                    });
                              }
                              new node_that_replays_a_held_operand(o.replayed_operation, rows, o.replay_adjoints);
                              return o;
                        }
                        //// (cut BC1: the same direct write into the block's gradient, bound inside an open loop chunk)
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ac::off_tls_aux().c09_block_column_in_the_open_chunk = true;
                        }
                        o.reads_the_block = true;
                        o.block_values = op.nuisance_values;
                        o.block_gradient = op.nuisance_gradient;
                        o.stride = op.nuisance_stride;
                        o.rows_of_the_read = rows;
                        if (kind_of_the_partial == 0) o.partials = ac::numbers_of_the_evaluation(rows);
                        return o;
                  }
            }
            if constexpr (!stan::is_var<stan::scalar_type_t<D>>::value) {
                  //// (a column of numbers whose partials of the other operands the reverse works out again (kind 3): it
                  ////  is read again after the function has returned, when a temporary argument is gone, so its numbers
                  ////  are copied into the store of the evaluation chunk by chunk by fill_the_rows_of, as Stan's own
                  ////  reverse callbacks copy a data operand they read into the arena (rev/fun/multiply.hpp, arena_t)
                  //// (cut KD1: stanc's data column, a member of the model over its own storage, is alive when the reverse
                  ////  reads it, so it is read in place there too, nothing copied; dot_product.hpp's DP1 gate)
                  if (kind_of_the_partial == 3 && !number_column_is_read_in_place_under_kind_3<D>()) {
                        o.numbers = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
                        return o;
                  }
                  //// (a column of numbers: read in place in the forward, the only pass that reads it; nothing copied)
                  o.numbers = const_cast<double*>(x.data());
                  return o;
            }
            if (kind_of_the_partial == 0) o.partials = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
            double* const store = ::nico::auto_chunking::numbers_of_the_evaluation(rows);
            if (o.has_vars) {
                  static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
                  o.nodes = reinterpret_cast<stan::math::vari**>(store);
            } else {
                  o.numbers = store;
            }
      }
      return o;

}
template <typename T>
inline operand_run_by_chunks operand_of(const T& x,
                                        const long rows) {

      return operand_of(x, rows, 0);

}
//// (rows [s, s + n) of a column operand into its store, in the chunk that reads them)
template <typename T>
inline void fill_the_rows_of(operand_run_by_chunks& o,
                             const T& x,
                             const long s,
                             const long n) {

      using D = std::decay_t<T>;
      if constexpr (!stan::is_stan_scalar<D>::value) {
            //// (the next chunk of this operand, [s + n, s + 2n), hinted to the cache while this chunk runs: one hint a
            ////  cache line, as the engine's own hints of operations_piece_03.hpp; nothing read, nothing made; only the
            ////  kinds whose elements lie one after the other. Here, not in values_of_the_chunk, since every route calls
            ////  this at every chunk, the readers element by element (o.value(i)) as well)
            {
                  const double* const next = !o.has_vars ? o.numbers
                      : o.replayed_operation >= 0 ? o.replay_values
                      : (o.reads_the_block && o.stride == 1) ? o.block_values : nullptr;
                  if (next != nullptr) {
                        const long last = std::min(o.rows_of_the_operand, s + 2 * n);
                        for (long i = s + n; i < last; i += doubles_of_a_cache_line) __builtin_prefetch(next + i, 0, 3);
                  }
            }
            //// (cut PV2: the same three plain kinds as PV1 get their values' place here, where every route passes before
            ////  it reads a chunk, so the forward's value(i) also reads with one test; the place is what value(i) reads)
            if (o.plain_values == nullptr && o.is_a_column && o.of_operand == nullptr) {
                  if (o.replayed_operation >= 0) {
                        o.plain_values = o.replay_values;
                  } else if (o.reads_the_block && o.stride == 1) {
                        o.plain_values = o.block_values;
                  } else if (!o.reads_the_block && o.vars == nullptr && !o.has_vars) {
                        o.plain_values = o.numbers;
                  }
            }
            //// (a column of numbers of kind 3: these rows copied into its store, read again by the reverse; see operand_of)
            if constexpr (!stan::is_var<stan::scalar_type_t<D>>::value && !number_column_is_read_in_place_under_kind_3<D>()) {
                  if (o.kind_of_the_partial == 3) {
                        const auto* const first = x.data();
                        for (long i = s; i < s + n; i++) o.numbers[i] = first[i];
                  }
            }
            //// (cut VV1: a var_value is read in place as a block, never through nodes)
            if constexpr (stan::is_var<stan::scalar_type_t<D>>::value && !stan::is_var_matrix<D>::value) {
                  if (o.reads_the_block || o.vars != nullptr || o.replayed_operation >= 0 || o.of_operand != nullptr) return;
                  const auto* const first = x.data();
                  for (long i = s; i < s + n; i++) o.nodes[i] = first[i].vi_;
            }
      }

}
//// One chunk of an operand as Stan's own body reads it (as_value_column_array_or_scalar of the chunk): a scalar's
//// number, or an Eigen array of the chunk's n values, so that every function runs Stan's own Eigen expressions on
//// each chunk (Eigen's own packet maths, as stock runs them on the whole operand). A column of numbers, or a read of
//// the nuisance block at stride 1, is mapped where it is; any other column of vars has its values read into its
//// piece of the one workspace of the chunks (operand_run_by_chunks::values_of_a_chunk), taken once for the
//// evaluation and reused for every chunk. Call fill_the_rows_of first for the same rows.
using array_of_a_chunk = Eigen::Map<const Eigen::Array<double, -1, 1>>;
using partials_of_a_chunk = Eigen::Map<Eigen::Array<double, -1, 1>>;
template <typename T>
inline auto values_of_the_chunk(operand_run_by_chunks& o,
                                const T& x,
                                const long s,
                                const long n) {

      (void)x;
      using D = std::decay_t<T>;
      if constexpr (stan::is_stan_scalar<D>::value) {
            return o.number;
      } else {
            //// (the next-chunk hint was here; it is now at the top of fill_the_rows_of, which runs first for the same
            ////  rows, so it is given once: the old lines, word for word)
            // {
            //       const double* const next = not o.has_vars ? o.numbers
            //           : o.replayed_operation >= 0 ? o.replay_values
            //           : (o.reads_the_block && o.stride == 1) ? o.block_values : nullptr;
            //       if (next != nullptr) {
            //             const long last = std::min(o.rows_of_the_operand, s + 2 * n);
            //             for (long i = s + n; i < last; i += doubles_of_a_cache_line) __builtin_prefetch(next + i, 0, 3);
            //       }
            // }
            if (!o.has_vars) return array_of_a_chunk(o.numbers + s, n);
            if (o.replayed_operation >= 0) return array_of_a_chunk(o.replay_values + s, n);
            if (o.reads_the_block && o.stride == 1) return array_of_a_chunk(o.block_values + s, n);
            if (o.room_of_a_chunk < n) {
                  o.values_of_a_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                  o.room_of_a_chunk = n;
            }
            double* const v = o.values_of_a_chunk;
            if (o.of_operand != nullptr) {
                  //// (one value of the function an element of the chunk, into the operand's own piece)
                  for (long i = 0; i < n; i++) v[i] = o.value(s + i);
            } else if (o.reads_the_block) {
                  const double* const b = o.block_values + s * o.stride;
                  for (long i = 0; i < n; i++) v[i] = b[i * o.stride];
            } else if (o.vars != nullptr) {
                  const stan::math::var* const p = o.vars + s * o.stride;
                  for (long i = 0; i < n; i++) v[i] = p[i * o.stride].vi_->val_;
            } else {
                  stan::math::vari* const* const p = o.nodes + s;
                  for (long i = 0; i < n; i++) v[i] = p[i]->val_;
            }
            return array_of_a_chunk(v, n);
      }

}
//// (cut SQ1n: add_the_sum_of_the_chunk, defined below, declared here for a one-number operand's sum)
template <typename E>
inline void add_the_sum_of_the_chunk(double& total,
                                     const E& e,
                                     const long n);
//// (the partials of rows [s, s + n) of an operand of vars, d an Eigen expression of the chunk or a number, as stock's
////  partials<k>(ops_partials) = d: a column's into its place in the store of the evaluation, a scalar's summed
////  into its one partial, as Stan's broadcast_array sums them)
template <typename E>
inline void take_the_partials_of_the_chunk(operand_run_by_chunks& o,
                                           const long s,
                                           const long n,
                                           const E& d) {

      //// (a column whose partials the reverse works out again chunk by chunk, kind 3: no store, nothing kept here)
      if (o.is_a_column && o.kind_of_the_partial == 3) return;
      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            if (o.is_a_column) {
                  partials_of_a_chunk(o.partials + s, n).setConstant(d);
            } else {
                  o.partial_of_the_scalar += d * static_cast<double>(n);
            }
      } else {
            if (o.is_a_column) {
                  partials_of_a_chunk(o.partials + s, n) = d;
            } else {
                  //// (cut SQ1n: stock's broadcast sum is one redux over every row, so an expression with no packets adds
                  ////  each element in turn, carried through the chunks; one with packets its packet sum, as before)
                  // o.partial_of_the_scalar += d.sum();
                  add_the_sum_of_the_chunk(o.partial_of_the_scalar, d, n);
            }
      }

}
//// (Stan's last pass of a function whose every partial is multiplied by one number f, partials<k> *= f, for the K
////  operands: a scalar's sum multiplied at once, a column's factor set for the reverse, no pass over the store)
template <int K>
inline void times_every_partial(operand_run_by_chunks (&o)[K],
                                const double f) {

      for (int k = 0; k < K; k++) {
            if (!o[k].has_vars) continue;
            if (o[k].is_a_column) {
                  o[k].factor_of_the_partials *= f;
            } else {
                  o[k].partial_of_the_scalar *= f;
            }
      }

}
inline void times_every_partial_of_one(operand_run_by_chunks& o,
                                       const double f) {

      if (!o.has_vars) return;
      if (o.is_a_column) {
            o.factor_of_the_partials *= f;
      } else {
            o.partial_of_the_scalar *= f;
      }

}
//// (a piece of the one workspace of the chunks for one intermediate of Stan's own body (its to_ref), one chunk
////  long: taken once for the evaluation at the first chunk and filled in for every chunk; a number stays a number)
struct workspace_of_a_chunk {

      double* place = nullptr;
      long room = 0;

      template <typename E>
      inline auto hold(const E& e,
                       const long n) {

            if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
                  return static_cast<double>(e);
            } else {
                  if (room < n) {
                        place = ::nico::auto_chunking::numbers_of_the_evaluation(n);
                        room = n;
                  }
                  partials_of_a_chunk held(place, n);
                  held = e;
                  return array_of_a_chunk(place, n);
            }

      }

      //// (cut NP2: Stan's to_ref_if<B>: held as hold when B, else the lazy expression itself, with nothing written)
      template <bool B, typename E>
      inline auto hold_if(const E& e,
                          const long n) {

            if constexpr (B) {
                  return hold(e, n);
            } else {
                  (void)n;
                  return e;
            }

      }

};
//// (Stan's own log, exp and log1m_exp of numbers, on a chunk: for an Eigen array of numbers Stan's prim log and exp are
////  v.array().log() and v.array().exp() (stan/math/prim/fun/log.hpp, exp.hpp), Eigen's own; log1m_exp is Stan's scalar
////  function on each element, as apply_scalar_unary runs it; a number takes the scalar function)
template <typename E>
inline auto log_of(const E& e) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return std::log(static_cast<double>(e));
      } else {
            return e.log();
      }

}
template <typename E>
inline auto exp_of(const E& e) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return std::exp(static_cast<double>(e));
      } else {
            return e.exp();
      }

}
//// (cut LP1: Stan's log1p of a container is apply_scalar_unary (prim/fun/log1p.hpp :82-83), its scalar log1p on each
////  element with no packets, not Eigen's log1p; before, e.log1p(), kept)
template <typename E>
inline auto log1p_of(const E& e) {

      //// (cut LP1 c: std::log1p in both arms, the value of Stan's log1p for every x >= -1 and NaN; its check stays in
      ////  stock's own order of checks, never in a chunk's arithmetic run before them; the array arm a lambda, no packets)
      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return std::log1p(static_cast<double>(e));
      } else {
            // return e.log1p();
            return e.unaryExpr([](const double x) { return std::log1p(x); });
      }

}
template <typename E>
inline auto log1m_exp_of(const E& e) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return stan::math::log1m_exp(static_cast<double>(e));
      } else {
            return e.unaryExpr([](const double x) { return stan::math::log1m_exp(x); });
      }

}
//// (true when every element of a chunk's test holds: a test of numbers is one bool, of a chunk an Eigen array)
template <typename E>
inline bool every_one_of(const E& e) {

      if constexpr (std::is_same<std::decay_t<E>, bool>::value) {
            return e;
      } else {
            return e.all();
      }

}
template <typename E>
inline bool any_one_of(const E& e) {

      if constexpr (std::is_same<std::decay_t<E>, bool>::value) {
            return e;
      } else {
            return e.any();
      }

}
//// (the sum over a chunk of an Eigen expression or of a number taken n times, as stock's sum of its whole array)
template <typename E>
inline double sum_of_the_chunk(const E& e,
                               const long n) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            return e * static_cast<double>(n);
      } else {
            return e.sum();
      }

}
//// (cut SQ1: the sum over a chunk added into the running total of one stock sum, as stock's sum of its whole array:
////  an expression Eigen reduces with packets (its evaluator has PacketAccessBit) adds its packet sum, the accepted
////  chunked form; one with no packets (a lambda's unaryExpr / binaryExpr, as Stan's apply_scalar_unary / binary) adds
////  each element in turn, stock's sequential redux res = res + e_i carried through every chunk; a number taken n
////  times. total is that one sum's own running total from 0.0, never a sum already holding other terms, as stock
////  forms its sum apart and then adds it)
template <typename E>
inline void add_the_sum_of_the_chunk(double& total,
                                     const E& e,
                                     const long n) {

      if constexpr (std::is_arithmetic<std::decay_t<E>>::value) {
            total += e * static_cast<double>(n);
      } else if constexpr ((static_cast<unsigned int>(Eigen::internal::evaluator<E>::Flags) & Eigen::ActualPacketAccessBit) != 0) {
            total += e.sum();
      } else {
            //// (cut SQ1n b: a column read by (i, 0), a row by (0, i), so an expression with no linear access (a select
            ////  plus a number) is read too; the same elements in the same order)
            // for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); i++) total += e.coeff(i);
            if constexpr (static_cast<int>(E::ColsAtCompileTime) == 1) {
                  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); i++) total += e.coeff(i, 0);
            } else if constexpr (static_cast<int>(E::RowsAtCompileTime) == 1) {
                  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); i++) total += e.coeff(0, i);
            } else {
                  for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(n); i++) total += e.coeff(i);
            }
      }

}
//// The one node of a function run chunk by chunk (the one density design): its value the function's; its reverse,
//// chunk by chunk, adds the adjoint times each row's partial into the operand's var, or into the nuisance block's
//// gradient for a read of the block; a scalar var takes the adjoint times its sum. At most 8 operands, a fixed size.
//// (a function's partial lines that work out every kind-3 column of a chunk at once, each into its own room, the
////  terms its operands share worked out once a row, as stock's one loop does: lines(operands, s, n, rooms), rooms[k]
////  nullptr where no room is asked for)
template <typename L>
struct partial_lines_of_every_column_at_once {
      L lines;
};
template <typename P>
struct takes_every_column_at_once : std::false_type {};
template <typename L>
struct takes_every_column_at_once<partial_lines_of_every_column_at_once<L>> : std::true_type {};
//// (cut NS2 a, cdb946f3's adjoint lines: a function's lines that write the ADDS themselves, stock's expression with the
////  node's real adjoint in its own place: lines(operands, s, n, rooms, adj), rooms[k] nullptr where none is asked for.
////  The node adds the rooms as they are (times 1.0, which is exact). Every column of such a node has factor 1 and no
////  forward add; a one-number operand keeps adj times its partial_of_the_scalar, stock's adj times its broadcast sum)
template <typename L>
struct adjoint_lines_of_every_column_at_once {
      L lines;
};
template <typename L>
struct takes_every_column_at_once<adjoint_lines_of_every_column_at_once<L>> : std::true_type {};
template <typename P>
struct gives_the_adds_itself : std::false_type {};
template <typename L>
struct gives_the_adds_itself<adjoint_lines_of_every_column_at_once<L>> : std::true_type {};
template <int K, typename P = void>
class node_of_a_function_run_by_chunks final : public stan::math::vari {

public:
      static_assert(K >= 1 && K <= 8, "a function run by chunks has 1 to 8 operands");
      // operand_run_by_chunks operands_[8];
      //// (the K operand records in the store of the evaluation made once, where their partials already are, read by
      ////  the reverse of the same gradient; the node itself a few numbers on the arena)
      operand_run_by_chunks* operands_ = nullptr;
      const long rows_;
      const long rows_of_a_chunk_;
      //// (the order of the adds of the function's own stock callback: false = operand by operand, as
      ////  operands_and_partials.hpp 375-396 (every density and every function built on it); true = row by row with
      ////  every operand's add at each row, as rev/fun/dot_product.hpp 49-52 when both operands are vars. Set by the
      ////  function's file right after it makes the node, from the stock callback that function uses)
      bool adds_row_by_row_ = false;
      //// (the partials of a column of kind 3, worked out again by the reverse chunk by chunk: the function's own partial
      ////  lines, kept by value, holding only numbers and pointers into storage that lives until the reverse, as the node
      ////  on the arena is never destroyed; a char when there is none, in the padding after the bool above)
      static_assert(std::is_void<P>::value || std::is_trivially_destructible<P>::value,
                    "a partial-lines object holds only numbers and pointers");
      std::conditional_t<std::is_void<P>::value, char, P> partials_of_a_chunk_;

      node_of_a_function_run_by_chunks(const double value,
                                       const operand_run_by_chunks* operands,
                                       const long rows,
                                       const long rows_of_a_chunk)
          : stan::math::vari(value), rows_(rows), rows_of_a_chunk_(rows_of_a_chunk) {

            // for (int k = 0; k < K; k++) operands_[k] = operands[k];
            static_assert(alignof(operand_run_by_chunks) <= alignof(double),
                          "an operand record fits the alignment of the numbers of the store");
            static_assert(std::is_trivially_destructible<operand_run_by_chunks>::value,
                          "an operand record in the store needs no destructor");
            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(K) * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            for (int k = 0; k < K; k++) ::new (static_cast<void*>(operands_ + k)) operand_run_by_chunks(operands[k]);

      }
      //// (with the function's own partial lines, for its columns of kind 3; the operand records as above)
      template <typename Q = P, std::enable_if_t<!std::is_void<Q>::value, int> = 0>
      node_of_a_function_run_by_chunks(const double value,
                                       const operand_run_by_chunks* operands,
                                       const long rows,
                                       const long rows_of_a_chunk,
                                       const Q& partials_of_a_chunk)
          : stan::math::vari(value), rows_(rows), rows_of_a_chunk_(rows_of_a_chunk),
            partials_of_a_chunk_(partials_of_a_chunk) {

            const long numbers_of_a_record = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1)
                                                               / sizeof(double));
            double* const place = ::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(K) * numbers_of_a_record);
            operands_ = reinterpret_cast<operand_run_by_chunks*>(place);
            for (int k = 0; k < K; k++) ::new (static_cast<void*>(operands_ + k)) operand_run_by_chunks(operands[k]);

      }
      void chain() final {

            const double a_of_the_node = this->adj_;
            //// (cut BC2 a, NL2's form: in a loop chunk's seeded slot pass, a node with any operand whose adds land elsewhere
            ////  than a node (the parameter block, a replay's adjoints, a record) returns here, the chunk's real reverse having
            ////  made its adds; a non-zero adjoint is noted for the slot the pass seeds. One test a node, none an add)
            {
                  ::nico::auto_chunking::off_tls_aux_tables& aux = ::nico::auto_chunking::off_tls_aux();
                  if (__builtin_expect(aux.c09_seeded_pass_of_the_evaluation == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) {
                        bool adds_land_elsewhere_than_a_node = false;
                        for (int k = 0; k < K; k++) {
                              const operand_run_by_chunks& o = operands_[k];
                              if (o.has_vars && (o.reads_the_block || o.replayed_operation >= 0 || o.of_operand != nullptr)) {
                                    adds_land_elsewhere_than_a_node = true;
                              }
                        }
                        if (adds_land_elsewhere_than_a_node) {
                              if (a_of_the_node != 0.0) aux.c09_seeded_pass_reached_an_array = true;
                              return;
                        }
                  }
            }
            //// (cut FWP1: a node every operand of vars of which is a column whose partials the forward already added at the
            ////  node's adjoint times its factor has nothing to add: a term of target, adjoint 1, returns here, O(1))
            {
                  bool an_operand_takes_more = false;
                  for (int k = 0; k < K; k++) {
                        const operand_run_by_chunks& o = operands_[k];
                        if (!o.has_vars) continue;
                        if (!o.is_a_column || a_of_the_node * o.factor_of_the_partials != o.multiple_of_the_partials_in_the_gradient) {
                              an_operand_takes_more = true;
                        }
                  }
                  if (!an_operand_takes_more) return;
            }
            //// (cut PV1: each column operand of a plain kind gets its values' place, so value(i) in the partial lines
            ////  and in kind 2 below reads it with one test; the place is what value(i) reads for that kind today)
            for (int k = 0; k < K; k++) {
                  operand_run_by_chunks& o = operands_[k];
                  const bool plain = o.is_a_column && o.of_operand == nullptr && o.replayed_operation < 0;
                  if (o.is_a_column && o.of_operand == nullptr && o.replayed_operation >= 0) {
                        //// (#3's point 2: a replayed operation's values, contiguous, as value(i) reads them)
                        o.plain_values = o.replay_values;
                  } else if (plain && o.reads_the_block && o.stride == 1) {
                        o.plain_values = o.block_values;
                  } else if (plain && !o.reads_the_block && o.vars == nullptr && !o.has_vars) {
                        o.plain_values = o.numbers;
                  }
            }
            //// (stock's order of the adds, operands_and_partials.hpp 375-396: operand 1 whole, then operand 2 whole, ...
            ////  and each operand's rows first to last. So the loop is operand, then chunk, then row: whatever the chunk
            ////  boundaries, every place gets its adds in stock's order, also when two operands share a var at different
            ////  rows (the same vector passed twice, a held or strided read of the same vars). A scalar operand takes its
            ////  add in its own place among the operands, as stock's edge does)
            // for (int k = 0; k < K; k++) {
            //       const operand_run_by_chunks& o = operands_[k];
            //       if (o.has_vars && !o.is_a_column) o.node->adj_ += a_of_the_node * o.partial_of_the_scalar;
            // }
            //// (the chunks in the forward's order, first to last: the order from the last chunk back, tried in
            ////  speed_falls_tree, made the reads of the nuisance block slower in its timing, so it is kept only as a
            ////  comment; each operand's factor taken into the adjoint once)
            // const long last_first_row = ((rows_ - 1) / rows_of_a_chunk_) * rows_of_a_chunk_;
            // for (long s = last_first_row; s >= 0; s -= rows_of_a_chunk_) {
            //// (the chunks of the engine's own visitor, the stack-free halving at the calculator's chunk size, so the
            ////  reverse's chunks are the ones the workspace of the chunks is made for (workspace_of_the_chunks.hpp))
            if (adds_row_by_row_) {
                  //// (cut RB1: a column of kind 3 takes its chunk's partials from the function's lines that take every
                  ////  column at once, worked out once a chunk into its room before the chunk's elements; the adds then
                  ////  come element by element in stock's order, each reading its room. With no such lines: stopped)
                  double** rooms_of_the_rows = nullptr;
                  for (int k = 0; k < K; k++) {
                        if (operands_[k].has_vars && operands_[k].is_a_column && operands_[k].kind_of_the_partial == 3) {
                              if constexpr (takes_every_column_at_once<P>::value) {
                                    if (rooms_of_the_rows == nullptr) {
                                          double* const room = ::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(K) * rows_of_a_chunk_);
                                          rooms_of_the_rows = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(K));
                                          for (int j = 0; j < K; j++) rooms_of_the_rows[j] = nullptr;
                                          for (int j = 0; j < K; j++) {
                                                const operand_run_by_chunks& q = operands_[j];
                                                if (q.has_vars && q.is_a_column && q.kind_of_the_partial == 3) {
                                                      rooms_of_the_rows[j] = room + static_cast<long>(j) * rows_of_a_chunk_;
                                                }
                                          }
                                    }
                              } else {
                                    ::nico::auto_chunking::never_run_unchunked("a column of kind 3 added element by element",
                                                                               rows_);
                              }
                        }
                  }
                  //// (row by row, every operand at each row in operand order, the rows first to last: stock's order
                  ////  whatever the chunk boundaries; the scalar operands first, as no row-by-row stock callback has one)
                  for (int k = 0; k < K; k++) {
                        const operand_run_by_chunks& o = operands_[k];
                        if (o.has_vars && !o.is_a_column) o.node->adj_ += a_of_the_node * o.partial_of_the_scalar;
                  }
                  if (rows_ <= 0) return;
                  //// (cut PV3, #3's design: each column of vars' place for its adds, taken once, for the two plain kinds
                  ////  the chain below would choose for it: a replay, replay_adjoints; a block read at stride 1,
                  ////  block_gradient. nullptr keeps the chain; the adds and their order are the same)
                  for (int k = 0; k < K; k++) {
                        operand_run_by_chunks& o = operands_[k];
                        if (!o.has_vars || !o.is_a_column || o.of_operand != nullptr) continue;
                        if (o.replayed_operation >= 0) {
                              o.plain_adds = o.replay_adjoints;
                        } else if (o.reads_the_block && o.stride == 1) {
                              o.plain_adds = o.block_gradient;
                        }
                  }
                  ::nico::auto_chunking::for_each_chunk_of(rows_, rows_of_a_chunk_, [&](const long s, const long n) {
                        const long e = s + n;
                        //// (the next chunk, [e, e + n), of every column operand: its partials or values and what this body
                        ////  adds into, hinted ahead)
                        {
                              const long last = std::min(rows_, e + n);
                              for (int k = 0; k < K; k++) {
                                    const operand_run_by_chunks& o = operands_[k];
                                    if (!o.has_vars || !o.is_a_column) continue;
                                    const double* values_ahead = nullptr;
                                    double* adds_ahead = nullptr;
                                    if (o.kind_of_the_partial == 0) values_ahead = o.partials;
                                    if (o.replayed_operation >= 0) {
                                          if (o.kind_of_the_partial == 2) values_ahead = o.replay_values;
                                          adds_ahead = o.replay_adjoints;
                                    } else if (o.reads_the_block && o.stride == 1) {
                                          if (o.kind_of_the_partial == 2) values_ahead = o.block_values;
                                          adds_ahead = o.block_gradient;
                                    }
                                    for (long i = e; i < last; i += doubles_of_a_cache_line) {
                                          if (values_ahead != nullptr) __builtin_prefetch(values_ahead + i, 0, 3);
                                          if (adds_ahead != nullptr) __builtin_prefetch(adds_ahead + i, 1, 3);
                                    }
                              }
                        }
                        for (int k = 0; k < K; k++) {
                              const operand_run_by_chunks& o = operands_[k];
                              if (o.has_vars && o.is_a_column && o.reads_the_block) {
                                    o.zero_the_gradient_of_the_rows_where_first_written(s, n);
                              }
                        }
                        //// (cut RB1: the chunk's kind-3 partials, every such column at once, before its elements)
                        if constexpr (gives_the_adds_itself<P>::value) {
                              //// (cut NS2 a: lines that write the adds, given the node's real adjoint)
                              if (rooms_of_the_rows != nullptr) partials_of_a_chunk_.lines(operands_, s, n, rooms_of_the_rows, a_of_the_node);
                        } else if constexpr (takes_every_column_at_once<P>::value) {
                              if (rooms_of_the_rows != nullptr) partials_of_a_chunk_.lines(operands_, s, n, rooms_of_the_rows);
                        }
                        for (long i = s; i < e; i++) {
                              for (int k = 0; k < K; k++) {
                                    const operand_run_by_chunks& o = operands_[k];
                                    if (!o.has_vars || !o.is_a_column) continue;
                                    //// (#3 09:3x: the row's partial as the operand's kind_of_the_partial says)
                                    const double p_i = o.kind_of_the_partial == 0   ? o.partials[i]
                                                       : o.kind_of_the_partial == 1 ? 1.0
                                                       : o.kind_of_the_partial == 3 ? rooms_of_the_rows[k][i - s]
                                                                                    : o.value(i);
                                    //// (cut FA1: with no forward add, stock's grouping, the row's partial times its factor
                                    ////  first (partials[n] *= cdf), then the adjoint; the grouping before, kept)
                                    // const double d = (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient) * p_i;
                                    //// (cut NS2 a: a kind-3 column of lines that write the adds takes its room as it is)
                                    const double d = (gives_the_adds_itself<P>::value && o.kind_of_the_partial == 3) ? p_i
                                                     : o.multiple_of_the_partials_in_the_gradient == 0.0
                                                         ? a_of_the_node * (p_i * o.factor_of_the_partials)
                                                         : (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient) * p_i;
                                    if (o.plain_adds != nullptr) {
                                          o.plain_adds[i] += d;
                                    } else if (o.of_operand != nullptr) {
                                          o.add_to_the_adjoint(i, d);
                                    } else if (o.replayed_operation >= 0) {
                                          o.replay_adjoints[i] += d;
                                    } else if (o.reads_the_block) {
                                          o.block_gradient[i * o.stride] += d;
                                    } else if (o.vars != nullptr) {
                                          o.vars[i * o.stride].vi_->adj_ += d;
                                    } else {
                                          o.nodes[i]->adj_ += d;
                                    }
                              }
                        }
                  });
                  return;
            }
            //// (cut NS2 a b, cdb946f3's gap: a node whose lines write the adds takes each one-number operand's adj times
            ////  its partial_of_the_scalar first, stock's operands_and_partials node before the inner nodes; the lines may
            ////  then add that operand's further adds into operands[k].node->adj_ in stock's order. The final loop below
            ////  skips these operands)
            if constexpr (gives_the_adds_itself<P>::value) {
                  for (int k = 0; k < K; k++) {
                        const operand_run_by_chunks& o = operands_[k];
                        if (o.has_vars && o.is_a_column == false) o.node->adj_ += a_of_the_node * o.partial_of_the_scalar;
                  }
            }
            //// (the room of one chunk's partials of a column of kind 3, taken once before the operands, from the
            ////  workspace; none when the node has no partial lines)
            double* room_of_the_partials = nullptr;
            //// (the K places of the columns' rooms the lines are handed, in the store of the evaluation, taken once here,
            ////  in place of two fixed arrays of 8)
            double** rooms_of_the_columns = nullptr;
            if constexpr (!std::is_void<P>::value) {
                  const long numbers_of_the_rooms = takes_every_column_at_once<P>::value
                                                        ? static_cast<long>(K) * rows_of_a_chunk_
                                                        : rows_of_a_chunk_;
                  room_of_the_partials = ::nico::auto_chunking::numbers_of_the_evaluation(numbers_of_the_rooms);
                  static_assert(sizeof(double*) == sizeof(double), "a place fits in one number");
                  rooms_of_the_columns = reinterpret_cast<double**>(::nico::auto_chunking::numbers_of_the_evaluation(K));
            }
            //// (lines that take every column at once, with two or more kind-3 columns: one pass over the chunks, the
            ////  lines once a chunk into one room per column, then each column's adds in operand order. The adds of two
            ////  columns that hold one and the same node come chunk by chunk rather than column after column: the same
            ////  sum in another order, which differs from stock in rounding alone, and only for a node in two operands)
            bool the_kind_3_columns_are_done = false;
            if constexpr (takes_every_column_at_once<P>::value) {
                  int columns_of_kind_3 = 0;
                  for (int k = 0; k < K; k++) {
                        const operand_run_by_chunks& o = operands_[k];
                        if (o.has_vars && o.is_a_column && o.kind_of_the_partial == 3) columns_of_kind_3++;
                  }
                  if (columns_of_kind_3 >= 2 && rows_ > 0) {
                        the_kind_3_columns_are_done = true;
                        double** const rooms = rooms_of_the_columns;
                        for (int k = 0; k < K; k++) rooms[k] = nullptr;
                        for (int k = 0; k < K; k++) {
                              const operand_run_by_chunks& o = operands_[k];
                              if (o.has_vars && o.is_a_column && o.kind_of_the_partial == 3) {
                                    rooms[k] = room_of_the_partials + static_cast<long>(k) * rows_of_a_chunk_;
                              }
                        }
                        ::nico::auto_chunking::for_each_chunk_of(rows_, rows_of_a_chunk_, [&](const long s, const long n) {
                              const long e = s + n;
                              //// (cut NS2 a: lines that write the adds are given the node's real adjoint)
                              // partials_of_a_chunk_.lines(operands_, s, n, rooms);
                              if constexpr (gives_the_adds_itself<P>::value) {
                                    partials_of_a_chunk_.lines(operands_, s, n, rooms, a_of_the_node);
                              } else {
                                    partials_of_a_chunk_.lines(operands_, s, n, rooms);
                              }
                              for (int k = 0; k < K; k++) {
                                    if (rooms[k] == nullptr) continue;
                                    const operand_run_by_chunks& o = operands_[k];
                                    //// (cut FA1: with no forward add and a factor, stock's grouping: the chunk's partials
                                    ////  times the factor first (partials[n] *= cdf), then the adjoint; cut NS2 a: the adds
                                    ////  written by the lines are taken as they are, times 1.0)
                                    const bool factor_on_the_rows = gives_the_adds_itself<P>::value == false
                                                                    && o.multiple_of_the_partials_in_the_gradient == 0.0 && o.factor_of_the_partials != 1.0;
                                    if (factor_on_the_rows) {
                                          double* const q_of_the_factor = rooms[k];
                                          for (long j = 0; j < n; j++) q_of_the_factor[j] *= o.factor_of_the_partials;
                                    }
                                    const double* const q = rooms[k];
                                    // const double a = (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                                    const double a = gives_the_adds_itself<P>::value ? 1.0
                                                     : factor_on_the_rows
                                                         ? a_of_the_node
                                                         : (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                                    if (o.of_operand != nullptr) {
                                          for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * q[i - s]);
                                    } else if (o.replayed_operation >= 0) {
                                          double* const r = o.replay_adjoints;
                                          for (long i = s; i < e; i++) r[i] += a * q[i - s];
                                    } else if (o.reads_the_block) {
                                          double* const g = o.block_gradient;
                                          const long stride = o.stride;
                                          o.zero_the_gradient_of_the_rows_where_first_written(s, e - s);
                                          if (stride == 1) {
                                                for (long i = s; i < e; i++) g[i] += a * q[i - s];
                                          } else {
                                                for (long i = s; i < e; i++) g[i * stride] += a * q[i - s];
                                          }
                                    } else if (o.vars != nullptr) {
                                          const stan::math::var* const v = o.vars;
                                          const long stride = o.stride;
                                          for (long i = s; i < e; i++) v[i * stride].vi_->adj_ += a * q[i - s];
                                    } else {
                                          stan::math::vari* const* const nodes = o.nodes;
                                          for (long i = s; i < e; i++) nodes[i]->adj_ += a * q[i - s];
                                    }
                              }
                        });
                  }
            }
            for (int k = 0; k < K; k++) {
                  const operand_run_by_chunks& o = operands_[k];
                  if (!o.has_vars) continue;
                  if (the_kind_3_columns_are_done && o.is_a_column && o.kind_of_the_partial == 3) continue;
                  if (!o.is_a_column) {
                        //// (cut NS2 a b: a node whose lines write the adds took this add first, above)
                        if constexpr (gives_the_adds_itself<P>::value) continue;
                        o.node->adj_ += a_of_the_node * o.partial_of_the_scalar;
                        continue;
                  }
                  if (rows_ <= 0) continue;
                  //// (#3 26 Nov 09:3x: a column whose partial is the factor alone or the factor times its own value
                  ////  (kind_of_the_partial 1 or 2: sum, dot_self) takes it here, with no partials read; each add is
                  ////  stock's own: sum's adj, dot_self's (2 adj) v_i, the factor 2 times adj being exact. The kind of
                  ////  the read chosen once a chunk, as below; every other column keeps the stored-partials loops below)
                  if (o.kind_of_the_partial == 1 || o.kind_of_the_partial == 2) {
                        const double a = (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                        const bool times_the_value = o.kind_of_the_partial == 2;
                        ::nico::auto_chunking::for_each_chunk_of(rows_, rows_of_a_chunk_, [&](const long s, const long n) {
                              const long e = s + n;
                              //// (the next chunk, [e, e + n): what this body reads and adds into, hinted ahead)
                              {
                                    const long last = std::min(rows_, e + n);
                                    const double* values_ahead = nullptr;
                                    double* adds_ahead = nullptr;
                                    if (o.replayed_operation >= 0) {
                                          values_ahead = o.replay_values;
                                          adds_ahead = o.replay_adjoints;
                                    } else if (o.reads_the_block && o.stride == 1) {
                                          values_ahead = o.block_values;
                                          adds_ahead = o.block_gradient;
                                    }
                                    for (long i = e; i < last; i += doubles_of_a_cache_line) {
                                          if (times_the_value && values_ahead != nullptr) __builtin_prefetch(values_ahead + i, 0, 3);
                                          if (adds_ahead != nullptr) __builtin_prefetch(adds_ahead + i, 1, 3);
                                    }
                              }
                              if (o.of_operand != nullptr) {
                                    if (times_the_value) {
                                          for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * o.value(i));
                                    } else {
                                          for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a);
                                    }
                              } else if (o.replayed_operation >= 0) {
                                    double* const r = o.replay_adjoints;
                                    const double* const x = o.replay_values;
                                    if (times_the_value) {
                                          for (long i = s; i < e; i++) r[i] += a * x[i];
                                    } else {
                                          for (long i = s; i < e; i++) r[i] += a;
                                    }
                              } else if (o.reads_the_block) {
                                    double* const g = o.block_gradient;
                                    const double* const x = o.block_values;
                                    const long stride = o.stride;
                                    o.zero_the_gradient_of_the_rows_where_first_written(s, e - s);
                                    if (times_the_value) {
                                          for (long i = s; i < e; i++) g[i * stride] += a * x[i * stride];
                                    } else {
                                          for (long i = s; i < e; i++) g[i * stride] += a;
                                    }
                              } else if (o.vars != nullptr) {
                                    const stan::math::var* const v = o.vars;
                                    const long stride = o.stride;
                                    if (times_the_value) {
                                          for (long i = s; i < e; i++) {
                                                stan::math::vari* const vi = v[i * stride].vi_;
                                                vi->adj_ += a * vi->val_;
                                          }
                                    } else {
                                          for (long i = s; i < e; i++) v[i * stride].vi_->adj_ += a;
                                    }
                              } else {
                                    stan::math::vari* const* const nodes = o.nodes;
                                    if (times_the_value) {
                                          for (long i = s; i < e; i++) nodes[i]->adj_ += a * nodes[i]->val_;
                                    } else {
                                          for (long i = s; i < e; i++) nodes[i]->adj_ += a;
                                    }
                              }
                        });
                        continue;
                  }
                  ::nico::auto_chunking::for_each_chunk_of(rows_, rows_of_a_chunk_, [&](const long s, const long n) {
                        const long e = s + n;
                        //// (the next chunk, [e, e + n): its partials and what this body adds into, hinted ahead)
                        {
                              const long last = std::min(rows_, e + n);
                              double* adds_ahead = nullptr;
                              if (o.replayed_operation >= 0) {
                                    adds_ahead = o.replay_adjoints;
                              } else if (o.reads_the_block && o.stride == 1) {
                                    adds_ahead = o.block_gradient;
                              }
                              for (long i = e; i < last; i += doubles_of_a_cache_line) {
                                    if (o.partials != nullptr) __builtin_prefetch(o.partials + i, 0, 3);
                                    if (adds_ahead != nullptr) __builtin_prefetch(adds_ahead + i, 1, 3);
                              }
                        }
                        //// (the kind of the operand chosen once a chunk, so the loop over the chunk has no test in it)
                        //// (a column of kind 3: this chunk's partials worked out again by the function's own partial
                        ////  lines into the room of one chunk, row i at room[i - s], and added as the stored ones are
                        ////  below, in the same order)
                        if constexpr (!std::is_void<P>::value) {
                              if (o.kind_of_the_partial == 3) {
                                    double* const q = room_of_the_partials;
                                    if constexpr (takes_every_column_at_once<P>::value) {
                                          //// (one kind-3 column: the lines asked for its room alone)
                                          double** const rooms = rooms_of_the_columns;
                                          for (int j = 0; j < K; j++) rooms[j] = nullptr;
                                          rooms[k] = q;
                                          //// (cut NS2 a: lines that write the adds are given the node's real adjoint)
                                          // partials_of_a_chunk_.lines(operands_, s, n, rooms);
                                          if constexpr (gives_the_adds_itself<P>::value) {
                                                partials_of_a_chunk_.lines(operands_, s, n, rooms, a_of_the_node);
                                          } else {
                                                partials_of_a_chunk_.lines(operands_, s, n, rooms);
                                          }
                                    } else {
                                          partials_of_a_chunk_(operands_, k, s, n, q);
                                    }
                                    //// (cut FA1: with no forward add and a factor, stock's grouping: the chunk's partials
                                    ////  times the factor first (partials[n] *= cdf), then the adjoint; cut NS2 a: the adds
                                    ////  written by the lines are taken as they are, times 1.0)
                                    const bool factor_on_the_rows = gives_the_adds_itself<P>::value == false
                                                                    && o.multiple_of_the_partials_in_the_gradient == 0.0 && o.factor_of_the_partials != 1.0;
                                    if (factor_on_the_rows) {
                                          for (long j = 0; j < n; j++) q[j] *= o.factor_of_the_partials;
                                    }
                                    // const double a = (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                                    const double a = gives_the_adds_itself<P>::value ? 1.0
                                                     : factor_on_the_rows
                                                         ? a_of_the_node
                                                         : (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                                    if (o.of_operand != nullptr) {
                                          for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * q[i - s]);
                                    } else if (o.replayed_operation >= 0) {
                                          double* const r = o.replay_adjoints;
                                          for (long i = s; i < e; i++) r[i] += a * q[i - s];
                                    } else if (o.reads_the_block) {
                                          double* const g = o.block_gradient;
                                          const long stride = o.stride;
                                          o.zero_the_gradient_of_the_rows_where_first_written(s, e - s);
                                          if (stride == 1) {
                                                for (long i = s; i < e; i++) g[i] += a * q[i - s];
                                          } else {
                                                for (long i = s; i < e; i++) g[i * stride] += a * q[i - s];
                                          }
                                    } else if (o.vars != nullptr) {
                                          const stan::math::var* const v = o.vars;
                                          const long stride = o.stride;
                                          for (long i = s; i < e; i++) v[i * stride].vi_->adj_ += a * q[i - s];
                                    } else {
                                          stan::math::vari* const* const nodes = o.nodes;
                                          for (long i = s; i < e; i++) nodes[i]->adj_ += a * q[i - s];
                                    }
                                    return;
                              }
                        } else {
                              if (o.kind_of_the_partial == 3) {
                                    ::nico::auto_chunking::never_run_unchunked("a column of kind 3 on a node with no partial lines", n);
                              }
                        }
                        //// (cut FA1: with no forward add and a factor, stock's grouping: each stored partial times the
                        ////  factor first (partials[n] *= cdf), then the adjoint. The store is only read, so a second
                        ////  reverse of one tape reads the same partials; with no factor f_row is 1.0, p times 1.0 is p)
                        const bool factor_on_the_rows = o.multiple_of_the_partials_in_the_gradient == 0.0 && o.factor_of_the_partials != 1.0;
                        const double f_row = factor_on_the_rows ? o.factor_of_the_partials : 1.0;
                        const double* const p = o.partials;
                        // const double a = (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                        const double a = factor_on_the_rows
                                             ? a_of_the_node
                                             : (a_of_the_node * o.factor_of_the_partials - o.multiple_of_the_partials_in_the_gradient);
                        if (o.of_operand != nullptr) {
                              // for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * p[i]);
                              for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * (p[i] * f_row));
                        } else if (o.replayed_operation >= 0) {
                              //// (#3 26 Nov: into the replayed operand's adjoints; node_that_replays_a_held_operand
                              ////  takes them into the held operation's own operands after every reader)
                              double* const r = o.replay_adjoints;
                              // for (long i = s; i < e; i++) r[i] += a * p[i];
                              for (long i = s; i < e; i++) r[i] += a * (p[i] * f_row);
                        } else if (o.reads_the_block) {
                              double* const g = o.block_gradient;
                              const long stride = o.stride;
                              //// (the chunk's rows of the gradient zeroed where first written, as the engine's own
                              ////  reverse of a nuisance column, before the adds; nothing when the gradient call
                              ////  zeroed the whole gradient first)
                              o.zero_the_gradient_of_the_rows_where_first_written(s, e - s);
                              //// (each element in the forward's order; the order from the last back is kept as a comment)
                              if (stride == 1) {
                                    // for (long i = s; i < e; i++) g[i] += a * p[i];
                                    for (long i = s; i < e; i++) g[i] += a * (p[i] * f_row);
                                    // for (long i = e - 1; i >= s; i--) g[i] += a * p[i];
                              } else {
                                    // for (long i = s; i < e; i++) g[i * stride] += a * p[i];
                                    for (long i = s; i < e; i++) g[i * stride] += a * (p[i] * f_row);
                                    // for (long i = e - 1; i >= s; i--) g[i * stride] += a * p[i];
                              }
                        } else if (o.vars != nullptr) {
                              const stan::math::var* const v = o.vars;
                              const long stride = o.stride;
                              // for (long i = s; i < e; i++) v[i * stride].vi_->adj_ += a * p[i];
                              for (long i = s; i < e; i++) v[i * stride].vi_->adj_ += a * (p[i] * f_row);
                              // for (long i = e - 1; i >= s; i--) v[i * stride].vi_->adj_ += a * p[i];
                        } else {
                              stan::math::vari* const* const nodes = o.nodes;
                              // for (long i = s; i < e; i++) nodes[i]->adj_ += a * p[i];
                              for (long i = s; i < e; i++) nodes[i]->adj_ += a * (p[i] * f_row);
                              // for (long i = e - 1; i >= s; i--) nodes[i]->adj_ += a * p[i];
                        }
                        // for (long i = s; i < e; i++) o.add_to_the_adjoint(i, a * o.partials[i]);
                  });
            }

      }

};
//// One matrix operand of a container function run chunk by chunk (append_row, append_col, diag_pre_multiply,
//// diag_post_multiply, columns_dot_product, columns_dot_self, determinant; part 0 of the fixed-width removal, 25 Nov):
//// element k in column-major order read, and its adjoint added, whatever the operand is: a var_value (its own values
//// and adjoints, read and added in place), a plain matrix of vars (its nodes, one an element, in the store of the
//// evaluation made once, filled chunk by chunk) or numbers (read in place, or into the store when they are not one
//// contiguous column-major piece; only the forward reads them)
struct matrix_operand_run_by_chunks {

      long rows = 0;
      long cols = 0;
      bool has_vars = false;
      const double* values = nullptr;
      double* adjoints = nullptr;
      stan::math::vari** nodes = nullptr;
      //// (numbers that were not one contiguous piece: copied into the store, chunk by chunk, by fill_the_elements_of)
      bool values_in_the_store = false;
      //// (W-ROUTES 26 Nov 04:1x, #2's order: a plain matrix of vars the engine holds in columns or in rows, read a column
      ////  (or row) at a time through each one's own column operand (operand_of: a block read, a read of the parameters or
      ////  a replay), its values into values and its readers' adjoints into adjoints, both in the store of the evaluation;
      ////  node_that_gives_a_held_matrix_its_adjoints passes the adjoints back to the columns; it is never made whole)
      bool held_in_columns_or_rows = false;

      __attribute__((always_inline)) inline double value(const long k) const {

            return nodes != nullptr ? nodes[k]->val_ : values[k];

      }
      __attribute__((always_inline)) inline void add_to_the_adjoint(const long k,
                                                                    const double a) const {

            if (nodes != nullptr) {
                  nodes[k]->adj_ += a;
            } else if (adjoints != nullptr) {
                  adjoints[k] += a;
            }

      }

};
//// (an operand a container function reads by chunks: a var_value of a column-major matrix or of a vector, a plain
////  column-major matrix or vector of vars, or an Eigen object of numbers)
template <typename T>
struct is_a_matrix_operand_read_by_chunks {

      using D = std::decay_t<T>;
      template <typename M>
      static constexpr bool column_major_or_a_vector() {
            return !static_cast<bool>(M::IsRowMajor) || M::RowsAtCompileTime == 1 || M::ColsAtCompileTime == 1;
      }
      static constexpr bool of_a_var_value() {
            if constexpr (stan::is_var_matrix<D>::value) {
                  return column_major_or_a_vector<typename D::value_type>();
            } else {
                  return false;
            }
      }
      static constexpr bool of_an_eigen_object() {
            if constexpr (stan::is_eigen<D>::value) {
                  return (std::is_same<typename D::Scalar, double>::value
                          || (stan::is_var<typename D::Scalar>::value && std::is_same<D, stan::plain_type_t<D>>::value
                              && column_major_or_a_vector<D>()));
            } else {
                  return false;
            }
      }
      static constexpr bool value = of_a_var_value() || of_an_eigen_object();

};
//// (W-ROUTES 26 Nov 04:1x: the one node of a matrix held in columns or rows, made after its columns' operands and before
////  the function's own node, so its reverse runs after every reader of the matrix has added into the adjoints' store and
////  before the columns' own replays: each column's (or row's) adjoints, line by line, into its column operand)
class node_that_gives_a_held_matrix_its_adjoints final : public stan::math::vari {

public:
      const operand_run_by_chunks* const lines_;
      const double* const adjoints_;
      const long rows_;
      const long cols_;
      const bool in_columns_;

      node_that_gives_a_held_matrix_its_adjoints(const operand_run_by_chunks* const lines,
                                                 const double* const adjoints,
                                                 const long rows,
                                                 const long cols,
                                                 const bool in_columns)
          : stan::math::vari(0.0), lines_(lines), adjoints_(adjoints), rows_(rows), cols_(cols), in_columns_(in_columns) {}

      void chain() final {

            //// (cut BC2 a: in a seeded slot pass the held matrix's adjoints are not given again; the real reverse gave them)
            if (__builtin_expect(::nico::auto_chunking::off_tls_aux().c09_seeded_pass_of_the_evaluation
                                     == ::nico::auto_chunking::state_of_this_thread().evaluations, 0)) return;
            //// (cut PV4, #3's design: a line's add place picked once, as add_to_the_adjoint would pick it at every element:
            ////  a replay, replay_adjoints; a block read, its gradient zeroed where first written once by its flag (as at
            ////  the first add), then block_gradient at its stride; every other kind keeps add_to_the_adjoint. Element i of
            ////  the line takes a[i * step]; the adds and their order are unchanged)
            const auto add_a_line = [](const operand_run_by_chunks& o,
                                       const double* const a,
                                       const long n,
                                       const long step) {

                  if (!o.has_vars) return;
                  if (o.of_operand == nullptr && o.replayed_operation >= 0) {
                        double* const adds = o.replay_adjoints;
                        for (long i = 0; i < n; i++) adds[i] += a[i * step];
                  } else if (o.of_operand == nullptr && o.reads_the_block && o.stride == 1 && n == o.rows_of_the_read) {
                        //// (cut OP1, 3010afb6's design with cdb946f3's condition: a stride-1 line whose read is the rows it
                        ////  writes asks the engine once whether those rows are first written, in place of the zeroing of the
                        ////  whole read; it assigns then, else adds; then the flag. Two lines over the same rows give true then
                        ////  false, so each row is 0 + a1 + a2, as today)
                        double* const g = o.block_gradient;
                        auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                        const bool assigned = !o.gradient_zeroed_where_first_written
                                              && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(block, g, n);
                        if (assigned) {
                              for (long i = 0; i < n; i++) g[i] = a[i * step];
                        } else {
                              for (long i = 0; i < n; i++) g[i] += a[i * step];
                        }
                        o.gradient_zeroed_where_first_written = true;
                  } else if (o.of_operand == nullptr && o.reads_the_block) {
                        if (!o.gradient_zeroed_where_first_written) {
                              o.zero_the_gradient_of_the_rows_where_first_written(0, o.rows_of_the_read);
                              o.gradient_zeroed_where_first_written = true;
                        }
                        double* const g = o.block_gradient;
                        const long stride = o.stride;
                        for (long i = 0; i < n; i++) g[i * stride] += a[i * step];
                  } else {
                        for (long i = 0; i < n; i++) o.add_to_the_adjoint(i, a[i * step]);
                  }

            };
            if (in_columns_) {
                  for (long c = 0; c < cols_; c++) add_a_line(lines_[c], adjoints_ + c * rows_, rows_, 1);
            } else {
                  for (long r = 0; r < rows_; r++) add_a_line(lines_[r], adjoints_ + r, cols_, rows_);
            }

      }

};
//// (a matrix of vars held in columns or rows whose every line is a read of the parameters (hold_a_read_of_the_parameters,
////  operations_piece_02.hpp :109-135), as read_of_the_parameters (:167-190) holds ONE column-major block of R x C vars
////  once rows are cut (diag_matrix's result, ...): line l's elements at first + l R with stride 1 in columns, at first + l
////  with stride R in rows. The block's first element, so a reader reads the elements where they are, as stock reads a
////  matrix of vars; nullptr for any other matrix. Nothing made, nothing put on the tape, no operation shared)
inline const stan::math::var* a_held_matrix_as_one_block_of_vars(const ::nico::auto_chunking::var_matrix& x) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
      const bool in_columns = st.nico_in_columns();
      const bool in_rows = st.nico_in_rows();
      if (!in_columns && !in_rows) return nullptr;
      if (ac::is_gp_tagged_storage(st)) return nullptr;
      const long R = static_cast<long>(x.rows());
      const long C = static_cast<long>(x.cols());
      const long lines = in_columns ? C : R;
      const long length = in_columns ? R : C;
      const long stride_of_a_line = in_columns ? 1 : R;
      const long step_between_lines = in_columns ? R : 1;
      const stan::math::var* first = nullptr;
      for (long l = 0; l < lines; l++) {
            const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
            if (h == 0) return nullptr;
            const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(h) - 1];
            if (!is_a_read_of_the_parameters(op) || op.rows != nullptr || op.R != length
                || op.operands[0].stride != stride_of_a_line) {
                  return nullptr;
            }
            if (l == 0) {
                  first = op.operands[0].vars;
            } else if (op.operands[0].vars != first + l * step_between_lines) {
                  return nullptr;
            }
      }
      return first;

}
//// (a matrix of vars held in columns or rows whose lines are all slices of ONE store of arena columns with adjoints, a
////  matrix held over two stores of the evaluation (hold_a_matrix_over_two_stores_of_the_evaluation, as the deserializer's
////  bounded matrix gives it): line l's values at the first line's + l R with stride 1 in columns, + l with stride R in
////  rows, so element (r, c) at values + r + c R, column-major in both. True with the store's first value and adjoint;
////  false for any other matrix. Nothing made, nothing put on the tape, no operation shared: a caller that reads the store
////  marks every line's operation shared itself, as read_a_matrix_held_in_columns_or_rows does)
inline bool a_held_matrix_as_one_store_of_arena_columns(const ::nico::auto_chunking::var_matrix& x,
                                                        const double*& values,
                                                        double*& adjoints) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
      const bool in_columns = st.nico_in_columns();
      const bool in_rows = st.nico_in_rows();
      if (!in_columns && !in_rows) return false;
      if (ac::is_gp_tagged_storage(st)) return false;
      const long R = static_cast<long>(x.rows());
      const long C = static_cast<long>(x.cols());
      const long lines = in_columns ? C : R;
      const long length = in_columns ? R : C;
      const double* values_of_the_first_line = nullptr;
      double* adjoints_of_the_first_line = nullptr;
      const long stride_of_a_line = in_columns ? 1 : R;
      const long step_between_lines = in_columns ? R : 1;
      bool one_store = lines > 0;
      for (long l = 0; l < lines && one_store; l++) {
            const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
            if (h == 0) return false;
            const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(h) - 1];
            one_store = op.n_operands == 0 && op.reads_the_nuisance_block && op.rows == nullptr
                        && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr
                        && op.forward == &ac::forward_of_a_nuisance_column && op.R == length
                        && op.replay == &ac::replay_of_arena_column_with_adjoints
                        && op.nuisance_stride == stride_of_a_line;
            if (!one_store) break;
            if (l == 0) {
                  values_of_the_first_line = op.nuisance_values;
                  adjoints_of_the_first_line = op.nuisance_gradient;
            } else {
                  one_store = op.nuisance_values == values_of_the_first_line + l * step_between_lines
                              && op.nuisance_gradient == adjoints_of_the_first_line + l * step_between_lines;
            }
      }
      if (!one_store) return false;
      values = values_of_the_first_line;
      adjoints = adjoints_of_the_first_line;
      return true;

}
//// (W-ROUTES 26 Nov 04:1x: a plain matrix of vars the engine holds in columns (or rows), read a column (or row) at a time
////  through a column handle on that column's own operation, operand_of as for any held column; false, with nothing
////  made on the tape, when it is not held so, or a column is not one operand_of reads where it is)
inline bool read_a_matrix_held_in_columns_or_rows(matrix_operand_run_by_chunks& o,
                                                  const ::nico::auto_chunking::var_matrix& x) {

      namespace ac = ::nico::auto_chunking;
      const auto& st = reinterpret_cast<const ac::var_matrix_storage&>(x);
      const bool in_columns = st.nico_in_columns();
      const bool in_rows = st.nico_in_rows();
      if (!in_columns && !in_rows) return false;
      if (ac::is_gp_tagged_storage(st)) return false;
      const long R = o.rows;
      const long C = o.cols;
      const long lines = in_columns ? C : R;
      const long length = in_columns ? R : C;
      //// (#3's check 04:3x: loop 1, with nothing put on the tape and nothing taken from the store: every line's own
      ////  operation must be one operand_of reads where it is (rows_are_read_by_chunks: a read of the nuisance block with
      ////  its values and gradient, a read of the parameters, or an operation with replay_at_rows), else the old path
      ////  stops by name; so operand_of's last branch, a block read whose values may be nullptr, is never reached here)
      for (long l = 0; l < lines; l++) {
            const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
            ac::operation_is_shared(h);
            ac::var_vector line;
            ac::storage_of(line).nico_hold(h, length);
            if (!rows_are_read_by_chunks(line)) return false;
      }
      //// (the lines all slices of ONE store of arena columns with adjoints, a matrix held over two stores of the
      ////  evaluation (hold_a_matrix_over_two_stores_of_the_evaluation, as the deserializer's bounded matrix gives it):
      ////  line l's values at the first line's + l R with stride 1 in columns, + l with stride R in rows. Then the reader
      ////  reads that one store where it is and its readers add into its adjoints: no copy of R * C values and
      ////  adjoints, no node that adds them back)
      {
            const double* values_of_the_store = nullptr;
            double* adjoints_of_the_store = nullptr;
            if (a_held_matrix_as_one_store_of_arena_columns(x, values_of_the_store, adjoints_of_the_store)) {
                  o.values = values_of_the_store;
                  o.adjoints = adjoints_of_the_store;
                  o.nodes = nullptr;
                  o.held_in_columns_or_rows = true;
                  return true;
            }
      }
      //// (loop 2: each line's operand, its replay node if it has one, and its values into the store; when held in
      ////  columns, a replayed column writes straight into values + l * R and its replay node reads adjoints + l * R
      ////  directly, avoiding per-column replay_values and replay_adjoints copies)
      constexpr long numbers_of_a_line = static_cast<long>((sizeof(operand_run_by_chunks) + sizeof(double) - 1) / sizeof(double));
      operand_run_by_chunks* const line_operands
          = reinterpret_cast<operand_run_by_chunks*>(ac::numbers_of_the_evaluation(lines * numbers_of_a_line));
      double* const values = ac::numbers_of_the_evaluation(R * C);
      double* const adjoints = ac::numbers_of_the_evaluation(R * C);
      bool any_line_needs_give_node = false;
      for (long l = 0; l < lines; l++) {
            const std::uintptr_t h = in_columns ? st.nico_operation_of_the_column(l) : st.nico_operation_of_the_row(l);
            ac::operation_is_shared(h);
            if (in_columns && h != 0) {
                  const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(h) - 1];
                  if (op.forward != &forward_of_an_elementwise_of_an_operand
                      && !is_a_read_of_the_parameters(op)
                      && !(op.reads_the_nuisance_block && op.nuisance_values != nullptr && op.nuisance_gradient != nullptr)
                      && op.replay_at_rows != nullptr) {
                        const long place = static_cast<long>(h) - 1;
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              ac::off_tls_aux().c09_replay_record_in_the_open_chunk = true;
                        }
                        double* const col_values = values + l * R;
                        double* const col_adjoints = adjoints + l * R;
                        std::fill(col_adjoints, col_adjoints + R, 0.0);
                        const the_callers_open_calculator_slot_kept the_callers_slot;
                        //// (cut CB1 b: an index and a value at each element, and the replay's nested tape measured (NT1))
                        ac::for_each_chunk_of(R, rows_of_a_chunk_by_the_calculator(R, 16),
                                              [&](const long b, const long n) {
                              ac::operation& held = ac::state_of_this_thread().pool[place];
                              long* const elements = ac::rows_kept_for_a_read(n);
                              for (long i = 0; i < n; i++) elements[i] = b + i;
                              ::nico::made_once_per_chain::state_of_a_chain* const chain_of_the_replay
                                  = ::nico::made_once_per_chain::this_thread_has_a_chain() ? &::nico::made_once_per_chain::state_of_this_chain() : nullptr;
                              if (chain_of_the_replay != nullptr) ++chain_of_the_replay->nt1_inside;
                              const stan::math::nested_rev_autodiff nested;
                              if (chain_of_the_replay != nullptr) --chain_of_the_replay->nt1_inside;
                              const stan::math::var* const part = held.replay_at_rows(held, elements, n);
                              if (part == nullptr) {
                                    throw std::domain_error("auto-chunking (B03/G04): a held operand cannot be "
                                                            "replayed at its elements (replay_at_rows gave none)");
                              }
                              for (long i = 0; i < n; i++) col_values[b + i] = part[i].val();
                        });
                        new node_that_replays_a_held_operand(place, R, col_adjoints);
                        new (line_operands + l) operand_run_by_chunks();
                        continue;
                  }
            }
            any_line_needs_give_node = true;
            ac::var_vector line;
            ac::storage_of(line).nico_hold(h, length);
            //// (kind 1: the reader reads each line's value() and adds to its adjoint, never its partials, so no
            ////  partials store of R a line is taken)
            new (line_operands + l) operand_run_by_chunks(operand_of(line, length, 1));
            // new (line_operands + l) operand_run_by_chunks(operand_of(line, length));
            const operand_run_by_chunks& ol = line_operands[l];
            //// (cut PV5, #3's design: the line's values pointer picked once with PV2's tests (a replay, a block read at
            ////  stride 1, a column of numbers), and the line's first element and step in the store picked once:
            ////  element i at k = i + l R (columns) or l + i R (rows), as before; any other kind keeps value(i))
            const double* pv = nullptr;
            if (ol.is_a_column && ol.of_operand == nullptr) {
                  if (ol.replayed_operation >= 0) {
                        pv = ol.replay_values;
                  } else if (ol.reads_the_block && ol.stride == 1) {
                        pv = ol.block_values;
                  } else if (!ol.reads_the_block && ol.vars == nullptr && !ol.has_vars) {
                        pv = ol.numbers;
                  }
            }
            const long first_of_the_line = in_columns ? l * R : l;
            const long step_in_the_store = in_columns ? 1 : R;
            double* const values_of_the_line = values + first_of_the_line;
            double* const adjoints_of_the_line = adjoints + first_of_the_line;
            if (pv != nullptr) {
                  for (long i = 0; i < length; i++) {
                        values_of_the_line[i * step_in_the_store] = pv[i];
                        adjoints_of_the_line[i * step_in_the_store] = 0.0;
                  }
            } else {
                  for (long i = 0; i < length; i++) {
                        values_of_the_line[i * step_in_the_store] = ol.value(i);
                        adjoints_of_the_line[i * step_in_the_store] = 0.0;
                  }
            }
      }
      if (any_line_needs_give_node) {
            (void)(new node_that_gives_a_held_matrix_its_adjoints(line_operands, adjoints, R, C, in_columns));
      }
      o.values = values;
      o.adjoints = adjoints;
      o.nodes = nullptr;
      o.values_in_the_store = true;
      o.held_in_columns_or_rows = true;
      return true;

}
//// (defined in functions/stochastic_column_constrain.hpp)
template <typename X>
inline void hold_a_matrix_over_two_stores_of_the_evaluation(X& x,
                                                            const double* values,
                                                            double* adjoints,
                                                            const long R,
                                                            const long C);
//// (declared in stan/io/deserializer.hpp: a bounded matrix's flat lub result x, held by the lub route as ONE arena
////  column with adjoints of R * C, held as the R x C matrix over that route's two stores, column by column or row by
////  row (hold_a_matrix_over_two_stores_of_the_evaluation); true when so held; a result held as any other operation
////  stops by name; false for a plain result (no route ran, a small read))
template <typename Ret, typename V>
inline bool a_bounded_matrix_held_over_its_store(Ret& held,
                                                 const V& x,
                                                 const long rows,
                                                 const long cols) {

      namespace ac = ::nico::auto_chunking;
      const auto& s = ac::storage_of(const_cast<V&>(x));
      if (!s.nico_holds_an_operation()) return false;
      const ac::operation& op = ac::state_of_this_thread().pool[static_cast<long>(s.nico_operation()) - 1];
      if (op.n_operands == 0 && op.reads_the_nuisance_block && op.rows == nullptr && op.nuisance_values != nullptr
          && op.nuisance_gradient != nullptr && op.nuisance_stride == 1 && op.forward == &ac::forward_of_a_nuisance_column
          && op.R == rows * cols && op.replay == &ac::replay_of_arena_column_with_adjoints) {
            hold_a_matrix_over_two_stores_of_the_evaluation(held, op.nuisance_values, op.nuisance_gradient, rows, cols);
            return true;
      }
      stop_if_stans_whole_body_would_run("lub_constrain", rows * cols);
      return false;

}
//// (the operand's store, taken once for the evaluation; its nodes or numbers filled for elements [s, s + n))
template <typename T>
inline matrix_operand_run_by_chunks matrix_operand_of(const T& x) {

      using D = std::decay_t<T>;
      matrix_operand_run_by_chunks o;
      o.rows = static_cast<long>(x.rows());
      o.cols = static_cast<long>(x.cols());
      const long size = o.rows * o.cols;
      if constexpr (stan::is_var_matrix<D>::value) {
            o.has_vars = true;
            o.values = x.vi_->val_.data();
            o.adjoints = x.vi_->adj_.data();
      } else if constexpr (stan::is_var<typename D::Scalar>::value) {
            o.has_vars = true;
            //// (W-ROUTES 26 Nov 04:1x: a matrix the engine holds in columns or rows, read a line at a time, never whole)
            if constexpr (std::is_same<D, ::nico::auto_chunking::var_matrix>::value) {
                  if (read_a_matrix_held_in_columns_or_rows(o, x)) return o;
            }
            static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
            o.nodes = reinterpret_cast<stan::math::vari**>(::nico::auto_chunking::numbers_of_the_evaluation(size));
      } else {
            constexpr bool in_place = (static_cast<unsigned int>(D::Flags) & Eigen::DirectAccessBit) != 0
                                      && is_a_matrix_operand_read_by_chunks<T>::template column_major_or_a_vector<D>();
            if constexpr (in_place) {
                  if (x.innerStride() == 1 && (o.cols == 1 || o.rows == 1 || x.outerStride() == o.rows)) {
                        o.values = x.data();
                        return o;
                  }
            }
            o.values = ::nico::auto_chunking::numbers_of_the_evaluation(size);
            o.values_in_the_store = true;
      }
      return o;

}
template <typename T>
inline void fill_the_elements_of(matrix_operand_run_by_chunks& o,
                                 const T& x,
                                 const long s,
                                 const long n) {

      using D = std::decay_t<T>;
      if constexpr (stan::is_var_matrix<D>::value) {
            return;
      } else {
            if constexpr (!stan::is_var<typename D::Scalar>::value) {
                  if (!o.values_in_the_store) return;
            } else {
                  //// (W-ROUTES 26 Nov 04:1x: a matrix held in columns or rows is already read, a line at a time)
                  if (o.held_in_columns_or_rows) return;
            }
            if (n <= 0) return;
            //// (the row and the column of element k, column-major: found once a chunk by the two divisions, then
            ////  advanced with k; two divisions an element over K^2 elements cost the LDLT of a small K)
            long i = s % o.rows;
            long j = s / o.rows;
            for (long k = s; k < s + n; k++) {
                  if constexpr (stan::is_var<typename D::Scalar>::value) {
                        o.nodes[k] = x.coeff(i, j).vi_;
                  } else {
                        const_cast<double*>(o.values)[k] = x.coeff(i, j);
                  }
                  if (++i == o.rows) {
                        i = 0;
                        ++j;
                  }
            }
      }

}
//// (the chunks a function's forward walks, the same as its node's reverse: the engine's visitor at the calculator's
////  chunk size; a function written with it has forward and reverse cut at the same rows)
template <typename Body>
inline void for_each_chunk_of_a_function(const long R,
                                         const long rows_of_a_chunk,
                                         const Body& body) {

      ::nico::auto_chunking::for_each_chunk_of(R, rows_of_a_chunk, body);

}
//// (the workspace of the chunks: a block for the normal chunk and one of exactly each remainder chunk's size)
template <typename Tag>
struct workspace_of_the_chunks;
//// (the bytes of one row of an operand for the calculator: its store, 8; a column of vars also reads its node's value
////  and adds to its adjoint, 16)
template <typename T>
constexpr long bytes_of_a_row_of() {

      using D = std::decay_t<T>;
      if constexpr (stan::is_stan_scalar<D>::value) {
            return 0;
      } else if constexpr (stan::is_var<stan::scalar_type_t<D>>::value) {
            return 24;
      } else {
            return 16;
      }

}

}  // namespace chunked_functions
}  // namespace nico
//// (the workspace of the chunks, a block of each distinct chunk size, made once: workspace_of_the_chunks.hpp)
#include <NicoStan/auto_chunking_in_var/functions/workspace_of_the_chunks.hpp>
