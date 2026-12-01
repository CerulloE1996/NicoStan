#ifndef STAN_MATH_REV_FUN_ACCUMULATOR_HPP
#define STAN_MATH_REV_FUN_ACCUMULATOR_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/prim/fun/accumulator.hpp>
#include <vector>
#include <type_traits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>

namespace nico {
namespace auto_chunking {

//// (defined in operations.hpp: a handle added is a row of an operation whose rows are fixed, and the sum of
//// rows of an operation that follow one another)
inline bool row_of_an_operation_is_added(const std::uintptr_t handle,
                                         long& place,
                                         long& row_of_it);
inline stan::math::var sum_of_rows_of_an_operation(const long k,
                                                   const long first,
                                                   const long count);
//// (defined in operations.hpp: the handle is a node of the ring holding a closing held back, not run yet)
inline bool node_is_a_held_closing(const std::uintptr_t handle);
//// -------------------------------------------------------------------------------------
//// Per-chunk autodiff tape and arena reclamation hooks for scalar loops
inline bool c09_try_claim_accumulator(
    const void* accum_ptr,
    long& out_eval_id) noexcept;
inline void c09_release_accumulator(
    const void* accum_ptr,
    const bool nested_open) noexcept;
inline bool c09_open_chunk(
    const std::uintptr_t stack_anchor,
    long& out_pool_mark);
inline void c09_abort_chunk();
//// (cut F12, F1 + F2: the chain's loop tables and the tape read once by the add's hook and passed in;
////  the tables defined in operations_piece_00.hpp)
struct off_tls_aux_tables;
inline bool c09_should_flush_chunk(off_tls_aux_tables& aux,
                                   stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                   bool& under_the_budget) noexcept;
bool c09_check_cycle_before_flush(
    off_tls_aux_tables& aux,
    stan::math::ChainableStack::AutodiffStackStorage* const tape,
    const std::size_t buf_mark,
    const std::size_t buf_size,
    const bool want_flush,
    const bool under_the_budget);
void c09_note_buf_collapsed(const std::size_t new_buf_size);
bool c09_last_flush_had_cross_iter() noexcept;
inline bool c09_has_active_window(const off_tls_aux_tables& aux) noexcept;
inline stan::math::var_value<double> c09_collapse_buf_range(
    const stan::math::var_value<double>* buf_data,
    const std::size_t count) noexcept;
inline bool c09_flush_chunk(
    const stan::math::var_value<double>* buf_data,
    const std::size_t buf_mark,
    const std::size_t buf_size,
    const long pool_mark,
    double& flushed_val);
inline stan::math::var_value<double> c09_finalize_flushed_var(
    const double flushed_val) noexcept;
inline void c09_check_pending_heap_error();
inline void c09_clear_deferred_flush() noexcept;
inline void c09_maybe_fire_deferred_flush();
inline Eigen::Index c09_live_in_chunk_heap_count() noexcept;
inline bool c09_has_deferred_flush() noexcept;
//// (defined in operations_piece_00.hpp: the chain's loop tables, read below through a type that waits for T)
struct off_tls_aux_tables;
inline off_tls_aux_tables& off_tls_aux();
//// (defined in operations_piece_00.hpp: the state of the thread, its depth read below through a type that waits for T)
inline state_of_the_thread& state_of_this_thread();
//// (defined in operations_piece_00.hpp and operations_piece_07.hpp: the named stop, and the bytes of one chunk)
[[noreturn]] inline void never_run_unchunked(const char* call_name, const long elements);
inline std::size_t c09_chunk_budget_bytes() noexcept;
inline void c09_defer_flush(
    void (*fn)(void*, std::uintptr_t, std::uintptr_t),
    void* ctx,
    const std::uintptr_t anchor,
    const std::uintptr_t ra) noexcept;
inline void c09_note_escaped_for_seal_check(const char* where) noexcept;
inline void c09_check_loop_end_after_seal();

}  // namespace auto_chunking
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Class to accumulate values and eventually return their sum.  If
 * no values are ever added, the return value is 0.
 *
 * This class is useful for speeding up autodiff of long sums
 * because it uses the <code>sum()</code> operation (either from
 * <code>stan::math</code> or one defined by argument-dependent lookup.
 *
 * @tparam T Type of scalar added
 */
template <typename T>
class accumulator<T, require_var_t<T>> {
 private:
  static constexpr int max_size_ = 128;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the buffer made once per chain, taken by reference and filled in place: vectors_of_the_chain_workspace.hpp)
  ::nico::made_once_per_chain::buffer_of_an_accumulator_of_the_chain<stan::math::var_value<double>, ::nico::made_once_per_chain::storage_from_the_workspace<stan::math::var_value<double>>>& buffer_of_the_chain_;
  std::vector<stan::math::var_value<double>, ::nico::made_once_per_chain::storage_from_the_workspace<stan::math::var_value<double>>>& buf_;
#else
  std::vector<var, arena_allocator<var>> buf_;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (rows of one operation added one after the other: the operation, its first row, how many; summed as
  //// one when the run breaks or the sum is asked)
  long run_operation_ = -1;
  long run_first_ = 0;
  long run_count_ = 0;
  bool c09_owning_ = false;
  bool c09_nested_open_ = false;
  double c09_flushed_val_ = 0.0;
  //// (cut PD1: the plain numbers added (target += a double), summed here and added once
  ////  at sum(), so a loop of data-only adds makes no constant vari per add; the same gradient, the value in another
  ////  summation order)
  double c09_plain_sum_ = 0.0;
  //// (cut SUM1: sum() may run more than once in an evaluation (target() in the model block),
  ////  and a finalize takes the outer adjoints and forgets the outer table, so each sum() finalizes only the flushes made
  ////  since the last one: their count and value so far, and the node of every part finalized, summed)
  std::size_t c09_finalized_chunks_ = 0;
  double c09_finalized_val_ = 0.0;
  stan::math::var c09_flushed_total_;
  bool c09_has_flushed_total_ = false;
  long c09_total_adds_ = 0;
  //// (cut ADD1: the stack pointer of the function that made the last add: log_prob's own, c09_lr_frame_bottom, for an
  ////  add of the model block; lower for an add made inside a _lp function)
  std::uintptr_t c09_add_caller_sp_ = 0;
  //// (cut CE2: the arena's place at the owner's claim and then at each add made with no chunk open, so the work between
  ////  two such adds is measured against the bytes of one chunk)
  stan::math::stack_alloc::c09_checkpoint c09_ce2_cp_{};
  bool c09_ce2_marked_ = false;
  //// (cut CE4: the arena's place at the claim and then only where a chunk opens or a flush gives its
  ////  window back, never at an add; so the adds of a loop whose add site follows the data (if (z[n]) target += f; else
  ////  target += g), which give the ring no period, are measured together against the bytes of one chunk, which CE2,
  ////  moved at every add, cannot do)
  stan::math::stack_alloc::c09_checkpoint c09_ce4_cp_{};
  bool c09_ce4_marked_ = false;
  //// (cut F1: a chunk was given up clean (a pool operation in its window) and no flush has
  ////  succeeded since, so an open does not move CE4's mark: a loop given up and reopened every iteration is measured
  ////  from its first open, and stops by name past the bytes of one chunk)
  bool c09_ce4_held_ = false;
  //// (cut C3a-b: the break of the known period found by the add's record, set only in that
  ////  branch and only when the add ends no cycle, so the cold lambda is the next to read it; read and cleared there.
  ////  The steady paths of the hook carry no local for it, so no spill on every add)
  bool c09_break_pending_ = false;
  long c09_adds_in_chunk_ = 0;
  std::size_t c09_buf_mark_ = 0;
  long c09_pool_mark_ = 0;
  long c09_eval_id_ = -1;
  //// (the return addresses of the last 32 adds, a ring: c09_ra_head_ is the place of the next write and the newest
  ////  entry is the place before it. The old scan rebuilt a table of the window's sites on every add; the table is
  ////  kept as the ring moves, in packed words (no container): for each of the 15 slots, in 8-bit fields of two words
  ////  each (slots 0 to 7 in the lo word, 8 to 14 in the hi word), how many of the window's entries are its, how many
  ////  adjacent pairs of the window are its (its self-loop bit of the old scan is pairs > 0), the ring place of its
  ////  oldest and of its newest entry; and for each of the 32 ring places its slot, a 4-bit field of two words (15 = no
  ////  slot: the window held more than 15 sites when it came, the old scan's overflow, counted in c09_untabled_); the
  ////  slot of the newest entry, -1 when it has none. Cut M1b: 15 slots, so a loop body of up to 15 distinct target +=
  ////  sites is tabled and its period found)
  std::uintptr_t c09_ra_hist_[32] = {};
  int c09_ra_count_ = 0;
  int c09_ra_head_ = 0;
  std::uint64_t c09_ra_slot_bits_lo_ = 0;
  std::uint64_t c09_ra_slot_bits_hi_ = 0;
  std::uint64_t c09_site_counts_bits_lo_ = 0;
  std::uint64_t c09_site_counts_bits_hi_ = 0;
  std::uint64_t c09_site_pairs_bits_lo_ = 0;
  std::uint64_t c09_site_pairs_bits_hi_ = 0;
  std::uint64_t c09_site_first_bits_lo_ = 0;
  std::uint64_t c09_site_first_bits_hi_ = 0;
  std::uint64_t c09_site_last_bits_lo_ = 0;
  std::uint64_t c09_site_last_bits_hi_ = 0;
  int c09_untabled_ = 0;
  int c09_prev_slot_ = -1;
  int c09_cycle_period_ = 0;
  std::uintptr_t c09_cycle_end_ra_ = 0;
  //// (cut C2 b: the list of blocked ras is gone: since C2 it was never filled)
  //// std::uintptr_t c09_blocked_ras_[8] = {};
  //// int c09_blocked_ra_count_ = 0;
  //// (how many of the newest ras of the ring are the same ra, counted up to past 32: at 32 or more the whole window
  ////  is one ra, one slot, no untabled entry)
  int c09_same_run_ = 0;
  //// (cut J1: the adds of that one-ra window taken by the O(1) path and not yet written into the ring; the slow path
  ////  writes them before its first read of the ring, the only reads of it being in the function below)
  std::size_t c09_same_run_pending_ = 0;
  //// (cut R3: a held period p of 2 to 15 add sites with no self-loop, the whole window p-periodic: the hook takes each
  ////  add that is the window's next periodic entry, the entry p before the head counted on by the phase, in O(1), and
  ////  counts it here; the slow path writes them before its first read of the ring, each the entry p before it)
  bool c09_periodic_ok_ = false;
  int c09_periodic_phase_ = 0;
  std::size_t c09_periodic_pending_ = 0;
  //// (cut G1: the open chunk wanted a flush past its bytes at a full buf and a live heap buffer of the chunk refused
  ////  it; false at each open)
  bool c09_refused_over_budget_ = false;
  //// (cut R2: out of line and cold; its O(1) same-run branch, word for word, is in the hook before the one call, so the
  ////  ring rewrite below, with its wide stores, puts no aligned stack slot into the hot function)
  __attribute__((noinline, cold)) bool c09_record_ra_and_check_end(const std::uintptr_t ra) noexcept {

    //// (cut C3a-c: the break of the known period while a chunk is open, the period of R3's
    ////  periodic window or the one-site run of R2, taken here, out of line and before the period is cleared below; the
    ////  hook clears it when this add ends a cycle, so the cold lambda is the next to read it)
    c09_break_pending_ = c09_nested_open_
                         && (c09_periodic_ok_ || (c09_same_run_ >= 32 && c09_cycle_period_ == 1 && ra != c09_cycle_end_ra_));

    //// (a field of 8 bits of a table, slot s in the lo word for 0 to 7 and the hi word for 8 to 14, read and written;
    ////  the 4-bit slot of a ring place, read and written)
    const auto field = [](const std::uint64_t lo, const std::uint64_t hi, const int s) noexcept -> int {
      return static_cast<int>(((s < 8 ? lo : hi) >> (8 * (s & 7))) & 255U);
    };
    const auto set_field = [](std::uint64_t& lo, std::uint64_t& hi, const int s, const int v) noexcept {
      std::uint64_t& word = (s < 8 ? lo : hi);
      word = (word & ~(static_cast<std::uint64_t>(255U) << (8 * (s & 7))))
             | (static_cast<std::uint64_t>(v) << (8 * (s & 7)));
    };
    //// (cut R3: the periodic adds the hook took written into the ring now, each the entry p before it and its slot that
    ////  entry's slot, as the slow path would have written them; then the window's counts, oldest and newest places
    ////  made again from its 32 places (a rotation of a periodic window with no self-loop has no adjacent equal pair, so
    ////  every pairs field stays 0, and each of its sites has at least floor(32 / p) >= 2 entries, so no slot moves))
    if (c09_periodic_ok_ || c09_periodic_pending_ > 0) {
      c09_periodic_ok_ = false;
      if (c09_periodic_pending_ > 0) {
        const int p = c09_cycle_period_;
        for (std::size_t k = 0; k < c09_periodic_pending_; k++) {
          const int back = (c09_ra_head_ + 32 - p) & 31;
          c09_ra_hist_[c09_ra_head_] = c09_ra_hist_[back];
          const int slot_back
              = static_cast<int>(((back < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_) >> (4 * (back & 15))) & 15U);
          std::uint64_t& slot_word = (c09_ra_head_ < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_);
          slot_word = (slot_word & ~(static_cast<std::uint64_t>(15U) << (4 * (c09_ra_head_ & 15))))
                      | (static_cast<std::uint64_t>(slot_back) << (4 * (c09_ra_head_ & 15)));
          c09_ra_head_ = (c09_ra_head_ + 1) & 31;
        }
        c09_site_counts_bits_lo_ = 0;
        c09_site_counts_bits_hi_ = 0;
        c09_site_first_bits_lo_ = 0;
        c09_site_first_bits_hi_ = 0;
        c09_site_last_bits_lo_ = 0;
        c09_site_last_bits_hi_ = 0;
        for (int j = 0; j < 32; j++) {
          const int place = (c09_ra_head_ + j) & 31;
          const int s = static_cast<int>(((place < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_) >> (4 * (place & 15))) & 15U);
          const int n = field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s);
          if (n == 0) {
            set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, s, place);
          }
          set_field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s, n + 1);
          set_field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, s, place);
        }
        const int newest_place = (c09_ra_head_ + 31) & 31;
        c09_prev_slot_
            = static_cast<int>(((newest_place < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_) >> (4 * (newest_place & 15))) & 15U);
        c09_same_run_ = 1;
        c09_periodic_pending_ = 0;
      }
      c09_periodic_phase_ = 0;
    }
    //// (the counted same-run adds written into the ring now, as the O(1) path wrote each before: after k of them the
    ////  head is k on, the slot's oldest place the head and its newest the place before it)
    if (c09_same_run_pending_ > 0) {
      const int head = (c09_ra_head_ + static_cast<int>(c09_same_run_pending_ & 31U)) & 31;
      const int s = c09_prev_slot_;
      set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, s, head);
      set_field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, s, (head + 31) & 31);
      c09_ra_head_ = head;
      c09_same_run_pending_ = 0;
    }
    c09_same_run_ = (c09_ra_count_ > 0 && c09_ra_hist_[(c09_ra_head_ + 31) & 31] == ra) ? c09_same_run_ + 1 : 1;

    const auto slot_of_place = [this](const int p) noexcept -> int {
      return static_cast<int>(((p < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_) >> (4 * (p & 15))) & 15U);
    };
    const auto set_slot_of_place = [this](const int p, const int s) noexcept {
      std::uint64_t& word = (p < 16 ? c09_ra_slot_bits_lo_ : c09_ra_slot_bits_hi_);
      word = (word & ~(static_cast<std::uint64_t>(15U) << (4 * (p & 15))))
             | (static_cast<std::uint64_t>(s) << (4 * (p & 15)));
    };
    //// (the window full: its oldest entry, at the place of the next write, leaves the table: its slot's count down
    ////  by one, the pair it made with the entry after it gone, and its slot's oldest place moved on to the next
    ////  entry of that slot)
    if (c09_ra_count_ == 32) {
      const int old_slot = slot_of_place(c09_ra_head_);
      if (old_slot == 15) {
        c09_untabled_--;
      } else {
        const int n_left = field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, old_slot) - 1;
        set_field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, old_slot, n_left);
        if (slot_of_place((c09_ra_head_ + 1) & 31) == old_slot) {
          set_field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, old_slot,
                    field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, old_slot) - 1);
        }
        if (n_left > 0) {
          for (int j = 1; j < 32; j++) {
            const int p = (c09_ra_head_ + j) & 31;
            if (slot_of_place(p) == old_slot) {
              set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, old_slot, p);
              break;
            }
          }
        } else if (c09_untabled_ > 0) {
          //// (the slot freed and an ra of the window has none: the untabled ra whose oldest entry is oldest takes it,
          ////  with every window entry of it, so an untabled ra exists only while the window holds more than 15
          ////  distinct ras, the old scan's overflow, in which the old scan reads no table)
          std::uintptr_t moved_ra = 0;
          int n = 0;
          int pairs = 0;
          int first_place = -1;
          int last_place = -1;
          for (int j = 1; j < 32; j++) {
            const int p = (c09_ra_head_ + j) & 31;
            if (first_place < 0) {
              if (slot_of_place(p) != 15) {
                continue;
              }
              moved_ra = c09_ra_hist_[p];
              first_place = p;
            } else if (c09_ra_hist_[p] != moved_ra) {
              continue;
            }
            if (n > 0 && j > 1 && c09_ra_hist_[(p + 31) & 31] == moved_ra) {
              pairs++;
            }
            set_slot_of_place(p, old_slot);
            c09_untabled_--;
            last_place = p;
            n++;
          }
          if (n > 0) {
            set_field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, old_slot, n);
            set_field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, old_slot, pairs);
            set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, old_slot, first_place);
            set_field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, old_slot, last_place);
            if (c09_ra_hist_[(c09_ra_head_ + 31) & 31] == moved_ra) {
              c09_prev_slot_ = old_slot;
            }
          }
        }
      }
      c09_ra_count_ = 31;
    }
    //// (the new entry's slot: the slot of the newest equal ra of the window (all equal ras of the window share one
    ////  slot or none, so the newest one decides), else a slot with no entry left, else none)
    int slot = 15;
    bool an_equal_ra_is_in_the_window = false;
    {
      const int newest_before = (c09_ra_head_ + 31) & 31;
      for (int j = 0; j < c09_ra_count_; j++) {
        const int p = (newest_before + 32 - j) & 31;
        if (c09_ra_hist_[p] == ra) {
          slot = slot_of_place(p);
          an_equal_ra_is_in_the_window = true;
          break;
        }
      }
      if (!an_equal_ra_is_in_the_window) {
        for (int s = 0; s < 15; s++) {
          if (field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s) == 0) {
            slot = s;
            set_field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, s, 0);
            set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, s, c09_ra_head_);
            break;
          }
        }
      }
      //// (an equal ra of the window with no slot, and a slot free: every window entry of that ra moves into the free
      ////  slot, so the table holds again once a slot frees, as the old scan's rebuild did at each add)
      if (an_equal_ra_is_in_the_window && slot == 15) {
        for (int s = 0; s < 15; s++) {
          if (field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s) == 0) {
            int n = 0;
            int pairs = 0;
            int first_place = -1;
            int last_place = -1;
            for (int j = c09_ra_count_ - 1; j >= 0; j--) {
              const int p = (newest_before + 32 - j) & 31;
              if (c09_ra_hist_[p] == ra) {
                if (first_place < 0) {
                  first_place = p;
                }
                if (n > 0 && c09_ra_hist_[(p + 31) & 31] == ra) {
                  pairs++;
                }
                last_place = p;
                set_slot_of_place(p, s);
                c09_untabled_--;
                n++;
              }
            }
            set_field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s, n);
            set_field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, s, pairs);
            set_field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, s, first_place);
            set_field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, s, last_place);
            if (c09_ra_hist_[newest_before] == ra) {
              c09_prev_slot_ = s;
            }
            slot = s;
            break;
          }
        }
      }
    }
    if (slot == 15) {
      c09_untabled_++;
    } else {
      set_field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, slot,
                field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, slot) + 1);
      set_field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, slot, c09_ra_head_);
      if (c09_prev_slot_ == slot) {
        set_field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, slot,
                  field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, slot) + 1);
      }
    }
    c09_prev_slot_ = (slot == 15) ? -1 : slot;
    const int newest = c09_ra_head_;
    c09_ra_hist_[newest] = ra;
    set_slot_of_place(newest, slot);
    c09_ra_head_ = (newest + 1) & 31;
    c09_ra_count_++;
    //// (a period held: one compare says whether it still holds; it is decided after the table's tests, in the old
    ////  scan's order: every active site self-looping returns true and drops the period first, and a held period of 1
    ////  is dropped when two active sites are not all self-looping. The table's tests are two passes over the 15
    ////  slots, so every add stays O(1))
    bool held_period = false;
    if (c09_cycle_period_ > 0) {
      if (c09_ra_count_ > c09_cycle_period_
          && c09_ra_hist_[newest] == c09_ra_hist_[(newest + 32 - c09_cycle_period_) & 31]) {
        held_period = true;
      } else {
        c09_cycle_period_ = 0;
        c09_cycle_end_ra_ = 0;
      }
    }
    //// (the old scan's tests on the table, unchanged in what they decide: a place is read as its age from the newest
    ////  entry (0 the newest, count - 1 the oldest), so the old "one past the newest" is the age -1, an older place
    ////  is a greater age, and a site's self-loop bit is pairs > 0)
    const bool overflow = (c09_untabled_ > 0);
    int active_sites = 0;
    int active_self_loops = 0;
    const int cur_site = c09_prev_slot_;
    if (!overflow && c09_ra_count_ >= 4) {
      int loop_start_age = -1;
      for (int s = 0; s < 15; s++) {
        if (field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s) >= 2) {
          const int age = (newest + 32 - field(c09_site_first_bits_lo_, c09_site_first_bits_hi_, s)) & 31;
          if (age > loop_start_age) {
            loop_start_age = age;
          }
        }
      }
      for (int s = 0; s < 15; s++) {
        if (field(c09_site_counts_bits_lo_, c09_site_counts_bits_hi_, s) > 0
            && ((newest + 32 - field(c09_site_last_bits_lo_, c09_site_last_bits_hi_, s)) & 31) <= loop_start_age) {
          active_sites++;
          if (field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, s) > 0) {
            active_self_loops++;
          }
        }
      }
      if (active_sites >= 2
          && active_self_loops == active_sites
          && cur_site >= 0
          && field(c09_site_pairs_bits_lo_, c09_site_pairs_bits_hi_, cur_site) > 0) {
        c09_cycle_period_ = 0;
        c09_cycle_end_ra_ = 0;
        return true;
      }
    }
    const bool suppress_p1
        = (!overflow && active_sites >= 2 && active_self_loops < active_sites);
    if (held_period) {
      if (c09_cycle_period_ == 1 && suppress_p1) {
        c09_cycle_period_ = 0;
        c09_cycle_end_ra_ = 0;
        return false;
      }
      //// (cut R3: a held period of 2 to 15 sites over a full, tabled window with no self-loop that is p-periodic end to
      ////  end: the hook takes the next adds while each is the window's next periodic entry; with no self-loop the early
      ////  return above cannot fire, suppress_p1 is for p of 1 only, so each such add's answer is ra == c09_cycle_end_ra_)
      if (c09_cycle_period_ >= 2 && c09_cycle_period_ <= 15 && c09_ra_count_ == 32 && c09_untabled_ == 0
          && c09_site_pairs_bits_lo_ == 0 && c09_site_pairs_bits_hi_ == 0) {
        bool periodic = true;
        for (int j = 0; j + c09_cycle_period_ < 32; j++) {
          if (c09_ra_hist_[(c09_ra_head_ + j) & 31] != c09_ra_hist_[(c09_ra_head_ + j + c09_cycle_period_) & 31]) {
            periodic = false;
            break;
          }
        }
        if (periodic) {
          c09_periodic_ok_ = true;
          c09_periodic_phase_ = 0;
          c09_periodic_pending_ = 0;
        }
      }
      return ra == c09_cycle_end_ra_;
    }
    for (int p = 1; p <= 15; p++) {
      if (p == 1 && suppress_p1) {
        continue;
      }
      if (c09_ra_count_ >= 2 * p) {
        bool match = true;
        for (int j = 0; j < p; j++) {
          if (c09_ra_hist_[(newest + 32 - j) & 31]
              != c09_ra_hist_[(newest + 32 - p - j) & 31]) {
            match = false;
            break;
          }
        }
        if (match) {
          c09_cycle_period_ = p;
          c09_cycle_end_ra_ = ra;
          return true;
        }
      }
    }
    return false;

  }
  //// (cut C2: the test of a blocked ra is gone with the list)
  //// inline bool c09_is_blocked_ra(const std::uintptr_t ra) const noexcept {
  ////   for (int i = 0; i < c09_blocked_ra_count_; i++) {
  ////     if (c09_blocked_ras_[i] == ra) {
  ////       return true;
  ////     }
  ////   }
  ////   return false;
  //// }
  static void c09_deferred_flush_trampoline(
      void* const ctx,
      const std::uintptr_t anchor,
      const std::uintptr_t ra) {

    static_cast<accumulator<T>*>(ctx)->c09_try_flush_and_reopen(true,
                                                                anchor,
                                                                ra,
                                                                reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)));

  }
  //// (cut T2 b: the collapses of the hook below are rare; each is in its own cold function, so the value they return through
  ////  memory leaves the hot path of every add, and with it the stack-protector canary; the resizes stay in the hook)
  __attribute__((noinline, cold)) void c09_collapse_the_whole_buf_into_its_first() {

    buf_[0] = ::nico::auto_chunking::c09_collapse_buf_range(buf_.data(), buf_.size());

  }
  __attribute__((noinline, cold)) void c09_collapse_the_open_chunk_part_into_its_mark() {

    buf_[c09_buf_mark_] = ::nico::auto_chunking::c09_collapse_buf_range(buf_.data() + c09_buf_mark_, buf_.size() - c09_buf_mark_);

  }
  //// (cut NSP: the build's -fstack-protector-strong is switched off for this one function of the hot path of every add:
  ////  it has no local array to overrun, its canary came only from the address of its cold lambda's closure; cut M1:
  ////  always inlined into the scalar add, its only caller, which carries the same attribute, so the two never differ
  ////  and one call and return a target += go; the anchor is then add's own frame, just below the caller's; ra is one
  ////  fixed value for every add, as it was while the hook was out of line (its return address was always the same
  ////  place in add), so the ring sees one site as before: a site for each statement would leave a body of 9 or more
  ////  target += with no period the ring can find, so it waits for a stop of its own)
  __attribute__((always_inline, no_stack_protector)) inline void c09_after_push_scalar() {

    stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_add = stan::math::ChainableStack::instance_;
    if (__builtin_expect(tape_of_the_add != nullptr
                             && tape_of_the_add->nico_state_of_the_chain_.c09_heap_attention != 0,
                         0)) {
      ::nico::auto_chunking::c09_check_pending_heap_error();
    }
    const std::uintptr_t ra = reinterpret_cast<std::uintptr_t>(&c09_ra_hist_);
    //// (cut T2 a: the anchor is the scalar add's own frame, only compared with slot places, never read through, so no
    ////  address-taken local and no stack-protector canary on the hot path)
    const std::uintptr_t anchor = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
    //// (cut R2: a loop with one add site and its period of 1 held, the window all that one ra: the slow path would take
    ////  the oldest entry out and put the same ra in, so the counts and pairs stay, the slot's oldest place moves to the
    ////  place after the head and its newest to the head, and its answer is ra == c09_cycle_end_ra_, true; so that is all
    ////  that is done, O(1), with the same result; every other add goes to the cold record of the ra)
    bool at_cycle_end = true;
    if (c09_same_run_ >= 32 && c09_cycle_period_ == 1 && ra == c09_cycle_end_ra_ && c09_prev_slot_ >= 0) {
      c09_same_run_pending_++;
    } else if (c09_periodic_ok_
               && ra == c09_ra_hist_[(c09_ra_head_ - c09_cycle_period_ + c09_periodic_phase_) & 31]) {
      //// (cut R3: the window's next periodic entry, the entry p before the head counted on by the phase, the head held
      ////  until the slow path writes the pending ones; the answer the slow path would give, ra == c09_cycle_end_ra_)
      c09_periodic_pending_++;
      c09_periodic_phase_ = c09_periodic_phase_ + 1 == c09_cycle_period_ ? 0 : c09_periodic_phase_ + 1;
      at_cycle_end = (ra == c09_cycle_end_ra_);
    } else {
      //// (cut C3a: an add that breaks the known period while a chunk is open is closed in the cold path; cut C3a-c: the
      ////  record finds it, before it clears the period, and it is kept only when the add ends no cycle)
      at_cycle_end = c09_record_ra_and_check_end(ra);
      if (at_cycle_end) c09_break_pending_ = false;
    }
    //// (cut Hc: the steady cycle end of an open chunk that wants no flush and is under max_size_, today's statements
    ////  for it in today's order, kept in the hook; every other path in the cold function below, given the hook's own
    ////  ra and anchor, the cycle end and the want of a flush when it was found here (-1 when it was not, and then the
    ////  adds of the chunk are counted there, as today))
    int want_of_the_cycle = -1;
    if (c09_nested_open_ && at_cycle_end
        && (tape_of_the_add == nullptr || tape_of_the_add->nico_state_of_the_chain_.c09_chunk_escaped == 0)) {
      c09_adds_in_chunk_++;
      //// (cut F12: F2, the chain's loop tables and the tape read once here for the three calls; F1,
      ////  should_flush says when it has just tested the open chunk's bytes under its budget, so the cycle end's CE1,
      ////  which measures fewer bytes against the same budget, is not measured again)
      std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_add
          = ::nico::auto_chunking::off_tls_aux();
      bool under_the_budget = false;
      const bool want_flush
          = ::nico::auto_chunking::c09_should_flush_chunk(aux_of_the_add, tape_of_the_add, under_the_budget)
            || (__builtin_expect(tape_of_the_add != nullptr
                                     && tape_of_the_add->nico_state_of_the_chain_.c09_heap_attention != 0,
                                 0)
                && ::nico::auto_chunking::c09_has_deferred_flush());
      if (!want_flush && buf_.size() < static_cast<std::size_t>(max_size_)) {
        ::nico::auto_chunking::c09_check_cycle_before_flush(aux_of_the_add, tape_of_the_add, c09_buf_mark_,
                                                            buf_.size(), false, under_the_budget);
        return;
      }
      want_of_the_cycle = want_flush ? 1 : 0;
    }
    [this](const std::uintptr_t ra_of_the_add,
           const std::uintptr_t anchor_given,
           const bool cycle_end,
           const int want) __attribute__((noinline, cold)) {
      //// (cut C3a-b: the break the record branch kept for this lambda, read once and cleared)
      const bool break_of_the_period = c09_break_pending_;
      c09_break_pending_ = false;
      //// (cut IF1 c: before the seal, an add met whilst a fill is probed (a loop's first add
      ////  comes here, no chunk open) rejects that fill's plan when its last row is still unwritten, so a fill whose loop
      ////  body adds gets no plan and never arms after the seal; the probe check alone, never the disarm)
      if (!::nico::auto_chunking::the_workspace_is_sealed()) {
        ::nico::auto_chunking::vec_collapse_disarm_for_accumulator(true);
      }
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_hook = stan::math::ChainableStack::instance_;
      //// (cut LP1, replacing ADD1's count and NI1's stop: an add made inside a function log_prob calls (a _lp function
      ////  that is not inlined, its caller's stack pointer below log_prob's own) drives the cycle as log_prob's own add
      ////  does, so a loop of them is chunked. The chunk it opens or flushes keeps log_prob's frame bottom as its stack
      ////  anchor, so the function's locals stay callee locals and are never recorded as slots; the add's own frame is
      ////  kept as the lowest frame live at it, and the read test after a flush (XR1) exempts only holders below it, so a
      ////  local of the function carried across its add stops by name, never a wrong value)
      const bool an_add_of_a_callee = tape_of_the_hook != nullptr
          && c09_add_caller_sp_ < tape_of_the_hook->nico_state_of_the_chain_.c09_lr_frame_bottom;
      const std::uintptr_t anchor_of_the_add
          = an_add_of_a_callee ? tape_of_the_hook->nico_state_of_the_chain_.c09_lr_frame_bottom : anchor_given;
      if (tape_of_the_hook != nullptr) {
        std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_place
            = ::nico::auto_chunking::off_tls_aux();
        aux_of_the_place.c09_place_of_the_last_cold_add = anchor_given;
      }
      if (!c09_nested_open_) {
        //// (cut CE2: the work since the last add of the model with no chunk open, or since the claim: a chunked function
        ////  gives its chunk's tape back and any request of 49 elements or more outside a chunk is stopped by the arena's
        ////  own test, so past the bytes of one chunk this work ran unchunked, a loop no other test sees (a user function
        ////  summing into its own local, called once), and it stops by name (B03 / G04); then the mark moves here)
        if (c09_owning_ && tape_of_the_hook != nullptr) {
          const std::size_t budget_of_a_chunk = ::nico::auto_chunking::c09_chunk_budget_bytes();
          if (c09_ce2_marked_ && budget_of_a_chunk != static_cast<std::size_t>(-1)) {
            const std::size_t grown_since_the_mark = tape_of_the_hook->memalloc_.c09_bytes_since(c09_ce2_cp_);
            if (grown_since_the_mark > budget_of_a_chunk && ::nico::auto_chunking::the_workspace_is_sealed()
                && ::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::evaluation_runs()) {
              ::nico::auto_chunking::never_run_unchunked("work between two adds of the model past the bytes of one chunk with no chunk open",
                  static_cast<long>(grown_since_the_mark / 8));
            }
          }
          c09_ce2_cp_ = tape_of_the_hook->memalloc_.c09_save();
          c09_ce2_marked_ = true;
          //// (cut CE4: the work since the last chunk opened or closed, or since the claim, adds included:
          ////  past the bytes of one chunk with no chunk open, the adds ran as a loop the ring found no period for (an add
          ////  site that follows the data), unchunked, and it stops by name (B03 / G04); the mark is not moved here)
          if (c09_ce4_marked_ && budget_of_a_chunk != static_cast<std::size_t>(-1)) {
            const std::size_t grown_since_the_open = tape_of_the_hook->memalloc_.c09_bytes_since(c09_ce4_cp_);
            if (grown_since_the_open > budget_of_a_chunk && ::nico::auto_chunking::the_workspace_is_sealed()
                && ::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::evaluation_runs()) {
              ::nico::auto_chunking::never_run_unchunked("adds of the model past the bytes of one chunk with no chunk open (no period found: an add site that "
                  "follows the data)",
                  static_cast<long>(grown_since_the_open / 8));
            }
          }
        }
        if (cycle_end) {
          if (buf_.size() + 2 >= static_cast<std::size_t>(max_size_)) {
            c09_collapse_the_whole_buf_into_its_first();
            buf_.resize(1);
          }
          c09_buf_mark_ = buf_.size();
          c09_adds_in_chunk_ = 0;
          if (::nico::auto_chunking::c09_open_chunk(anchor_of_the_add,
                                                    c09_pool_mark_)) {
            c09_nested_open_ = true;
            c09_refused_over_budget_ = false;
            //// (cut G2S-1 (2): the open chunk's flush, as this accumulator would defer it, for a cycle end at a slot
            ////  write (piece_07's note))
            {
              std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_open
                  = ::nico::auto_chunking::off_tls_aux();
              aux_of_the_open.c09_open_chunk_flush_fn = &c09_deferred_flush_trampoline;
              aux_of_the_open.c09_open_chunk_flush_ctx = static_cast<void*>(this);
              aux_of_the_open.c09_open_chunk_flush_ra = ra_of_the_add;
            }
            //// (cut CE4: a chunk opened, so the second mark moves here; cut F1: not after a clean give-up with no flush
            ////  since, so a loop given up every iteration is measured from its first open)
            if (tape_of_the_hook != nullptr && !c09_ce4_held_) {
              c09_ce4_cp_ = tape_of_the_hook->memalloc_.c09_save();
              c09_ce4_marked_ = true;
            }
          }
        }
        return;
      }
      if (want < 0) {
        //// (an open chunk with no steady cycle end: the adds counted here, then today's escape test, and, with no
        ////  cycle end, today's last branch)
        c09_adds_in_chunk_++;
        if (::nico::auto_chunking::c09_chunk_escaped_of_this_chain() != 0) {
          ::nico::auto_chunking::c09_note_escaped_for_seal_check("an add of an open chunk with no cycle end found the chunk escaped (accumulator)");
          ::nico::auto_chunking::c09_abort_chunk();
          c09_nested_open_ = false;
          c09_adds_in_chunk_ = 0;
        } else if (break_of_the_period && ::nico::auto_chunking::c09_live_in_chunk_heap_count() == 0) {
          //// (cut C3a: the add that breaks the known period ends the open chunk's last cycle, by the
          ////  cycle end's own check (CE1 on its cycle, its slot notes and row start) and, when that allows, its flush with
          ////  no reopen, as sum() closes it; the next chunk opens only at a cycle end of a known period, as at the
          ////  evaluation's start, so the adds of another loop and its warm-up run with no chunk open, under CE2 between
          ////  adds and CE3 at the sum, and CE1 never measures them as one cycle. A live heap buffer of the chunk keeps
          ////  today's path: its flush waits for the defer, which reopens)
          std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_break
              = ::nico::auto_chunking::off_tls_aux();
          aux_of_the_break.c09_ia_armed = false;
          //// (cut C3a: the check's defer (piece_07, c09_check_cycle_before_flush) would return false for
          ////  a cycle bigger than the smallest, nearly every break, and leave the chunk open with no period; its count
          ////  set to its limit, so the check goes to its flush answer; CE1 still tests the break's cycle first. The
          ////  count is set again at the next open and at an abort)
          aux_of_the_break.c09_defer_count = 4;
          if (::nico::auto_chunking::c09_check_cycle_before_flush(::nico::auto_chunking::off_tls_aux(),
                                                                  stan::math::ChainableStack::instance_,
                                                                  c09_buf_mark_, buf_.size(), true, false)) {
            c09_try_flush_and_reopen(false,
                                     anchor_of_the_add,
                                     ra_of_the_add,
                                     anchor_of_the_add);
          }
          return;
        } else if (buf_.size() >= static_cast<std::size_t>(max_size_)
                   || static_cast<const std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>&>(::nico::auto_chunking::off_tls_aux())
                          .c09_iteration_point_noted) {
          //// (cut IA1: also at the add after a point of an iteration that a read noted, so the probe spans one
          ////  iteration; the collapse below only at a full buf)
          //// (cut N1: a full buf with no cycle end and the open chunk past its bytes, no window and no live heap buffer,
          ////  and a point noted inside the chunk (the last collapse's, c09_note_buf_collapsed): this add is taken as a
          ////  cycle end that wants a flush, the same test and flush as below, its last row the adds since that point.
          ////  With no point noted yet, today's collapse notes one. A defer of the test has noted this add's point
          ////  already, so the collapse then sets only the buf's place, with no second note at the same stack sizes.
          ////  The chain's loop tables are read through a type that waits for T)
          bool noted_by_the_defer = false;
          //// (cut N1b: this add deferred the flush: no collapse now, so the stacks stay as they are and the defer can fire
          ////  when the loop body's buffer is freed; a buf still full is collapsed by check_size at the next push)
          bool deferred_now = false;
          //// (cut F12: the tables and the tape given as read here; should_flush's F1 out not used on this path)
          bool under_the_budget_at_a_full_buf = false;
          if (!::nico::auto_chunking::c09_has_active_window(::nico::auto_chunking::off_tls_aux())
              && ::nico::auto_chunking::c09_should_flush_chunk(::nico::auto_chunking::off_tls_aux(),
                                                               stan::math::ChainableStack::instance_,
                                                               under_the_budget_at_a_full_buf)) {
            const std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux
                = ::nico::auto_chunking::off_tls_aux();
            if (aux.c09_prev_cycle_vs > aux.c09_mark_vs) {
              if (::nico::auto_chunking::c09_check_cycle_before_flush(::nico::auto_chunking::off_tls_aux(),
                                                                      stan::math::ChainableStack::instance_,
                                                                      c09_buf_mark_, buf_.size(), true, false)) {
                //// (cut F1 d: a live vector holding an operation of the window defers it the same way)
                if (::nico::auto_chunking::c09_live_in_chunk_heap_count() > 0 || aux.c09_window_op_holders > 0) {
                  //// (cut N1b: a live heap buffer of the loop body (a vector local to it) keeps the flush from running
                  ////  now: it is deferred through the trampoline, as the cycle-end path defers it, and fires when the
                  ////  buffer is freed with the stacks unchanged; G1's flag stays as the belt for a defer never fired)
                  ::nico::auto_chunking::c09_defer_flush(&c09_deferred_flush_trampoline,
                                                         static_cast<void*>(this),
                                                         anchor_of_the_add,
                                                         ra_of_the_add);
                  c09_refused_over_budget_ = true;
                  deferred_now = true;
                } else {
                  c09_try_flush_and_reopen(true,
                                           anchor_of_the_add,
                                           ra_of_the_add,
                                           anchor_of_the_add);
                  return;
                }
              } else {
                noted_by_the_defer = true;
              }
            }
          }
          if (buf_.size() >= static_cast<std::size_t>(max_size_) && !deferred_now) {
            const std::uint8_t saved_active = ::nico::auto_chunking::c09_chunk_active_of_this_chain();
            ::nico::auto_chunking::c09_chunk_active_of_this_chain() = 0;
            if (c09_buf_mark_ < buf_.size()) {
              c09_collapse_the_open_chunk_part_into_its_mark();
              buf_.resize(c09_buf_mark_ + 1);
              if (noted_by_the_defer) {
                std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_defer
                    = ::nico::auto_chunking::off_tls_aux();
                aux_of_the_defer.c09_prev_cycle_buf = buf_.size();
              } else {
                ::nico::auto_chunking::c09_note_buf_collapsed(buf_.size());
              }
            }
            ::nico::auto_chunking::c09_chunk_active_of_this_chain() = saved_active;
          }
        }
        //// (cut IA1: an open chunk at an add with no cycle end: its stack sizes, arena bytes and buf size now, the notes
        ////  counted from here, and the read's step test armed, so a read that starts the next iteration with nothing
        ////  made or noted since can note this add's point)
        if (c09_nested_open_) {
          std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_add
              = ::nico::auto_chunking::off_tls_aux();
          stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_add = stan::math::ChainableStack::instance_;
          if (tape_of_the_add != nullptr) {
            aux_of_the_add.c09_vs_at_last_add = tape_of_the_add->var_stack_.size();
            aux_of_the_add.c09_vn_at_last_add = tape_of_the_add->var_nochain_stack_.size();
            aux_of_the_add.c09_bytes_at_last_add = tape_of_the_add->memalloc_.c09_bytes_since(aux_of_the_add.c09_mem_cp);
            aux_of_the_add.c09_buf_at_last_add = buf_.size();
            aux_of_the_add.c09_events_since_add = 0;
            aux_of_the_add.c09_ia_armed = true;
          }
        }
        return;
      }
      //// (cut IA1: a cycle end the ring found: the read's step test is not needed, so it is disarmed here, on the cold
      ////  path only)
      std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_cycle_end
          = ::nico::auto_chunking::off_tls_aux();
      aux_of_the_cycle_end.c09_ia_armed = false;
      const bool allow_flush = ::nico::auto_chunking::c09_check_cycle_before_flush(::nico::auto_chunking::off_tls_aux(),
                                                                                    stan::math::ChainableStack::instance_,
                                                                                    c09_buf_mark_,
                                                                                    buf_.size(),
                                                                                    want != 0,
                                                                                    false);
      if (allow_flush) {
        //// (cut F1 d: deferred too while a live vector holds an operation of the window; its let-go fires it)
        if (::nico::auto_chunking::c09_live_in_chunk_heap_count() > 0 || aux_of_the_cycle_end.c09_window_op_holders > 0) {
          ::nico::auto_chunking::c09_defer_flush(&c09_deferred_flush_trampoline,
                                                 static_cast<void*>(this),
                                                 anchor_of_the_add,
                                                 ra_of_the_add);
        } else {
          c09_try_flush_and_reopen(true,
                                   anchor_of_the_add,
                                   ra_of_the_add,
                                   anchor_of_the_add);
        }
      } else if (buf_.size() >= static_cast<std::size_t>(max_size_)) {
        const std::uint8_t saved_active = ::nico::auto_chunking::c09_chunk_active_of_this_chain();
        ::nico::auto_chunking::c09_chunk_active_of_this_chain() = 0;
        if (c09_buf_mark_ < buf_.size()) {
          c09_collapse_the_open_chunk_part_into_its_mark();
          buf_.resize(c09_buf_mark_ + 1);
          ::nico::auto_chunking::c09_note_buf_collapsed(buf_.size());
        }
        ::nico::auto_chunking::c09_chunk_active_of_this_chain() = saved_active;
      }
    }(ra, anchor, at_cycle_end, want_of_the_cycle);

  }
  void c09_try_flush_and_reopen(
      const bool reopen,
      const std::uintptr_t stack_anchor,
      const std::uintptr_t call_ra,
      const std::uintptr_t frame_of_the_caller) {

    if (!c09_nested_open_) {
      return;
    }
    //// (cut D1: the frame of the noinline hook, sum()'s noinline flush or the trampoline that called this flush; a frame
    ////  slot at or below it is in a frame that has returned, and the flush leaves it untouched)
    std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_flush
        = ::nico::auto_chunking::off_tls_aux();
    aux_of_the_flush.c09_frame_of_the_flush = frame_of_the_caller;
    const bool flushed = ::nico::auto_chunking::c09_flush_chunk(
        buf_.data(),
        c09_buf_mark_,
        buf_.size(),
        c09_pool_mark_,
        c09_flushed_val_);
    if (flushed) {
      buf_.resize(c09_buf_mark_);
      c09_nested_open_ = false;
      c09_adds_in_chunk_ = 0;
      //// (cut CE2: a chunk closed normally, its tape given back, so the work after it is measured from here, never the
      ////  nodes a chunked loop keeps; a chunk given up leaves the mark where it was, so its unchunked tape still counts)
      if (c09_owning_ && stan::math::ChainableStack::instance_ != nullptr) {
        c09_ce2_cp_ = stan::math::ChainableStack::instance_->memalloc_.c09_save();
        c09_ce2_marked_ = true;
        //// (cut CE4: a chunk closed normally, its window given back, so the second mark moves here too; a reopen below
        ////  moves it again at its open)
        c09_ce4_cp_ = c09_ce2_cp_;
        c09_ce4_marked_ = true;
      }
      //// (cut F1: a flush succeeded, so a clean give-up before it no longer holds CE4's mark)
      c09_ce4_held_ = false;
      if (reopen) {
        if (buf_.size() + 2 >= static_cast<std::size_t>(max_size_)) {
          const stan::math::var_value<double> collapsed
              = ::nico::auto_chunking::c09_collapse_buf_range(
                  buf_.data(),
                  buf_.size());
          buf_.resize(1);
          buf_[0] = collapsed;
        }
        c09_buf_mark_ = buf_.size();
        if (::nico::auto_chunking::c09_open_chunk(
                stack_anchor,
                c09_pool_mark_)) {
          c09_nested_open_ = true;
          c09_refused_over_budget_ = false;
          //// (cut G2S-1 (2): as at the add hook's open)
          aux_of_the_flush.c09_open_chunk_flush_fn = &c09_deferred_flush_trampoline;
          aux_of_the_flush.c09_open_chunk_flush_ctx = static_cast<void*>(this);
          aux_of_the_flush.c09_open_chunk_flush_ra = call_ra;
        }
      } else {
        ::nico::auto_chunking::c09_clear_deferred_flush();
      }
    } else if (aux_of_the_flush.c09_flush_refused_clean) {
      //// (cut F1: given up clean, a pool operation in the window and nothing given back: no
      ////  seal mark; the next cycle end opens above the operation. CE2's mark moves here, so the next add measures only
      ////  the work after this point; CE4's mark moves here too at the first clean give-up and is then held (F1 b below)
      ////  until a flush succeeds)
      ::nico::auto_chunking::c09_abort_chunk();
      c09_nested_open_ = false;
      c09_adds_in_chunk_ = 0;
      if (c09_owning_ && stan::math::ChainableStack::instance_ != nullptr) {
        c09_ce2_cp_ = stan::math::ChainableStack::instance_->memalloc_.c09_save();
        c09_ce2_marked_ = true;
        //// (cut F1 b: a flush is tried only past the budget, so the window given up is already
        ////  past one chunk's bytes, and CE4 at the next add would stop it from the open's mark at once. The first clean
        ////  give-up moves CE4's mark here and holds it; a later one leaves it, so a loop with a pool operation in every
        ////  iteration still stops by name one window after its first give-up)
        if (!c09_ce4_held_) {
          c09_ce4_cp_ = c09_ce2_cp_;
          c09_ce4_marked_ = true;
        }
      }
      c09_ce4_held_ = true;
      (void)call_ra;
    } else {
      //// (a chunk that could not be flushed stays on the tape as Stan made it: marked for the seal check, as an
      ////  escape is, so that after the seal the loop's end stops by name when the tape grew past min(48,
      ////  chunk_size - 1) from here; nothing runs unchunked in silence)
      ::nico::auto_chunking::c09_note_escaped_for_seal_check("the flush and reopen of the chunk failed (accumulator, c09_try_flush_and_reopen's caller)");
      ::nico::auto_chunking::c09_abort_chunk();
      c09_nested_open_ = false;
      c09_adds_in_chunk_ = 0;
      //// (cut C2: the ra of a refused flush is no longer blocked. Under M1 every add has the
      ////  one ra &c09_ra_hist_, so a block of it shut every later open of the evaluation; a refused flush is marked for
      ////  the seal check above, so its loop still stops by name past the bytes of one chunk)
      //// if (call_ra != 0
      ////     && ::nico::auto_chunking::c09_last_flush_had_cross_iter()
      ////     && not c09_is_blocked_ra(call_ra)
      ////     && c09_blocked_ra_count_ < 8) {
      ////   c09_blocked_ras_[c09_blocked_ra_count_] = call_ra;
      ////   c09_blocked_ra_count_++;
      //// }
      (void)call_ra;
    }

  }
  void add_the_run() {

    if (run_count_ == 0) return;
    if (c09_nested_open_) {
      ::nico::auto_chunking::c09_abort_chunk();
      c09_nested_open_ = false;
      c09_adds_in_chunk_ = 0;
    }
    const long k = run_operation_;
    const long first = run_first_;
    const long count = run_count_;
    run_operation_ = -1;
    run_count_ = 0;
    //// (one row: Stan's own element read, as before)
    if (count == 1) {
      var x;
      x.vi_.hold_a_handle((static_cast<std::uintptr_t>(first) << 24)
                          | (static_cast<std::uintptr_t>(k + 1) << 2) | 1, false);
      check_size();
      buf_.push_back(x);
      return;
    }
    var s = ::nico::auto_chunking::sum_of_rows_of_an_operation(k, first, count);
    check_size();
    buf_.push_back(s);

  }
#endif

  /**
   * Checks if the internal buffer is full and if so reduces it to 1 element.
   */
  void check_size() {
    if (buf_.size() >= static_cast<std::size_t>(max_size_)) {
#ifdef NICOSTAN_AUTO_CHUNKING
      if (c09_nested_open_) {
        const std::uint8_t saved_active = ::nico::auto_chunking::c09_chunk_active_of_this_chain();
        ::nico::auto_chunking::c09_chunk_active_of_this_chain() = 0;
        if (c09_buf_mark_ < buf_.size()) {
          const std::size_t n_chunk = buf_.size() - c09_buf_mark_;
          stan::math::var_value<double> chunk_partial
              = ::nico::auto_chunking::c09_collapse_buf_range(
                  buf_.data() + c09_buf_mark_,
                  n_chunk);
          buf_.resize(c09_buf_mark_ + 1);
          buf_[c09_buf_mark_] = chunk_partial;
          ::nico::auto_chunking::c09_note_buf_collapsed(buf_.size());
          ::nico::auto_chunking::c09_chunk_active_of_this_chain() = saved_active;
          return;
        }
        ::nico::auto_chunking::c09_abort_chunk();
        c09_nested_open_ = false;
        c09_adds_in_chunk_ = 0;
        //// (cut F1 c: given up as F1's clean give-up is: CE2's mark here, CE4's too when it
        ////  is not held, then held until a flush succeeds, so a loop given up here every iteration stops by name)
        if (c09_owning_ && stan::math::ChainableStack::instance_ != nullptr) {
          c09_ce2_cp_ = stan::math::ChainableStack::instance_->memalloc_.c09_save();
          c09_ce2_marked_ = true;
          if (!c09_ce4_held_) {
            c09_ce4_cp_ = c09_ce2_cp_;
            c09_ce4_marked_ = true;
          }
        }
        c09_ce4_held_ = true;
      }
      const std::uint8_t saved_active = ::nico::auto_chunking::c09_chunk_active_of_this_chain();
      ::nico::auto_chunking::c09_chunk_active_of_this_chain() = 0;
      stan::math::var_value<double> tmp = stan::math::sum(buf_);
      buf_.resize(1);
      buf_[0] = tmp;
      ::nico::auto_chunking::c09_chunk_active_of_this_chain() = saved_active;
#else
      var tmp = stan::math::sum(buf_);
      buf_.resize(1);
      buf_[0] = tmp;
#endif
    }
  }

 public:
  /**
   * Constructor. Reserves space.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the chain's free buffer, made once, taken by reference and cleared: Stan's reserve below takes nothing once
  ////  the buffer has its 130; cut LR1d: always inlined, so its claim runs in the frame of the log_prob that made it)
  __attribute__((always_inline)) accumulator()
      : buffer_of_the_chain_(::nico::made_once_per_chain::a_free_buffer_of_an_accumulator<stan::math::var_value<double>, ::nico::made_once_per_chain::storage_from_the_workspace<stan::math::var_value<double>>>()),
        buf_(buffer_of_the_chain_.elements) {
    buf_.clear();
    try {
      buf_.reserve(static_cast<std::size_t>(max_size_) + 2);
    } catch (...) {
      buffer_of_the_chain_.in_use = false;
      throw;
    }
    c09_owning_ = ::nico::auto_chunking::c09_try_claim_accumulator(
        static_cast<const void*>(this),
        c09_eval_id_);
    //// (cut LR1: the owner of the chain's loop state takes the slot writes of a loop summed into a local, through a
    ////  captureless entry that gives the write's site to the hook)
    if (c09_owning_) {
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_claim = stan::math::ChainableStack::instance_;
      if (tape_of_the_claim != nullptr) {
        //// (cut G1L: a slot write cannot be told to be at the end of a statement of log_prob's own (an inlined user
        ////  function's local sits in log_prob's frame), so no slot opens or drives a chunk; the owner's entry only
        ////  detects a loop summed into a local of log_prob's frame that grows the tape past the bytes of one chunk with
        ////  no chunk open, and stops it by name (B03 / G04: no silent unchunked run). A body writing 9 or more distinct
        ////  slots an iteration overflows the 8 pairs, and LR1b's probe (var.hpp, the miss branch) finds it all the same,
        ////  whatever its number of slots)
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_owner = static_cast<void*>(this);
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_entry = [](void* const owner, const std::uintptr_t site) {
          static_cast<void>(owner);
          static_cast<void>(site);
          //// (only at the thread's own depth, piece_07's open test: a slot of a reduce_sum block or a map_rect job, run
          ////  nested on the chain's stack, is never counted)
          stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_entry
              = stan::math::ChainableStack::instance_;
          if (tape_of_the_entry == nullptr) {
            return;
          }
          const std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::state_of_the_thread, void>& st_of_the_entry
              = ::nico::auto_chunking::state_of_this_thread();
          if (tape_of_the_entry->nested_var_stack_sizes_.size() != st_of_the_entry.depth) {
            return;
          }
          ::nico::made_once_per_chain::state_of_a_chain& chain_of_the_entry = tape_of_the_entry->nico_state_of_the_chain_;
          //// (a chunk an add opened holds the loop: it is chunked, so never stopped)
          if (chain_of_the_entry.c09_chunk_active != 0) {
            chain_of_the_entry.c09_lr_marked = 0;
            return;
          }
          if (chain_of_the_entry.c09_lr_marked == 0) {
            const stan::math::stack_alloc::c09_checkpoint mark = tape_of_the_entry->memalloc_.c09_save();
            chain_of_the_entry.c09_lr_mark_block = mark.cur_block;
            chain_of_the_entry.c09_lr_mark_loc = mark.next_loc;
            chain_of_the_entry.c09_lr_mark_end = mark.cur_block_end;
            chain_of_the_entry.c09_lr_marked = 1;
            return;
          }
          //// (at this repeated write itself: the arena's bytes since the mark, against the calculator's bytes of one
          ////  chunk; before the seal the sizing gradients only grow the workspace)
          const stan::math::stack_alloc::c09_checkpoint mark{chain_of_the_entry.c09_lr_mark_block,
                                                             chain_of_the_entry.c09_lr_mark_loc,
                                                             chain_of_the_entry.c09_lr_mark_end};
          const std::size_t grown = tape_of_the_entry->memalloc_.c09_bytes_since(mark);
          if (grown > ::nico::auto_chunking::c09_chunk_budget_bytes()
              && ::nico::auto_chunking::the_workspace_is_sealed()
              && ::nico::auto_chunking::chunking_is_on()
              && ::nico::auto_chunking::evaluation_runs()) {
            ::nico::auto_chunking::never_run_unchunked("a loop summing into a local variable",
                                                       static_cast<long>(grown / 8));
          }
        };
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_marked = 0;
        //// (cut D5: c09_lr_last_slot and c09_lr_last_ra are no longer zeroed here, nor written in var.hpp's assignment:
        ////  nothing reads them)
        //// (cut LR1 part 12: the 8 pairs, the chain's 16 numbers of the workspace made once, fetched at each claim so a
        ////  workspace made again is never read through an old pointer, and zeroed)
        std::uintptr_t* const pairs_of_the_claim
            = ::nico::made_once_per_chain::vector_of_the_chain<std::uintptr_t, std::integral_constant<long, 2811282250L>>(16).data();
        for (int q = 0; q < 16; q++) pairs_of_the_claim[q] = 0;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_pairs = pairs_of_the_claim;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_pairs_head = 0;
        //// (cut LR1b: no probe, no miss counted and no loop found yet, so the first miss becomes the probe)
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_slot = 0;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_site = 0;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_count = 0;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_hit = 0;
        //// (cut LR1c: no period known and no write counted since a meeting)
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_period = 0;
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_brent_since_hit = 0;
        //// (cut LR1d: log_prob's stack pointer, the frame address of a noinline call made from this inlined constructor
        ////  plus its return address and saved frame pointer; every slot of log_prob's own frame is at or above it, and
        ////  every slot of a function it calls is below it)
        tape_of_the_claim->nico_state_of_the_chain_.c09_lr_frame_bottom = []() __attribute__((noinline)) {
          return reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)) + 16;
        }();
        //// (cut FT1: the top of log_prob's own frame, its frame pointer (this constructor is inlined into log_prob, whose
        ////  64-byte stack realignment keeps a frame pointer) plus the saved frame pointer and return address; if that frame
        ////  is not above this accumulator, which lives in log_prob's frame, the constructor was not inlined, and the bound
        ////  of before, the owner plus 1 MiB, is kept)
        {
          const std::uintptr_t bottom_of_the_claim = tape_of_the_claim->nico_state_of_the_chain_.c09_lr_frame_bottom;
          const std::uintptr_t top_of_the_frame = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)) + 16;
          const std::uintptr_t this_place = reinterpret_cast<std::uintptr_t>(this);
          const std::uintptr_t top_of_the_claim
              = top_of_the_frame > this_place + sizeof(*this) ? top_of_the_frame : this_place + (1ULL << 20);
          tape_of_the_claim->nico_state_of_the_chain_.c09_lr_frame_span
              = top_of_the_claim > bottom_of_the_claim ? top_of_the_claim - bottom_of_the_claim : 0;
        }
        //// (cut CE2: the first mark, at the claim: the parameters are views onto BridgeStan's block of them, made before
        ////  log_prob runs, so the work after this point is the model's own)
        c09_ce2_cp_ = tape_of_the_claim->memalloc_.c09_save();
        c09_ce2_marked_ = true;
        //// (cut CE4: its first mark, the claim's place too)
        c09_ce4_cp_ = c09_ce2_cp_;
        c09_ce4_marked_ = true;
      }
    }
  }
  //// (one accumulator per buffer of the chain: never copied)
  accumulator(const accumulator&) = delete;
  accumulator& operator=(const accumulator&) = delete;
#else
  accumulator() : buf_() {
    buf_.reserve(max_size_);
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  ~accumulator() {
    //// (cut G2S-1 (2): a gone accumulator is never the open chunk's flush)
    {
      std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_end
          = ::nico::auto_chunking::off_tls_aux();
      if (aux_of_the_end.c09_open_chunk_flush_ctx == static_cast<void*>(this)) {
        aux_of_the_end.c09_open_chunk_flush_fn = nullptr;
        aux_of_the_end.c09_open_chunk_flush_ctx = nullptr;
        aux_of_the_end.c09_open_chunk_flush_ra = 0;
      }
    }
    if (c09_owning_) {
      //// (cut LR1: no slot write is given to this accumulator once it is gone)
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_release = stan::math::ChainableStack::instance_;
      if (tape_of_the_release != nullptr
          && tape_of_the_release->nico_state_of_the_chain_.c09_lr_owner == static_cast<void*>(this)) {
        tape_of_the_release->nico_state_of_the_chain_.c09_lr_owner = nullptr;
        tape_of_the_release->nico_state_of_the_chain_.c09_lr_entry = nullptr;
        tape_of_the_release->nico_state_of_the_chain_.c09_lr_pairs = nullptr;
      }
      ::nico::auto_chunking::c09_release_accumulator(
          static_cast<const void*>(this),
          c09_nested_open_);
      c09_nested_open_ = false;
      c09_owning_ = false;
    }
    //// (the buffer given back to the chain, free, its elements kept for the next accumulator)
    buf_.clear();
    buffer_of_the_chain_.in_use = false;
  }
#endif

  /**
   * Add the specified arithmetic type value to the buffer after
   * static casting it to the class type <code>T</code>.
   *
   * <p>See the std library doc for <code>std::is_arithmetic</code>
   * for information on what counts as an arithmetic type.
   *
   * @tparam S Type of argument
   * @param x Value to add
   */
  //// (cut ADD1: never inlined, as the built objects already have it, so its frame address plus 16 is always the stack
  ////  pointer of the function that made the add; cut NSP: the build's -fstack-protector-strong is switched off for this
  ////  one function of the hot path of every target +=: it has no local array to overrun, its canary came only from the
  ////  addresses of the row test's two numbers; noinline, so it never mixes into a protected caller)
  template <typename S, typename = require_stan_scalar_t<S>>
  __attribute__((noinline, no_stack_protector)) void add(S x) {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (cut PD1: a plain number is summed apart and added once at sum(): no constant vari
    ////  per add, so a data-only loop grows no tape for CE3 to stop)
    if constexpr (std::is_arithmetic<std::decay_t<S>>::value) {
      c09_plain_sum_ += static_cast<double>(x);
      return;
    }
    if constexpr (std::is_same<std::decay_t<S>, var>::value) {
      //// (cut BR1: the chain's test first, its usual answer yes, and only bit 2 unlikely, so the usual add falls
      ////  through both; the same two reads as before, each branch taken only when it was)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
        if (__builtin_expect((::nico::auto_chunking::c09_chunk_active_of_this_chain() & 2) != 0, 0)) {
          ::nico::auto_chunking::vec_collapse_disarm_for_accumulator(false);
        }
      }
      //// (the next row of the run's operation: its handle the run's next one, bit for bit; added at once)
      if (run_count_ > 0
          && x.vi_.raw() == ((static_cast<std::uintptr_t>(run_first_ + run_count_) << 24)
                             | (static_cast<std::uintptr_t>(run_operation_ + 1) << 2) | 1)) {
        ++run_count_;
        return;
      }
      long k = -1;
      long i = -1;
      if (::nico::auto_chunking::row_of_an_operation_is_added(x.vi_.raw(), k, i)) {
        if (run_count_ > 0 && k == run_operation_ && i == run_first_ + run_count_) {
          ++run_count_;
          return;
        }
        add_the_run();
        run_operation_ = k;
        run_first_ = i;
        run_count_ = 1;
        return;
      }
      //// (a held closing's node of the ring: kept as it is, not made a var, so that the closings held after
      ////  it are still pending when the sum is asked and run together with it)
      if (::nico::auto_chunking::node_is_a_held_closing(x.vi_.raw())) {
        if (c09_nested_open_) {
          ::nico::auto_chunking::c09_abort_chunk();
          c09_nested_open_ = false;
          c09_adds_in_chunk_ = 0;
          //// (cut F1 c: given up as F1's clean give-up is, so a loop adding a held closing
          ////  every iteration is measured from its first give-up and stops by name past one chunk's bytes: CE2's mark
          ////  here, and CE4's too when it is not held, then held until a flush succeeds)
          if (c09_owning_ && stan::math::ChainableStack::instance_ != nullptr) {
            c09_ce2_cp_ = stan::math::ChainableStack::instance_->memalloc_.c09_save();
            c09_ce2_marked_ = true;
            if (!c09_ce4_held_) {
              c09_ce4_cp_ = c09_ce2_cp_;
              c09_ce4_marked_ = true;
            }
          }
          c09_ce4_held_ = true;
        }
        check_size();
        buf_.emplace_back();
        buf_.back().vi_.hold_a_handle(x.vi_.raw(), false);
        return;
      }
      if (c09_owning_) {
        if (buf_.size() >= static_cast<std::size_t>(max_size_)) {
          check_size();
        }
        const std::uint8_t saved_active = ::nico::auto_chunking::c09_chunk_active_of_this_chain();
        ::nico::auto_chunking::c09_chunk_active_of_this_chain() = 0;
        buf_.push_back(x);
        ::nico::auto_chunking::c09_chunk_active_of_this_chain() = saved_active;
        c09_total_adds_++;
        //// (cut ADD1: the caller's stack pointer, this add's frame address plus its return address and saved frame
        ////  pointer)
        c09_add_caller_sp_ = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)) + 16;
        c09_after_push_scalar();
        return;
      }
    }
#endif
    check_size();
    buf_.push_back(x);
  }

  /**
   * Add each entry in the specified matrix, vector, or row vector
   * of values to the buffer.
   *
   * @tparam S type of the matrix
   * @param m Matrix of values to add
   */
  template <typename S, require_matrix_t<S>* = nullptr>
  inline void add(const S& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (cut PD1 b: a matrix of plain numbers is summed apart, as a plain number is, with no vari)
    if constexpr (std::is_arithmetic<value_type_t<S>>::value) {
      c09_plain_sum_ += static_cast<double>(stan::math::sum(m));
      return;
    } else {
      //// (cut AV1: a matrix of vars added through the scalar add, as the std::vector overload
      ////  is, so its add's hook sees it and a loop of vector-valued adds chunks)
      this->add(stan::math::sum(m));
      return;
    }
#endif
    check_size();
    buf_.push_back(stan::math::sum(m));
  }

  /**
   * Add each entry in the specified std vector of values to the buffer.
   *
   * @tparam S type of the matrix
   * @param xs std vector of values to add
   */
  template <typename S, require_std_vector_vt<is_stan_scalar, S>* = nullptr>
  inline void add(const S& xs) {
    check_size();
    this->add(stan::math::sum(xs));
  }

  /**
   * Recursively add each entry in the specified standard vector containint
   * containers to the buffer.
   *
   * @tparam S Type of value to recursively add.
   * @param xs Vector of entries to add
   */
  template <typename S,
            require_std_vector_vt<is_container_or_var_matrix, S>* = nullptr>
  inline void add(const S& xs) {
    check_size();
    for (const auto& i : xs) {
      this->add(i);
    }
  }

#ifdef STAN_OPENCL
  /**
   * Sum each entry and then push to the buffer.
   * @tparam S A Type inheriting from `matrix_cl_base`
   * @param xs An OpenCL matrix
   */
  template <typename S,
            require_all_kernel_expressions_and_none_scalar_t<S>* = nullptr>
  inline void add(const var_value<S>& xs) {
    check_size();
    buf_.push_back(stan::math::sum(xs));
  }

  /**
   * Sum each entry and then push to the buffer.
   * @tparam S A Type inheriting from `matrix_cl_base`
   * @param xs An OpenCL matrix
   */
  template <typename S,
            require_all_kernel_expressions_and_none_scalar_t<S>* = nullptr>
  inline void add(const S& xs) {
    check_size();
    buf_.push_back(stan::math::sum(xs));
  }

#endif
  /**
   * Return the sum of the accumulated values.
   *
   * @return Sum of accumulated values.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  inline var sum() const {
    accumulator* const self = const_cast<accumulator*>(this);
    //// (cut IF1 b: a fill still held when the target is summed, with no add after it, stops
    ////  by name as at an add: add()'s own test, the same call)
    if (::nico::made_once_per_chain::this_thread_has_a_chain()
        && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 2) != 0) {
      ::nico::auto_chunking::vec_collapse_disarm_for_accumulator(false);
    }
    self->add_the_run();
    ::nico::auto_chunking::c09_check_pending_heap_error();
    if (self->c09_nested_open_) {
      const int stack_probe = 0;
      if (::nico::auto_chunking::c09_chunk_escaped_of_this_chain() != 0) {
        ::nico::auto_chunking::c09_note_escaped_for_seal_check("the sum found the open chunk escaped (accumulator)");
        ::nico::auto_chunking::c09_abort_chunk();
        self->c09_nested_open_ = false;
        self->c09_adds_in_chunk_ = 0;
      } else {
        //// (cut MS1: a sum() in the middle of the model (target(), a print of it) may meet a
        ////  live buffer of the open chunk or its pending deferral, which the loop-end check stops by name. Whilst the open
        ////  chunk is measured under its budget, nothing past one chunk's bytes has run unchunked, so the chunk is given up
        ////  clean first, as F1 b; past its budget the check below stops by name, as before)
        if (::nico::auto_chunking::c09_live_in_chunk_heap_count() > 0 || ::nico::auto_chunking::c09_has_deferred_flush()) {
          bool under_the_budget_of_the_sum = false;
          (void)::nico::auto_chunking::c09_should_flush_chunk(::nico::auto_chunking::off_tls_aux(),
                                                              stan::math::ChainableStack::instance_,
                                                              under_the_budget_of_the_sum);
          if (under_the_budget_of_the_sum) {
            ::nico::auto_chunking::c09_abort_chunk();
            self->c09_nested_open_ = false;
            self->c09_adds_in_chunk_ = 0;
            if (self->c09_owning_ && stan::math::ChainableStack::instance_ != nullptr) {
              self->c09_ce2_cp_ = stan::math::ChainableStack::instance_->memalloc_.c09_save();
              self->c09_ce2_marked_ = true;
              if (!self->c09_ce4_held_) {
                self->c09_ce4_cp_ = self->c09_ce2_cp_;
                self->c09_ce4_marked_ = true;
              }
            }
            self->c09_ce4_held_ = true;
          }
        }
        ::nico::auto_chunking::c09_check_loop_end_after_seal();
        if (::nico::auto_chunking::c09_live_in_chunk_heap_count() > 0) {
          ::nico::auto_chunking::c09_abort_chunk();
          self->c09_nested_open_ = false;
          self->c09_adds_in_chunk_ = 0;
        } else if (self->c09_adds_in_chunk_ > 0) {
          //// (cut G1: an open chunk with no window whose flush past its bytes a live heap buffer refused at a full buf
          ////  (N1's one refusal) would run as one tape here: it is given up as an escape is, and the seal check below
          ////  stops by name; every other open chunk flushes whole at the loop's end as today)
          const std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux
              = ::nico::auto_chunking::off_tls_aux();
          if (self->c09_refused_over_budget_
              && !::nico::auto_chunking::c09_has_active_window(aux)
              && aux.c09_open_chunk_budget != static_cast<std::size_t>(-1)) {
            ::nico::auto_chunking::c09_note_escaped_for_seal_check("the sum: a flush past the chunk's bytes, refused by a live buffer of the loop body, never fired (accumulator, G1)");
            ::nico::auto_chunking::c09_abort_chunk();
            self->c09_nested_open_ = false;
            self->c09_adds_in_chunk_ = 0;
          } else {
            //// (cut D1: the final flush runs in a noinline lambda, so its frame is below every frame of the model that
            ////  called sum(), inlined or not; a frame slot at or below it is in a frame that has returned)
            const std::uintptr_t anchor_of_the_sum = reinterpret_cast<std::uintptr_t>(&stack_probe);
            [self, anchor_of_the_sum]() __attribute__((noinline)) {
              self->c09_try_flush_and_reopen(false,
                                             anchor_of_the_sum,
                                             0,
                                             reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0)));
            }();
          }
        } else {
          ::nico::auto_chunking::c09_abort_chunk();
          self->c09_nested_open_ = false;
          self->c09_adds_in_chunk_ = 0;
        }
      }
    }
    ::nico::auto_chunking::c09_check_loop_end_after_seal();
    //// (cut CE3, after the final seal check, whatever chunk was open: the test of CE2 made at the sum too. A normal flush
    ////  has moved the mark, so only the work since the last add of the model or since a chunk given up counts; past the
    ////  bytes of one chunk it ran unchunked, whatever add comes or does not come before the sum, and it stops by name)
    if (self->c09_owning_ && self->c09_ce2_marked_) {
      stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_sum = stan::math::ChainableStack::instance_;
      const std::size_t budget_of_the_sum = ::nico::auto_chunking::c09_chunk_budget_bytes();
      if (tape_of_the_sum != nullptr && budget_of_the_sum != static_cast<std::size_t>(-1)
          && ::nico::auto_chunking::the_workspace_is_sealed() && ::nico::auto_chunking::chunking_is_on()
          && ::nico::auto_chunking::evaluation_runs()) {
        const std::size_t grown_before_the_sum = tape_of_the_sum->memalloc_.c09_bytes_since(self->c09_ce2_cp_);
        if (grown_before_the_sum > budget_of_the_sum) {
          ::nico::auto_chunking::never_run_unchunked("work after the last add of the model past the bytes of one chunk, unchunked at the sum",
              static_cast<long>(grown_before_the_sum / 8));
        }
        //// (cut CE4: the same test of the second mark at the sum, so a last run of adds with no period found stops too)
        if (self->c09_ce4_marked_) {
          const std::size_t grown_since_the_open = tape_of_the_sum->memalloc_.c09_bytes_since(self->c09_ce4_cp_);
          if (grown_since_the_open > budget_of_the_sum) {
            ::nico::auto_chunking::never_run_unchunked("adds of the model past the bytes of one chunk with no chunk open, unchunked at the sum (no period "
                "found: an add site that follows the data)",
                static_cast<long>(grown_since_the_open / 8));
          }
        }
      }
    }
    //// (cut SUM1: the old ending, which finalized every flush by its value, kept here as it was)
    //// if (self->c09_flushed_val_ != 0.0) {
    ////   stan::math::var_value<double> flushed_node
    ////       = ::nico::auto_chunking::c09_finalize_flushed_var(self->c09_flushed_val_);
    ////   if (buf_.empty()) {
    ////     return flushed_node;
    ////   }
    ////   return stan::math::sum(buf_) + flushed_node;
    //// }
    //// return stan::math::sum(buf_);
    //// (cut SUM1: only the flushes since the last sum() are finalized, found by the flush
    ////  count, never by their value, which may be an exact 0 with partials that are not; that part's node is added to
    ////  the parts finalized before, so a second sum() (target() in the model block) loses no flushed gradient)
    const std::conditional_t<sizeof(T) != 0, ::nico::auto_chunking::off_tls_aux_tables, void>& aux_of_the_sum
        = ::nico::auto_chunking::off_tls_aux();
    if (aux_of_the_sum.c09_chunks_flushed != self->c09_finalized_chunks_) {
      const stan::math::var_value<double> flushed_part
          = ::nico::auto_chunking::c09_finalize_flushed_var(self->c09_flushed_val_ - self->c09_finalized_val_);
      self->c09_flushed_total_
          = self->c09_has_flushed_total_ ? self->c09_flushed_total_ + flushed_part : flushed_part;
      self->c09_has_flushed_total_ = true;
      self->c09_finalized_val_ = self->c09_flushed_val_;
      self->c09_finalized_chunks_ = aux_of_the_sum.c09_chunks_flushed;
    }
    //// (cut PD1: the plain numbers' sum added once to the sum as it was)
    if (self->c09_has_flushed_total_) {
      const stan::math::var the_sum
          = buf_.empty() ? self->c09_flushed_total_ : stan::math::sum(buf_) + self->c09_flushed_total_;
      return self->c09_plain_sum_ != 0.0 ? the_sum + self->c09_plain_sum_ : the_sum;
    }
    const stan::math::var the_sum = stan::math::sum(buf_);
    return self->c09_plain_sum_ != 0.0 ? the_sum + self->c09_plain_sum_ : the_sum;
  }
#else
  inline var sum() const { return stan::math::sum(buf_); }
#endif
};

}  // namespace math
}  // namespace stan

#endif
