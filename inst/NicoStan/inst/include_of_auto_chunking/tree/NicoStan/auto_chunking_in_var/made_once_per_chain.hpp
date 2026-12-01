#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_MADE_ONCE_PER_CHAIN_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_MADE_ONCE_PER_CHAIN_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

//// -------------------------------------------------------------------------------------
//// The state the engine and its kernels keep for one chain: one workspace, made once with the chain's own autodiff
//// storage (stan::math's AutodiffStackStorage, one for each chain, made before the chain's sampling starts), reused
//// by every gradient of the chain and freed with that storage. Its flags and pointers are kept by name; every object
//// kept from one gradient to the next is made the first time the chain asks for it and kept in one of its places.
//// The engine and its kernels declare no per-thread variable of their own.

namespace nico {
namespace auto_chunking {
struct fast_kept_read_slot;
struct state_of_the_thread;
}  // namespace auto_chunking
namespace chunked_var {
struct nuisance_deserializer_input;
struct nuisance_gradient_input;
}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {
namespace internal {
struct nicostan_nuisance_block_t;
}  // namespace internal
}  // namespace math
}  // namespace stan

namespace nico {
namespace made_once_per_chain {

//// -------------------------------------------------------------------------------------
//// A workspace given up at the end of a sampling call while a block of the library's operator new carved from it was
//// still held (by an object that outlived the call): its record lies in the page after its bytes (allocated with it),
//// so giving one up makes nothing; the chain lists them, and frees each when its last block is given back
struct a_workspace_given_up_with_blocks_still_held {
      char* start;
      std::size_t bytes;
      long blocks_held;
      a_workspace_given_up_with_blocks_still_held* next;
};

//// -------------------------------------------------------------------------------------
//// The places for the objects one chain keeps: each place is given to one object kind (one declaration in the
//// code) the first time any chain asks for it, so a chain holds at most this many objects
constexpr std::size_t most_objects_of_a_chain = 1024;

struct state_of_a_chain {

      //// (the engine's flags and pointers, read on its hottest paths, by name)
      const ::nico::auto_chunking::fast_kept_read_slot* fast_kept_reads = nullptr;
      std::uint8_t c09_chunk_active = 0;
      std::uint8_t c09_chunk_escaped = 0;
      //// (1 whenever the live-heap store may hold a pending error or a deferred flush: set with each, recomputed where
      ////  each is cleared; 0 lets every add skip the store's lookup, 1 takes it as before)
      std::uint8_t c09_heap_attention = 0;
      //// (the chain's slots log, the object made once of slots_written_by_the_flushed_chunks, held by pointer so each
      ////  add reads it in one load; set at its first use, null again when reset() frees the chain's objects)
      void* c09_slots_object = nullptr;
      void* c09_outer_nodes_object = nullptr;
      //// (the leaves nuisance_value made in the open loop chunk, the object made once of
      ////  nuisance_values_made_in_the_open_loop_chunk, held the same way: one load a leaf; null again at reset())
      void* c09_made_leaves_object = nullptr;
      std::uintptr_t c09_stack_anchor = 0;
      //// (set while a recorded slot of a flushed loop has its node in this evaluation: a copy of a var is then
      ////  checked against those nodes, so a node copied anywhere is kept as it is)
      std::uint8_t c09_slot_nodes_live = 0;
      //// (the arena span of the current row of an open c09 chunk, from the row's start to the end of its block: a
      ////  node pointer inside it was made in this row, so its read is not noted; set at each cycle end, 0 length when
      ////  no chunk is open)
      std::uintptr_t c09_row_window_lo = 0;
      std::uintptr_t c09_row_window_len = 0;
      //// (the outer node the open loop chunk appended last, while it has written no slot (n_log 0); else 0: a read of
      ////  it again is one the cold note would drop, so var.hpp's get() and plain() skip the note inline)
      std::uintptr_t c09_last_outer_read = 0;
      //// (cut W1: the outer nodes the open loop chunk appended while it has written no slot, 2048 interleaved places,
      ////  each node at 2*q and its skipped row at 2*q + 1 (same cache line), stamps at 4096 + q, plus a sparse touched
      ////  list for O(k_touched) clearing; carved once per chain in the workspace, fetched at chunk open before active = 1)
      std::uintptr_t* c09_outer_mirror = nullptr;
      std::uint16_t* c09_outer_mirror_touched = nullptr;
      std::uint32_t c09_outer_mirror_n_touched = 0;
      //// (cut LR1: the accumulator that owns the chain's loop state in this evaluation and its entry for a frame slot
      ////  assigned again from the same site (set at its claim, null at its release); the last frame slot assigned with
      ////  no chunk open and the site that assigned it)
      void* c09_lr_owner = nullptr;
      void (*c09_lr_entry)(void*, std::uintptr_t) = nullptr;
      std::uintptr_t c09_lr_last_slot = 0;
      std::uintptr_t c09_lr_last_ra = 0;
      //// (cut LR1 part 12: the last 8 (slot, site) pairs assigned with no chunk open, slot at 2q and site at 2q + 1, the
      ////  chain's vector of the workspace made once (fetched and zeroed at the owner's claim, null at its release), and
      ////  the place the next goes: a loop body writing up to 8 stack slots an iteration repeats one of them)
      std::uintptr_t* c09_lr_pairs = nullptr;
      std::uint8_t c09_lr_pairs_head = 0;
      //// (cut LR1b: Brent's cycle detection on the (slot, site) pair, beside the 8 pairs, so a body writing any number of
      ////  slots an iteration is found: the pair kept as the probe, the misses counted since the claim (a new probe at
      ////  each power of two), and 1 once the probe was met again, a loop found; zeroed at each claim)
      std::uintptr_t c09_lr_brent_slot = 0;
      std::uintptr_t c09_lr_brent_site = 0;
      std::uint32_t c09_lr_brent_count = 0;
      std::uint8_t c09_lr_brent_hit = 0;
      //// (cut LR1c: the found loop's period, the most writes seen between two meetings of the probe, and the writes since
      ////  the last meeting (or since the probe was set); past the period with no meeting the loop has ended, so its mark
      ////  is dropped and no later loop is measured against it; zeroed at each claim)
      std::uint32_t c09_lr_brent_period = 0;
      std::uint32_t c09_lr_brent_since_hit = 0;
      //// (cut LR1d: the bottom of the evaluation's own frame, the stack pointer of log_prob noted at the owner's claim;
      ////  a slot below it is a callee's, whose writes neither open nor drive a chunk)
      std::uintptr_t c09_lr_frame_bottom = 0;
      //// (cut FT1: the span of log_prob's own frame, from its bottom to its frame pointer plus the saved frame pointer and
      ////  return address; a slot of the frame lies within it, and nothing above the frame does)
      std::uintptr_t c09_lr_frame_span = 0;
      //// (cut G1L: 1 while a slot loop of the model's own frame repeats with no chunk open, and the arena's place at its
      ////  first repeat (stack_alloc's c09_checkpoint: block, place, end of the block); zeroed at every claim, and the
      ////  flag cleared by a pair not seen before, which only code outside the loop writes)
      std::uint8_t c09_lr_marked = 0;
      std::size_t c09_lr_mark_block = 0;
      char* c09_lr_mark_loc = nullptr;
      char* c09_lr_mark_end = nullptr;
      std::uint8_t scalar_vec_loop_armed = 0;
      //// (cut SV3 b: the frame slots that keep a row of an open recurrence while the loop chunk is open, each counted a
      ////  holder of its operation, as a vector is, until the slot is next written; at most 32, a 33rd is resolved;
      ////  emptied at each evaluation's start, where the pool starts again, and at reset())
      std::uintptr_t c09_kept_row_slots[32] = {};
      long c09_kept_row_ops[32] = {};
      int c09_n_kept_row_slots = 0;
      bool closing_has_adjoints_now = false;
      ::nico::auto_chunking::state_of_the_thread* state_of_the_engine = nullptr;
      void (*free_the_state_of_the_engine)(void*) = nullptr;
      void* block_of_the_state_of_the_engine = nullptr;
      ::nico::chunked_var::nuisance_deserializer_input* current_nuisance_input = nullptr;
      ::nico::chunked_var::nuisance_gradient_input* current_nuisance_gradient_input = nullptr;
      ::stan::math::internal::nicostan_nuisance_block_t* nicostan_nuisance_block = nullptr;
      std::vector<std::pair<int, double>>* nicostan_nuisance_derivatives_of_the_chunk = nullptr;

      //// (every object kept from one gradient to the next: its place, and how it is freed)
      void* objects[most_objects_of_a_chain] = {};
      void (*free_an_object[most_objects_of_a_chain])(void*) = {};

      //// (the one workspace of the chain, as LC_MVP_workspace_struct: one allocation, made once per sampling call
      ////  before its first iteration, every store of the engine carved from it; before it is allocated each store
      ////  takes the heap and its bytes are counted, once it is sealed any store asking for more is an error naming
      ////  it; its functions are in stan/math/rev/core/vectors_of_the_chain_workspace.hpp)
      char* workspace = nullptr;
      std::size_t allocated_bytes = 0;
      std::size_t used_bytes = 0;
      std::size_t bytes_asked_before_it_was_allocated = 0;
      bool counting_blocks_freed_by_reset = false;
      std::size_t bytes_freed_by_reset = 0;
      bool is_allocated = false;
      bool is_sealed = false;
      //// (the blocks of the library's operator new carved from the workspace, and those dropped with it: when the
      ////  sampling call ends with some still held, the workspace is given up, not freed, until the last comes back)
      std::size_t blocks_of_the_classes_carved = 0;
      std::size_t blocks_of_the_classes_dropped = 0;
      //// (the chain's workspaces given up that way, the last first: each freed when its last block is given back, or
      ////  with the chain)
      a_workspace_given_up_with_blocks_still_held* given_up_workspaces = nullptr;
      //// (cut NT1: the nested tape each chunked call puts on, taken in this chain's own gradients before its seal: for
      ////  each call site of the calculator of a chunk, three words in the table, the site, the length of the chunk it
      ////  handed out last, and the largest nested-tape bytes an element of one of its chunks took; slots found by the
      ////  site, the table carved from this chain's workspace before the seal and cleared with it)
      std::uintptr_t* nt1_table = nullptr;
      long nt1_capacity = 0;
      long nt1_used = 0;
      long nt1_open_call = -1;
      long nt1_open_length = 0;
      //// (cut NT1 b: the depth of inside_the_engine on this chain, as state_of_the_thread::inside, so a nested scope
      ////  records only inside a chunk; balanced by that guard, never reset)
      long nt1_inside = 0;
      //// (cut NT2: the call site of runs_by_chunks whose first call of a few rows, before the seal, runs by chunks to be
      ////  measured, until the first calculator call after it puts the calculator's site in that site's slot; 0 = none)
      std::uintptr_t nt2_open_site = 0;
      //// (cut NT2 b: the rows of that waiting call: only a calculator call of the same rows links it)
      long nt2_open_rows = 0;

      state_of_a_chain() = default;
      state_of_a_chain(const state_of_a_chain&) = delete;
      state_of_a_chain& operator=(const state_of_a_chain&) = delete;

      ~state_of_a_chain() {
            reset();
            if (workspace != nullptr) std::free(workspace);
            workspace = nullptr;
            is_allocated = false;
            while (given_up_workspaces != nullptr) {
                  a_workspace_given_up_with_blocks_still_held* const next = given_up_workspaces->next;
                  std::free(given_up_workspaces->start);
                  given_up_workspaces = next;
            }
      }

      //// (every object and the state of the engine freed; the workspace, if allocated, kept)
      void reset() {
            for (std::size_t place = most_objects_of_a_chain; place > 0; place--) {
                  if (objects[place - 1] != nullptr && free_an_object[place - 1] != nullptr) {
                        free_an_object[place - 1](objects[place - 1]);
                  }
                  objects[place - 1] = nullptr;
            }
            c09_slots_object = nullptr;
            c09_outer_nodes_object = nullptr;
            c09_made_leaves_object = nullptr;
            c09_outer_mirror = nullptr;
            c09_outer_mirror_touched = nullptr;
            c09_outer_mirror_n_touched = 0;
            if (block_of_the_state_of_the_engine != nullptr && free_the_state_of_the_engine != nullptr) {
                  free_the_state_of_the_engine(block_of_the_state_of_the_engine);
            }
            block_of_the_state_of_the_engine = nullptr;
            state_of_the_engine = nullptr;
            //// (cut NT1: the table lies in the workspace given back with this reset, so it is measured again; cut NT1 d:
            ////  one taken from the heap before the workspace was allocated is freed here, as release() frees it)
            if (nt1_table != nullptr) {
                  const char* const c = reinterpret_cast<const char*>(nt1_table);
                  if (!(is_allocated && workspace != nullptr && c >= workspace && c < workspace + allocated_bytes)) {
                        std::free(static_cast<void*>(nt1_table));
                  }
            }
            nt1_table = nullptr;
            nt1_capacity = 0;
            nt1_used = 0;
            nt1_open_call = -1;
            nt1_open_length = 0;
            //// (cut SV3 c: no kept slot carried past a reset)
            c09_n_kept_row_slots = 0;
            //// (cut NT2: nor a site of runs_by_chunks waiting, its slot gone with the table)
            nt2_open_site = 0;
      }

};

}  // namespace made_once_per_chain
}  // namespace nico

#endif
