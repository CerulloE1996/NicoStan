#ifndef STAN_MATH_REV_CORE_VAR_HPP
#define STAN_MATH_REV_CORE_VAR_HPP

#ifdef STAN_OPENCL
#include <stan/math/opencl/rev/vari.hpp>
#include <stan/math/opencl/plain_type.hpp>
#endif
#include <stan/math/rev/core/vari.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/rev/core/chainable_alloc.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/rev/meta/is_vari.hpp>
#include <stan/math/rev/meta/arena_type.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <ostream>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>

namespace nico {
namespace auto_chunking {

//// the vari of a var that holds a row of an operation or a value of the scalar backbone (the lowest bit of its
//// pointer set), made once (defined in operations.hpp)
inline stan::math::vari_value<double>* var_of_a_handle(const std::uintptr_t handle);
//// (the same, one call kept out of line and cold: the copies and reads of a var stay a test and a branch)
__attribute__((noinline, cold)) inline stan::math::vari_value<double>* var_of_a_handle_out_of_line(
    const std::uintptr_t handle) {

      return var_of_a_handle(handle);

}
//// (the value of a row a handle holds, read where its operation keeps it, with no var made; nullptr when
//// the value is read through the var as before; defined in operations.hpp)
inline const double* value_of_a_row_of_an_operation(const std::uintptr_t handle);

struct fast_kept_read_slot {
      std::uint32_t op_tag = 0;
      std::uint32_t rows = 0;
      const double* kept_values = nullptr;
};
//// (the chain's flags of the kept reads and of a chunk's assignments, kept in the chain's workspace made once,
////  nico::made_once_per_chain::state_of_a_chain, and reused by every gradient)
inline const fast_kept_read_slot*& fast_kept_reads_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().fast_kept_reads;

}
inline std::uint8_t& c09_chunk_active_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_chunk_active;

}
inline std::uint8_t& c09_chunk_escaped_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_chunk_escaped;

}
inline std::uintptr_t& c09_stack_anchor_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_stack_anchor;

}
inline std::uint8_t& c09_slot_nodes_live_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_slot_nodes_live;

}
//// (the arena span of the current row of the open chunk: a pointer inside it was made in this row and its read is
////  not noted, inline; every other pointer takes the cold note)
inline std::uintptr_t& c09_row_window_lo_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_row_window_lo;

}
inline std::uintptr_t& c09_row_window_len_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().c09_row_window_len;

}
__attribute__((cold, noinline)) inline void c09_note_a_copy_of_a_slot_node(const void* where,
                                                                           const void* p);
__attribute__((noinline)) inline const void* c09_note_var_assign(const void* slot_addr,
                                                                 const void* old_ptr,
                                                                 const void* new_ptr,
                                                                 const bool a_read_resolving_its_handle);
__attribute__((noinline)) inline void vec_collapse_note_read(const void* p,
                                                             const void* holder,
                                                             const bool a_scalar_node);
__attribute__((cold)) inline void vec_collapse_disarm_for_accumulator(const bool only_the_probes);

//// The pointer to the vari of a var: a var that holds a handle is made a var of its own the first time Stan's
//// own code reads it or a copy of it is made, so no other code ever reads a handle.
template <typename V>
class pointer_to_a_vari {

      mutable V* p_;

 public:
      pointer_to_a_vari() = default;
      pointer_to_a_vari(V* p) noexcept : p_(p) {}
      //// (cut B: the copy and the two assignments are always inlined; the chain's state is read through one load of the
      ////  tape pointer, and each test is one load and one branch of it; the notes stay out of line and cold)
      __attribute__((always_inline)) pointer_to_a_vari(const pointer_to_a_vari& other) : p_(other.get()) {

            if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                  stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
                  if (__builtin_expect(tape != nullptr && tape->nico_state_of_the_chain_.c09_slot_nodes_live != 0, 0)) {
                        ::nico::auto_chunking::c09_note_a_copy_of_a_slot_node(
                            static_cast<const void*>(this),
                            static_cast<const void*>(p_));
                  }
            }

      }
      __attribute__((always_inline)) pointer_to_a_vari& operator=(const pointer_to_a_vari& other) {

            return assign_the_pointer(other.get());

      }
      __attribute__((always_inline)) pointer_to_a_vari& operator=(V* p) {

            return assign_the_pointer(p);

      }
      __attribute__((always_inline)) pointer_to_a_vari& assign_the_pointer(V* const next_p) {

            stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
            if (tape != nullptr) {
                  const ::nico::made_once_per_chain::state_of_a_chain& state = tape->nico_state_of_the_chain_;
                  if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                        if (__builtin_expect(state.c09_slot_nodes_live != 0, 0)) {
                              ::nico::auto_chunking::c09_note_a_copy_of_a_slot_node(static_cast<const void*>(this),
                                                                                    static_cast<const void*>(next_p));
                        }
                  }
                  if (state.c09_chunk_active != 0) {
                        if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                              //// (cut TH2: the holder takes what the note gives back: the pointer written, or the vari a
                              ////  handle of the open window resolves to when it is written to a slot past the statement)
                              p_ = static_cast<V*>(const_cast<void*>(::nico::auto_chunking::c09_note_var_assign(static_cast<const void*>(this),
                                                                                                                 static_cast<const void*>(p_),
                                                                                                                 static_cast<const void*>(next_p),
                                                                                                                 false)));
                              return *this;
                        } else {
                              ::nico::auto_chunking::c09_chunk_escaped_of_this_chain() = 1;
                        }
                  } else {
                        if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                              //// (cut LR1: with no chunk open and an accumulator owning the chain's loop state, the cold
                              ////  note of this assignment's place and site; the same place assigned again from the same
                              ////  site, which only a loop does, is given to the owner as an add site with no add, so a
                              ////  loop summed into a local opens a chunk; captureless, given its two pointers)
                              ////  (only a slot within 1 MiB of the owning accumulator, which lives in the evaluation's
                              ////  frame: a stack slot; an element of a heap or arena buffer fails here, with no call)
                              ////  (cut BR2: the hint on the whole test: the owner is set for all of log_prob, so it is
                              ////  the slot within 1 MiB of it that is rare; the same two reads, in the same order)
                              ////  (cut FT1: the window is log_prob's own frame exactly, from its bottom to its frame
                              ////  pointer, both noted at the claim, not 1 MiB around the owner, which could reach past
                              ////  the top of the stack mapping into a heap buffer; one subtract and one compare, as before)
                              if (__builtin_expect(state.c09_lr_owner != nullptr
                                                   && reinterpret_cast<std::uintptr_t>(this) - state.c09_lr_frame_bottom
                                                          < state.c09_lr_frame_span, 0)) {
                                    [](::nico::made_once_per_chain::state_of_a_chain& chain, const void* const slot)
                                        __attribute__((noinline, cold)) {
                                          const std::uintptr_t place = reinterpret_cast<std::uintptr_t>(slot);
                                          const std::uintptr_t site
                                              = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
                                          //// (part 12: the pair matched against the last 8, so a body writing up to 8
                                          ////  slots an iteration opens; last_slot set before entry, the drive's one slot)
                                          std::uintptr_t* const pairs = chain.c09_lr_pairs;
                                          if (pairs == nullptr) return;
                                          //// (cut LR1d: only a slot of log_prob's own frame; a callee's slot, below
                                          ////  the frame bottom, would flush in the middle of its caller's statement)
                                          if (place < chain.c09_lr_frame_bottom) return;
                                          //// (cut LR1c: every frame-slot write counted since the probe's last
                                          ////  meeting; a found loop whose probe is not met within twice its period
                                          ////  (Brent's own doubling, so an iteration longer than any before ends it
                                          ////  at most log2 of the longest iteration times) has ended, so it is no
                                          ////  longer found and its mark is dropped)
                                          chain.c09_lr_brent_since_hit++;
                                          if (chain.c09_lr_brent_hit != 0
                                              && chain.c09_lr_brent_since_hit / 2U > chain.c09_lr_brent_period) {
                                                chain.c09_lr_brent_hit = 0;
                                                chain.c09_lr_brent_period = 0;
                                                chain.c09_lr_marked = 0;
                                          }
                                          bool seen = false;
                                          for (int q = 0; q < 8; q++) {
                                                if (pairs[2 * q] == place && pairs[2 * q + 1] == site) {
                                                      seen = true;
                                                      break;
                                                }
                                          }
                                          //// (cut D5: the last slot and site are no longer kept: nothing read them)
                                          if (seen) {
                                                //// (cut LR1c: the probe met through the ring, as an iteration writing 8
                                                ////  pairs or fewer leaves it there, is a meeting as in the miss branch;
                                                ////  while a found loop is live its mark belongs to the probe, so any
                                                ////  other ring hit, a repeat inside that loop or a new loop's write, is
                                                ////  not measured against that mark)
                                                if (place == chain.c09_lr_brent_slot && site == chain.c09_lr_brent_site) {
                                                      if (chain.c09_lr_brent_since_hit > chain.c09_lr_brent_period) {
                                                            chain.c09_lr_brent_period = chain.c09_lr_brent_since_hit;
                                                      }
                                                      chain.c09_lr_brent_since_hit = 0;
                                                      chain.c09_lr_brent_hit = 1;
                                                      chain.c09_lr_entry(chain.c09_lr_owner, site);
                                                } else if (chain.c09_lr_brent_hit == 0) {
                                                      chain.c09_lr_entry(chain.c09_lr_owner, site);
                                                }
                                          } else {
                                                //// (cut LR1b: Brent's cycle detection on the pair: met again, the probe
                                                ////  is a loop's write, whatever its number of slots, and drives the owner's
                                                ////  entry as a pair of the 8 does; else a miss is counted, and at each power
                                                ////  of two the pair becomes the new probe and any old mark is dropped.
                                                ////  Straight-line code writes no pair twice, so it never meets the probe)
                                                if (place == chain.c09_lr_brent_slot && site == chain.c09_lr_brent_site) {
                                                      //// (cut LR1c: the period, the most writes seen between two meetings)
                                                      if (chain.c09_lr_brent_since_hit > chain.c09_lr_brent_period) {
                                                            chain.c09_lr_brent_period = chain.c09_lr_brent_since_hit;
                                                      }
                                                      chain.c09_lr_brent_since_hit = 0;
                                                      chain.c09_lr_brent_hit = 1;
                                                      chain.c09_lr_entry(chain.c09_lr_owner, site);
                                                } else {
                                                      chain.c09_lr_brent_count++;
                                                      if ((chain.c09_lr_brent_count & (chain.c09_lr_brent_count - 1U)) == 0U) {
                                                            chain.c09_lr_brent_slot = place;
                                                            chain.c09_lr_brent_site = site;
                                                            chain.c09_lr_brent_hit = 0;
                                                            chain.c09_lr_marked = 0;
                                                            //// (cut LR1c: a new probe, so no period yet and the count from here)
                                                            chain.c09_lr_brent_period = 0;
                                                            chain.c09_lr_brent_since_hit = 0;
                                                      }
                                                      //// (cut G1L: a pair not seen before is code outside the loop, unless
                                                      ////  LR1b has found the loop it is part of)
                                                      if (chain.c09_lr_brent_hit == 0) chain.c09_lr_marked = 0;
                                                }
                                                const unsigned h = chain.c09_lr_pairs_head;
                                                pairs[2 * h] = place;
                                                pairs[2 * h + 1] = site;
                                                chain.c09_lr_pairs_head = static_cast<std::uint8_t>((h + 1) & 7);
                                          }
                                    }(tape->nico_state_of_the_chain_, static_cast<const void*>(this));
                              }
                        }
                  }
            }
            p_ = next_p;
            return *this;

      }
      __attribute__((always_inline)) V* get() const {

            if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                  if (__builtin_expect((reinterpret_cast<std::uintptr_t>(p_) & 1) != 0, 0)) {
                        const void* const the_handle = static_cast<const void*>(p_);
                        p_ = var_of_a_handle_out_of_line(reinterpret_cast<std::uintptr_t>(p_));
                        //// (cut TH1: the handle's vari may be made now, in an open loop chunk's window (a nuisance row, a
                        ////  replayed column): the in-place rewrite is a write of this holder, noted as the assignment notes
                        ////  one (above), so a model-frame holder of it is a slot the flush repoints; cut TH1 b: gated
                        ////  inline on the chain's chunk flag, as the assignment is above, so with no chunk open no call is
                        ////  made)
                        stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read
                            = stan::math::ChainableStack::instance_;
                        if (tape_of_the_read != nullptr && tape_of_the_read->nico_state_of_the_chain_.c09_chunk_active != 0) {
                              if (::nico::auto_chunking::c09_note_var_assign(static_cast<const void*>(this),
                                                                             the_handle,
                                                                             static_cast<const void*>(p_),
                                                                             true)
                                  == the_handle) {
                                    //// (cut TH1b: a holder the chunk cannot record (memory made before it, as a held
                                    ////  parameter block in the chain's workspace) keeps its handle of an operation made
                                    ////  before the chunk, as a read never writes the model's own vars: this read takes the
                                    ////  vari it resolves to, the next read resolves it again)
                                    V* const resolved = p_;
                                    note_the_read_in_an_open_chunk();
                                    p_ = static_cast<V*>(const_cast<void*>(the_handle));
                                    return resolved;
                              }
                        }
                  }
                  note_the_read_in_an_open_chunk();
            } else {
                  //// (cut VM1: a var_value of a matrix (varmat) read while a loop chunk is open, outside the row's span:
                  ////  the cold note runs the stop tests only, never a record of it (VM2's BC1 mark included); no cost on
                  ////  the scalar path, which takes the branch above)
                  stan::math::ChainableStack::AutodiffStackStorage* const tape_of_the_read
                      = stan::math::ChainableStack::instance_;
                  if (tape_of_the_read != nullptr) {
                        const ::nico::made_once_per_chain::state_of_a_chain& state = tape_of_the_read->nico_state_of_the_chain_;
                        if ((state.c09_chunk_active & 3) != 0
                            && reinterpret_cast<std::uintptr_t>(p_) - state.c09_row_window_lo >= state.c09_row_window_len) {
                              ::nico::auto_chunking::vec_collapse_note_read(static_cast<const void*>(p_),
                                                                            static_cast<const void*>(this),
                                                                            false);
                        }
                  }
            }
            return p_;

      }
      //// (a read while a loop chunk is open and the pointer lies outside the row's span: the cold note; the chunk test
      ////  has no expect, as inside a loop chunk it is true on every read)
      __attribute__((always_inline)) void note_the_read_in_an_open_chunk() const {

            stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
            if (tape != nullptr) {
                  const ::nico::made_once_per_chain::state_of_a_chain& state = tape->nico_state_of_the_chain_;
                  //// (cut W1: the outer nodes this chunk appended, sixteen places, in place of the one last appended;
                  ////  the mirror is fetched at the chunk's open before c09_chunk_active & 1 is set; cut W1h: a read the
                  ////  mirror skips writes the row it is skipped in at 32 + q, so a node evicted from the mirror is put in
                  ////  the list again only if a read of it was skipped in this cycle)
                  if ((state.c09_chunk_active & 3) != 0
                      && reinterpret_cast<std::uintptr_t>(p_) - state.c09_row_window_lo >= state.c09_row_window_len) {
                        const std::uintptr_t p_bits = reinterpret_cast<std::uintptr_t>(p_);
                        const std::uintptr_t q = static_cast<std::uintptr_t>((static_cast<std::uint64_t>(p_bits >> 3) * 0x9E3779B97F4A7C15ULL) >> 53);
                        if (state.c09_outer_mirror[2 * q] == p_bits) {
                              state.c09_outer_mirror[2 * q + 1] = state.c09_row_window_lo;
                        } else {
                              ::nico::auto_chunking::vec_collapse_note_read(static_cast<const void*>(p_),
                                                                            static_cast<const void*>(this),
                                                                            true);
                        }
                  }
            }

      }
      //// (E3: the three ways a pointer is read, always inlined, so no read of a node is an out-of-line call)
      __attribute__((always_inline)) operator V*() const {

            return get();

      }
      __attribute__((always_inline)) V* operator->() const {

            return get();

      }
      __attribute__((always_inline)) V& operator*() const {

            return *get();

      }
      //// (the pointer as it is, a handle not made a var: read by the scalar backbone only)
      std::uintptr_t raw() const noexcept {

            return reinterpret_cast<std::uintptr_t>(p_);

      }
      __attribute__((always_inline)) V* plain() const {

            if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                  note_the_read_in_an_open_chunk();
            }
            return p_;

      }
      //// (a written handle given the row it now is, in the var that holds it)
      //// (cut TH2 c: a write of the model (the right-hand side of a fold, which may be a named local) goes through the
      ////  note while a chunk is open, as an assignment does, so a handle of the window held by a slot past the statement
      ////  is resolved and recorded; the engine's own writes (the accumulator's buffer) pass false. Not noexcept, as the
      ////  note's resolution may stop by name)
      void hold_a_handle(const std::uintptr_t handle, const bool a_write_of_the_model) const {

            if constexpr (std::is_same<V, stan::math::vari_value<double>>::value) {
                  if (a_write_of_the_model) {
                        stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
                        if (tape != nullptr && tape->nico_state_of_the_chain_.c09_chunk_active != 0) {
                              p_ = static_cast<V*>(const_cast<void*>(::nico::auto_chunking::c09_note_var_assign(static_cast<const void*>(this),
                                                                                                                 static_cast<const void*>(p_),
                                                                                                                 reinterpret_cast<const void*>(handle),
                                                                                                                 false)));
                              return;
                        }
                  }
            }
            p_ = reinterpret_cast<V*>(handle);

      }

};
//// (v2: the value of a var that holds a handle, out of line and cold: val() of Stan's own var stays a test and a
////  load; a row's value read where its operation keeps it, else the var made)
template <typename V>
__attribute__((noinline)) const double& value_of_a_var_that_holds_a_handle(const pointer_to_a_vari<V>& vi) {

      if ((vi.raw() & 3) == 1) {
            const double* const kept = value_of_a_row_of_an_operation(vi.raw());
            if (kept != nullptr) return *kept;
      }
      return vi->val();

}

}  // namespace auto_chunking
}  // namespace nico

namespace Eigen {

//// (Stan's v.vi(): the pointers of a vector of var written into a vector of vari pointers, and back)
template <typename V>
struct ScalarBinaryOpTraits<V*, ::nico::auto_chunking::pointer_to_a_vari<V>,
                            internal::assign_op<V*, ::nico::auto_chunking::pointer_to_a_vari<V>>> {

      using ReturnType = V*;

};
template <typename V>
struct ScalarBinaryOpTraits<::nico::auto_chunking::pointer_to_a_vari<V>, V*,
                            internal::assign_op<::nico::auto_chunking::pointer_to_a_vari<V>, V*>> {

      using ReturnType = ::nico::auto_chunking::pointer_to_a_vari<V>;

};

}  // namespace Eigen
#endif

namespace stan {
namespace math {

// forward declare
template <typename Vari>
static void grad(Vari* vi);
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the grad of the vari a var points to)
template <typename V>
static void grad(const ::nico::auto_chunking::pointer_to_a_vari<V>& vi) {

      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            ::nico::auto_chunking::fast_kept_reads_of_this_chain() = nullptr;
      }
      grad(vi.get());

}
#endif

/**
 * Independent (input) and dependent (output) variables for gradients.
 *
 * This class acts as a smart pointer, with resources managed by
 * an arena-based memory manager scoped to a single gradient
 * calculation.
 *
 * A var is constructed with a type `T` and used like any
 * other scalar. Arithmetical functions like negation, addition,
 * and subtraction, as well as a range of mathematical functions
 * like exponentiation and powers are overridden to operate on
 * var values objects.
 * @tparam T An Floating point type.
 */
template <typename T>
class var_value<T, require_floating_point_t<T>> {
 public:
  using value_type = std::decay_t<T>;  // type in vari_value.
  using vari_type = vari_value<value_type>;

  /**
   * Pointer to the implementation of this variable.
   *
   * This value should not be modified, but may be accessed in
   * <code>var</code> operators to construct `vari_value<T>`
   * instances.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::auto_chunking::pointer_to_a_vari<vari_type> vi_;
#else
  vari_type* vi_;
#endif

  /**
   * Return `true` if this variable has been
   * declared, but not been defined.  Any attempt to use an
   * undefined variable's value or adjoint will result in a
   * segmentation fault.
   *
   * @return <code>true</code> if this variable does not yet have
   * a defined variable.
   */
  inline bool is_uninitialized() { return (vi_ == nullptr); }

  /**
   * Construct a variable for later assignment.
   *
   * This is implemented as a no-op, leaving the underlying implementation
   * dangling.  Before an assignment, the behavior is thus undefined just
   * as for a basic double.
   */
  var_value() : vi_(nullptr) {}

  /**
   * Construct a variable from the specified floating point argument
   * by constructing a new `vari_value<value_type>`. This constructor is only
   * valid when `S` is convertible to this `vari_value`'s `value_type`.
   * @tparam S A type that is convertible to `value_type`.
   * @param x Value of the variable.
   */
  template <typename S, require_convertible_t<S&, value_type>* = nullptr>
  var_value(S x) : vi_(new vari_type(x, false)) {}  // NOLINT

  /**
   * Construct a variable from a pointer to a variable implementation.
   * @param vi A vari_value pointer.
   */
  var_value(vari_type* vi) : vi_(vi) {}  // NOLINT
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (E1: the copy constructor written out and always inlined, so a copy is never an out-of-line call; the implicit
  ////  moves it suppresses fall back to it, which copies the one pointer as they did)
  __attribute__((always_inline)) var_value(const var_value& other) : vi_(other.vi_) {}
#endif

  /**
   * Return a constant reference to the value of this variable.
   *
   * @return The value of this variable.
   */
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var that holds a row handle: its value read where its operation keeps it, the var left a handle)
  inline const auto& val() const noexcept {

        if constexpr (std::is_same<value_type, double>::value) {
              const std::uintptr_t raw = vi_.raw();
              if (__builtin_expect((raw & 1) != 0, 0)) {
                    const auto* const slots = ::nico::made_once_per_chain::this_thread_has_a_chain()
                        ? ::nico::auto_chunking::fast_kept_reads_of_this_chain()
                        : nullptr;
                    if (__builtin_expect(slots != nullptr, 1)) {
                          const auto& slot = slots[(raw >> 2) & 3];
                          const std::uintptr_t i = raw >> 24;
                          if (__builtin_expect((raw & 0xFFFFFFu) == slot.op_tag && i < slot.rows, 1)) {
                                return slot.kept_values[i];
                          }
                    }
                    return ::nico::auto_chunking::value_of_a_var_that_holds_a_handle(vi_);
              }
        }
        return vi_->val();

  }
#else
  inline const auto& val() const noexcept { return vi_->val(); }
#endif

  /**
   * Return a reference of the derivative of the root expression with
   * respect to this expression.  This method only works
   * after one of the `grad()` methods has been
   * called.
   *
   * @return Adjoint for this variable.
   */
  inline auto& adj() const noexcept { return vi_->adj(); }

  /**
   * Return a reference to the derivative of the root expression with
   * respect to this expression.  This method only works
   * after one of the `grad()` methods has been
   * called.
   *
   * @return Adjoint for this variable.
   */
  inline auto& adj() noexcept { return vi_->adj_; }

  /**
   * Compute the gradient of this (dependent) variable with respect to
   * the specified vector of (independent) variables, assigning the
   * specified vector to the gradient.
   *
   * The grad() function does <i>not</i> recover memory.  In Stan
   * 2.4 and earlier, this function did recover memory.
   *
   * @tparam CheckContainer Not set by user. The default value of value_type
   *  is used to require that grad is only available for scalar `var_value`
   *  types.
   * @param x Vector of independent variables.
   * @param g Gradient vector of partial derivatives of this
   * variable with respect to x.
   */
  inline void grad(std::vector<var_value<T>>& x, std::vector<value_type>& g) {
    stan::math::grad(vi_);
    g.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
      g[i] = x[i].vi_->adj_;
    }
  }

  /**
   * Compute the gradient of this (dependent) variable with respect
   * to all (independent) variables.
   *
   * @tparam CheckContainer Not set by user. The default value of value_type
   *  is used to require that grad is only available for scalar `var_value`
   *  types.
   * The grad() function does <i>not</i> recover memory.
   */
  void grad() { stan::math::grad(vi_); }

  // POINTER OVERRIDES

  /**
   * Return a reference to underlying implementation of this variable.
   *
   * If <code>x</code> is of type <code>var</code>, then applying
   * this operator, <code>*x</code>, has the same behavior as
   * <code>*(x.vi_)</code>.
   *
   * <i>Warning</i>:  The returned reference does not track changes to
   * this variable.
   *
   * @return variable
   */
  inline vari_type& operator*() { return *vi_; }

  /**
   * Return a pointer to the underlying implementation of this variable.
   *
   * If <code>x</code> is of type <code>var</code>, then applying
   * this operator, <code>x-&gt;</code>, behaves the same way as
   * <code>x.vi_-&gt;</code>.
   *
   * <i>Warning</i>: The returned result does not track changes to
   * this variable.
   */
  inline vari_type* operator->() { return vi_; }

  // COMPOUND ASSIGNMENT OPERATORS

  /**
   * The compound add/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a += b) behaves exactly the same way as (a = a + b),
   * creating an intermediate variable representing (a + b).
   *
   * @param b The variable to add to this variable.
   * @return The result of adding the specified variable to this variable.
   */
  inline var_value<T>& operator+=(const var_value<T>& b);

  /**
   * The compound add/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a += b) behaves exactly the same way as (a = a + b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to add to this variable.
   * @return The result of adding the specified variable to this variable.
   */
  inline var_value<T>& operator+=(T b);

  /**
   * The compound subtract/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a -= b) behaves exactly the same way as (a = a - b).
   * Note that the result is an assignable lvalue.
   *
   * @param b The variable to subtract from this variable.
   * @return The result of subtracting the specified variable from
   * this variable.
   */
  inline var_value<T>& operator-=(const var_value<T>& b);

  /**
   * The compound subtract/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a -= b) behaves exactly the same way as (a = a - b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to subtract from this variable.
   * @return The result of subtracting the specified variable from this
   * variable.
   */
  inline var_value<T>& operator-=(T b);

  /**
   * The compound multiply/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a *= b) behaves exactly the same way as (a = a * b).
   * Note that the result is an assignable lvalue.
   *
   * @param b The variable to multiply this variable by.
   * @return The result of multiplying this variable by the
   * specified variable.
   */
  inline var_value<T>& operator*=(const var_value<T>& b);

  /**
   * The compound multiply/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a *= b) behaves exactly the same way as (a = a * b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to multiply this variable by.
   * @return The result of multiplying this variable by the specified
   * variable.
   */
  inline var_value<T>& operator*=(T b);

  /**
   * The compound divide/assignment operator for variables (C++).  If this
   * variable is a and the argument is the variable b, then (a /= b)
   * behaves exactly the same way as (a = a / b).  Note that the
   * result is an assignable lvalue.
   *
   * @param b The variable to divide this variable by.
   * @return The result of dividing this variable by the
   * specified variable.
   */
  inline var_value<T>& operator/=(const var_value<T>& b);

  /**
   * The compound divide/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a /= b) behaves exactly the same way as (a = a / b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to divide this variable by.
   * @return The result of dividing this variable by the specified
   * variable.
   */
  inline var_value<T>& operator/=(T b);

  /**
   * Write the value of this autodiff variable and its adjoint to
   * the specified output stream.
   *
   * @param os Output stream to which to write.
   * @param v Variable to write.
   * @return Reference to the specified output stream.
   */
  friend std::ostream& operator<<(std::ostream& os, const var_value<T>& v) {
    if (v.vi_ == nullptr) {
      return os << "uninitialized";
    }
    return os << v.val();
  }
};

namespace internal {
template <typename T>
using require_matrix_var_value = require_t<bool_constant<
    (is_eigen<T>::value || is_kernel_expression_and_not_scalar<T>::value)
    && std::is_floating_point<value_type_t<T>>::value>>;
}

/**
 * Independent (input) and dependent (output) variables for gradients.
 *
 * This class acts as a smart pointer, with resources managed by
 * an arena-based memory manager scoped to a single gradient
 * calculation.
 *
 * A var is constructed with a type `T` and used like any
 * other scalar. Arithmetical functions like negation, addition,
 * and subtraction, as well as a range of mathematical functions
 * like exponentiation and powers are overridden to operate on
 * var values objects.
 * @tparam T An Floating point type.
 */
template <typename T>
class var_value<T, internal::require_matrix_var_value<T>> {
 public:
  using value_type = T;  // type in vari_value.
  using vari_type = std::conditional_t<is_plain_type<value_type>::value,
                                       vari_value<value_type>, vari_view<T>>;

  static constexpr int RowsAtCompileTime{vari_type::RowsAtCompileTime};
  static constexpr int ColsAtCompileTime{vari_type::ColsAtCompileTime};

  /**
   * Pointer to the implementation of this variable.
   *
   * This value should not be modified, but may be accessed in
   * <code>var</code> operators to construct `vari_value<T>`
   * instances.
   */
  vari_type* vi_;

  /**
   * Return `true` if this variable has been
   * declared, but not been defined.  Any attempt to use an
   * undefined variable's value or adjoint will result in a
   * segmentation fault.
   *
   * @return <code>true</code> if this variable does not yet have
   * a defined variable.
   */
  inline bool is_uninitialized() noexcept { return (vi_ == nullptr); }

  /**
   * Construct a variable for later assignment.
   *
   * This is implemented as a no-op, leaving the underlying implementation
   * dangling.  Before an assignment, the behavior is thus undefined just
   * as for a basic double.
   */
  var_value() : vi_(nullptr) {}

  /**
   * Construct a variable from the specified floating point argument
   * by constructing a new `vari_value<value_type>`. This constructor is only
   * valid when `S` is convertible to this `vari_value`'s `value_type`.
   * @tparam S A type that is convertible to `value_type`.
   * @param x Value of the variable.
   */
  template <typename S, require_assignable_t<value_type, S>* = nullptr>
  var_value(S&& x) : vi_(new vari_type(std::forward<S>(x), false)) {}  // NOLINT

  /**
   * Copy constructor for var_val when the vari_type from `other` is directly
   * assignable.
   * @tparam S type of the value in the `var_value` to assing
   * @param other the value to assign
   * @return this
   */
  template <typename S,
            require_assignable_t<vari_type,
                                 typename var_value<S>::vari_type>* = nullptr,
            require_all_plain_type_t<T, S>* = nullptr>
  var_value(const var_value<S>& other) : vi_(other.vi_) {}

  /**
   * Construct from a `var_value` with different inner `vari_type`
   * @tparam S An eigen type that is not the same as `T`, but can be assigned to
   * `vari_value<T>`.
   * @param other the value to assign
   * @note This constructor is for types such as
   * `vari_value<Matrix<double, -1, 1>>` and
   * `vari_value<Matrix<double, 1, -1>>`. As pointers those are not
   * assignable to one another, but their inner matrix types are. So the `var`
   * has to make a new `vari` and assign the inner matrices to that new `vari`.
   */
  template <typename S,
            require_not_assignable_t<
                vari_type, typename var_value<S>::vari_type>* = nullptr,
            require_constructible_t<vari_type, S>* = nullptr,
            require_all_plain_type_t<T, S>* = nullptr>
  var_value(const var_value<S>& other) : vi_(new vari_type(other.vi_->val_)) {
    reverse_pass_callback([this_vi = this->vi_, other_vi = other.vi_]() {
      other_vi->adj_ += this_vi->adj_;
    });
  }

  /**
   * Construct a `var_value` with a plain type
   *  from another `var_value` containing an expression.
   * @tparam S type of the value in the `var_value` to assing
   * @param other the value to assign
   * @return this
   */
  template <typename S, typename T_ = T,
            require_assignable_t<value_type, S>* = nullptr,
            require_not_plain_type_t<S>* = nullptr,
            require_plain_type_t<T_>* = nullptr>
  var_value(const var_value<S>& other) : vi_(new vari_type(other.vi_->val_)) {
    reverse_pass_callback(
        [this_vi = this->vi_, other_vi = other.vi_]() mutable {
          other_vi->adj_ += this_vi->adj_;
        });
  }

  /**
   * Construct a `var_value` with premade @ref arena_matrix types.
   *  The values and adjoint matrices passed here will be shallow copied.
   * @tparam S type of the value in the `var_value` to assing
   * @param val The value matrix to go into the vari
   * @param adj the adjoint matrix to go into the vari
   */
  template <typename S, typename T_ = T,
            require_assignable_t<value_type, S>* = nullptr,
            require_arena_matrix_t<S>* = nullptr>
  var_value(const S& val, const S& adj) : vi_(new vari_type(val, adj)) {}

  /**
   * Construct a variable from a pointer to a variable implementation.
   * @param vi A vari_value pointer.
   */
  var_value(vari_type* vi) : vi_(vi) {}  // NOLINT

  /**
   * Return a constant reference to the value of this variable.
   *
   * @return The value of this variable.
   */
  inline const auto& val() const noexcept { return vi_->val(); }
  inline auto& val_op() noexcept { return vi_->val_op(); }

  /**
   * Return a reference to the derivative of the root expression with
   * respect to this expression.  This method only works
   * after one of the `grad()` methods has been
   * called.
   *
   * @return Adjoint for this variable.
   */
  inline auto& adj() noexcept { return vi_->adj(); }
  inline auto& adj() const noexcept { return vi_->adj(); }
  inline auto& adj_op() noexcept { return vi_->adj(); }

  inline Eigen::Index rows() const noexcept { return vi_->rows(); }
  inline Eigen::Index cols() const noexcept { return vi_->cols(); }
  inline Eigen::Index size() const noexcept { return vi_->size(); }

  // POINTER OVERRIDES

  /**
   * Return a reference to underlying implementation of this variable.
   *
   * If <code>x</code> is of type <code>var</code>, then applying
   * this operator, <code>*x</code>, has the same behavior as
   * <code>*(x.vi_)</code>.
   *
   * <i>Warning</i>:  The returned reference does not track changes to
   * this variable.
   *
   * @return variable
   */
  inline vari_type& operator*() { return *vi_; }

  /**
   * Return a pointer to the underlying implementation of this variable.
   *
   * If <code>x</code> is of type <code>var</code>, then applying
   * this operator, <code>x-&gt;</code>, behaves the same way as
   * <code>x.vi_-&gt;</code>.
   *
   * <i>Warning</i>: The returned result does not track changes to
   * this variable.
   */
  inline vari_type* operator->() { return vi_; }

  // COMPOUND ASSIGNMENT OPERATORS

  /**
   * The compound add/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a += b) behaves exactly the same way as (a = a + b),
   * creating an intermediate variable representing (a + b).
   *
   * @param b The variable to add to this variable.
   * @return The result of adding the specified variable to this variable.
   */
  inline var_value<T>& operator+=(const var_value<T>& b);

  /**
   * The compound add/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a += b) behaves exactly the same way as (a = a + b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to add to this variable.
   * @return The result of adding the specified variable to this variable.
   */
  inline var_value<T>& operator+=(T b);

  /**
   * The compound subtract/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a -= b) behaves exactly the same way as (a = a - b).
   * Note that the result is an assignable lvalue.
   *
   * @param b The variable to subtract from this variable.
   * @return The result of subtracting the specified variable from
   * this variable.
   */
  template <typename S, require_st_var<S>* = nullptr>
  inline var_value<T>& operator-=(const S& b);

  /**
   * The compound subtract/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a -= b) behaves exactly the same way as (a = a - b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to subtract from this variable.
   * @return The result of subtracting the specified variable from this
   * variable.
   */
  template <typename S, require_st_arithmetic<S>* = nullptr>
  inline var_value<T>& operator-=(const S& b);

  /**
   * The compound multiply/assignment operator for variables (C++).
   *
   * If this variable is a and the argument is the variable b,
   * then (a *= b) behaves exactly the same way as (a = a * b).
   * Note that the result is an assignable lvalue.
   *
   * @param b The variable to multiply this variable by.
   * @return The result of multiplying this variable by the
   * specified variable.
   */
  inline var_value<T>& operator*=(const var_value<T>& b);

  /**
   * The compound multiply/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a *= b) behaves exactly the same way as (a = a * b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to multiply this variable by.
   * @return The result of multiplying this variable by the specified
   * variable.
   */
  inline var_value<T>& operator*=(T b);

  /**
   * The compound divide/assignment operator for variables (C++).  If this
   * variable is a and the argument is the variable b, then (a /= b)
   * behaves exactly the same way as (a = a / b).  Note that the
   * result is an assignable lvalue.
   *
   * @param b The variable to divide this variable by.
   * @return The result of dividing this variable by the
   * specified variable.
   */
  inline var_value<T>& operator/=(const var_value<T>& b);

  /**
   * The compound divide/assignment operator for scalars (C++).
   *
   * If this variable is a and the argument is the scalar b, then
   * (a /= b) behaves exactly the same way as (a = a / b).  Note
   * that the result is an assignable lvalue.
   *
   * @param b The scalar to divide this variable by.
   * @return The result of dividing this variable by the specified
   * variable.
   */
  inline var_value<T>& operator/=(T b);

  /**
   * A block view of the underlying Eigen matrices.
   * @param start_row Starting row of block.
   * @param start_col Starting columns of block.
   * @param num_rows Number of rows to return.
   * @param num_cols Number of columns to return.
   */
  inline auto block(Eigen::Index start_row, Eigen::Index start_col,
                    Eigen::Index num_rows, Eigen::Index num_cols) const {
    using vari_sub
        = decltype(vi_->block(start_row, start_col, num_rows, num_cols));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(
        new vari_sub(vi_->block(start_row, start_col, num_rows, num_cols)));
  }
  inline auto block(Eigen::Index start_row, Eigen::Index start_col,
                    Eigen::Index num_rows, Eigen::Index num_cols) {
    using vari_sub
        = decltype(vi_->block(start_row, start_col, num_rows, num_cols));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(
        new vari_sub(vi_->block(start_row, start_col, num_rows, num_cols)));
  }

  /**
   * View transpose of eigen matrix.
   */
  inline auto transpose() const {
    using vari_sub = decltype(vi_->transpose());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->transpose()));
  }
  inline auto transpose() {
    using vari_sub = decltype(vi_->transpose());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->transpose()));
  }

  /**
   * View of the head of Eigen vector types.
   * @param n Number of elements to return from top of vector.
   */
  inline auto head(Eigen::Index n) const {
    using vari_sub = decltype(vi_->head(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->head(n)));
  }
  inline auto head(Eigen::Index n) {
    using vari_sub = decltype(vi_->head(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->head(n)));
  }

  /**
   * View of the tail of the Eigen vector types.
   * @param n Number of elements to return from bottom of vector.
   */
  inline auto tail(Eigen::Index n) const {
    using vari_sub = decltype(vi_->tail(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->tail(n)));
  }
  inline auto tail(Eigen::Index n) {
    using vari_sub = decltype(vi_->tail(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->tail(n)));
  }

  /**
   * View block of N elements starting at position `i`
   * @param i Starting position of block.
   * @param n Number of elements in block
   */
  inline auto segment(Eigen::Index i, Eigen::Index n) const {
    using vari_sub = decltype(vi_->segment(i, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->segment(i, n)));
  }
  inline auto segment(Eigen::Index i, Eigen::Index n) {
    using vari_sub = decltype(vi_->segment(i, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->segment(i, n)));
  }

  /**
   * View row of eigen matrices.
   * @param i Row index to slice.
   */
  inline auto row(Eigen::Index i) const {
    using vari_sub = decltype(vi_->row(i));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->row(i)));
  }
  inline auto row(Eigen::Index i) {
    using vari_sub = decltype(vi_->row(i));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->row(i)));
  }

  /**
   * View column of eigen matrices
   * @param i Column index to slice
   */
  inline auto col(Eigen::Index i) const {
    using vari_sub = decltype(vi_->col(i));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->col(i)));
  }
  inline auto col(Eigen::Index i) {
    using vari_sub = decltype(vi_->col(i));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->col(i)));
  }

  /**
   * View diagonal of eigen matrices
   * @param i Column index to slice
   */
  inline auto diagonal() const {
    using vari_sub = decltype(vi_->diagonal());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->diagonal()));
  }
  inline auto diagonal() {
    using vari_sub = decltype(vi_->diagonal());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->diagonal()));
  }

  /**
   * View a `matrix_cl` as a column vector.
   */
  inline auto as_column_vector_or_scalar() const {
    using vari_sub = decltype(vi_->as_column_vector_or_scalar());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->as_column_vector_or_scalar()));
  }
  inline auto as_column_vector_or_scalar() {
    using vari_sub = decltype(vi_->as_column_vector_or_scalar());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->as_column_vector_or_scalar()));
  }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Element to access
   */
  inline auto coeff(Eigen::Index i) const {
    using vari_sub = decltype(vi_->coeff(i));
    vari_sub* vari_coeff = new vari_sub(vi_->coeff(i));
    reverse_pass_callback([this_vi = this->vi_, vari_coeff, i]() {
      this_vi->adj_.coeffRef(i) += vari_coeff->adj_;
    });
    return var_value<value_type_t<vari_sub>>(vari_coeff);
  }
  inline auto coeff(Eigen::Index i) {
    using vari_sub = decltype(vi_->coeff(i));
    vari_sub* vari_coeff = new vari_sub(vi_->coeff(i));
    reverse_pass_callback([this_vi = this->vi_, vari_coeff, i]() {
      this_vi->adj_.coeffRef(i) += vari_coeff->adj_;
    });
    return var_value<value_type_t<vari_sub>>(vari_coeff);
  }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Row to access
   * @param j Column to access
   */
  inline auto coeff(Eigen::Index i, Eigen::Index j) const {
    using vari_sub = decltype(vi_->coeff(i, j));
    vari_sub* vari_coeff = new vari_sub(vi_->coeff(i, j));
    reverse_pass_callback([this_vi = this->vi_, vari_coeff, i, j]() {
      this_vi->adj_.coeffRef(i, j) += vari_coeff->adj_;
    });
    return var_value<value_type_t<vari_sub>>(vari_coeff);
  }
  inline auto coeff(Eigen::Index i, Eigen::Index j) {
    using vari_sub = decltype(vi_->coeff(i, j));
    vari_sub* vari_coeff = new vari_sub(vi_->coeff(i, j));
    reverse_pass_callback([this_vi = this->vi_, vari_coeff, i, j]() {
      this_vi->adj_.coeffRef(i, j) += vari_coeff->adj_;
    });
    return var_value<value_type_t<vari_sub>>(vari_coeff);
  }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Element to access
   */
  inline auto operator()(Eigen::Index i) const { return this->coeff(i); }
  inline auto operator()(Eigen::Index i) { return this->coeff(i); }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Row to access
   * @param j Column to access
   */
  inline auto operator()(Eigen::Index i, Eigen::Index j) const {
    return this->coeff(i, j);
  }
  inline auto operator()(Eigen::Index i, Eigen::Index j) {
    return this->coeff(i, j);
  }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Element to access
   */
  inline auto coeffRef(Eigen::Index i) const { return this->coeff(i); }
  inline auto coeffRef(Eigen::Index i) { return this->coeff(i); }

  /**
   * View element of eigen matrices. This creates a new
   * vari_value<double> so unlike the other views this subset will not
   * have the same adjoints as the original matrix and must be propogated
   * back.
   * @param i Row to access
   * @param j Column to access
   */
  inline auto coeffRef(Eigen::Index i, Eigen::Index j) const {
    return this->coeff(i, j);
  }
  inline auto coeffRef(Eigen::Index i, Eigen::Index j) {
    return this->coeff(i, j);
  }

  /**
   * Return an expression that operates on the rows of the matrix `vari`
   */
  inline auto rowwise_reverse() const {
    using vari_sub = decltype(vi_->rowwise_reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->rowwise_reverse()));
  }
  inline auto rowwise_reverse() {
    using vari_sub = decltype(vi_->rowwise_reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->rowwise_reverse()));
  }

  /**
   * Return an expression that operates on the columns of the matrix `vari`
   */
  inline auto colwise_reverse() const {
    using vari_sub = decltype(vi_->colwise_reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->colwise_reverse()));
  }
  inline auto colwise_reverse() {
    using vari_sub = decltype(vi_->colwise_reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->colwise_reverse()));
  }

  /**
   * Return an expression an expression to reverse the order of the coefficients
   * inside of a `vari` matrix
   */
  inline auto reverse() const {
    using vari_sub = decltype(vi_->reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->reverse()));
  }
  inline auto reverse() {
    using vari_sub = decltype(vi_->reverse());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->reverse()));
  }

  /**
   * Return a block consisting of the top rows
   * @param n Number of rows
   */
  inline auto topRows(Eigen::Index n) const {
    using vari_sub = decltype(vi_->topRows(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->topRows(n)));
  }
  inline auto topRows(Eigen::Index n) {
    using vari_sub = decltype(vi_->topRows(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->topRows(n)));
  }

  /**
   * Return a block consisting of the bottom rows
   * @param n Number of rows
   */
  inline auto bottomRows(Eigen::Index n) const {
    using vari_sub = decltype(vi_->bottomRows(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->bottomRows(n)));
  }
  inline auto bottomRows(Eigen::Index n) {
    using vari_sub = decltype(vi_->bottomRows(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->bottomRows(n)));
  }

  /**
   * Return a block consisting of rows in the middle.
   * @param start_row Starting row index
   * @param n Number of rows
   */
  inline auto middleRows(Eigen::Index start_row, Eigen::Index n) const {
    using vari_sub = decltype(vi_->middleRows(start_row, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->middleRows(start_row, n)));
  }
  inline auto middleRows(Eigen::Index start_row, Eigen::Index n) {
    using vari_sub = decltype(vi_->middleRows(start_row, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->middleRows(start_row, n)));
  }

  /**
   * Return a block consisting of the left-most columns
   * @param n Number of columns
   */
  inline auto leftCols(Eigen::Index n) const {
    using vari_sub = decltype(vi_->leftCols(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->leftCols(n)));
  }
  inline auto leftCols(Eigen::Index n) {
    using vari_sub = decltype(vi_->leftCols(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->leftCols(n)));
  }

  /**
   * Return a block consisting of the right-most columns
   * @param n Number of columns
   */
  inline auto rightCols(Eigen::Index n) const {
    using vari_sub = decltype(vi_->rightCols(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->rightCols(n)));
  }
  inline auto rightCols(Eigen::Index n) {
    using vari_sub = decltype(vi_->rightCols(n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->rightCols(n)));
  }

  /**
   * Return a block consisting of columns in the middle.
   * @param start_col Starting column index
   * @param n Number of columns
   */
  inline auto middleCols(Eigen::Index start_col, Eigen::Index n) const {
    using vari_sub = decltype(vi_->middleCols(start_col, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->middleCols(start_col, n)));
  }
  inline auto middleCols(Eigen::Index start_col, Eigen::Index n) {
    using vari_sub = decltype(vi_->middleCols(start_col, n));
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->middleCols(start_col, n)));
  }

  /**
   * Return an Array.
   */
  inline auto array() const {
    using vari_sub = decltype(vi_->array());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->array()));
  }
  inline auto array() {
    using vari_sub = decltype(vi_->array());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->array()));
  }

  /**
   * Return an Matrix.
   */
  inline auto matrix() const {
    using vari_sub = decltype(vi_->matrix());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->matrix()));
  }
  inline auto matrix() {
    using vari_sub = decltype(vi_->matrix());
    using var_sub = var_value<value_type_t<vari_sub>>;
    return var_sub(new vari_sub(vi_->matrix()));
  }

  /**
   * Write the value of this autodiff variable and its adjoint to
   * the specified output stream.
   *
   * @param os Output stream to which to write.
   * @param v Variable to write.
   * @return Reference to the specified output stream.
   */
  friend std::ostream& operator<<(std::ostream& os, const var_value<T>& v) {
    if (v.vi_ == nullptr) {
      return os << "uninitialized";
    }
    return os << v.val();
  }

  /**
   * Returns number of rows. Only available if `T` is a matrix.
   * @return number of rows.
   */
  template <typename U = T,
            require_any_t<is_eigen<U>, is_matrix_cl<U>>* = nullptr>
  inline auto rows() const noexcept {
    return vi_->rows();
  }

  /**
   * Returns number of columns. Only available if `T` is a matrix.
   * @return number of columns.
   */
  template <typename U = T,
            require_any_t<is_eigen<U>, is_matrix_cl<U>>* = nullptr>
  inline auto cols() const noexcept {
    return vi_->cols();
  }

  /**
   * Assignment of another plain var value, when this also contains a plain
   * type.
   * @tparam S type of the value in the `var_value` to assing
   * @param other the value to assign
   * @return this
   */
  template <typename S, require_assignable_t<value_type, S>* = nullptr,
            require_all_plain_type_t<T, S>* = nullptr,
            require_same_t<plain_type_t<T>, plain_type_t<S>>* = nullptr>
  inline var_value<T>& operator=(const var_value<S>& other) {
    vi_ = other.vi_;
    return *this;
  }

  /**
   * Assignment of one plain type to another when one sides compile time columns
   * differ from the other.
   * @tparam S A type inheriting from `Eigen::DenseBase` that has a differing
   *  number of compile time rows or columns, but is assignable to
   *  `this`'s underlying Eigen type.
   * @param other the value to assign
   * @return this
   */
  template <typename S, typename T_ = T,
            require_assignable_t<value_type, S>* = nullptr,
            require_all_plain_type_t<T_, S>* = nullptr,
            require_not_same_t<plain_type_t<T_>, plain_type_t<S>>* = nullptr>
  inline var_value<T>& operator=(const var_value<S>& other) {
    static_assert(
        EIGEN_PREDICATE_SAME_MATRIX_SIZE(T, S),
        "You mixed matrices of different sizes that are not assignable.");
    vi_ = new vari_type(other.vi_);
    return *this;
  }

  /**
   * Assignment of another var value, when the `this` does not
   * contain a plain type.
   * @tparam S type of the value in the `var_value` to assign
   * @param other the value to assign
   * @return this
   */
  template <typename S, typename T_ = T,
            require_assignable_t<value_type, S>* = nullptr,
            require_not_plain_type_t<S>* = nullptr,
            require_plain_type_t<T_>* = nullptr>
  inline var_value<T>& operator=(const var_value<S>& other) {
    // If vi_ is nullptr then the var needs initialized via copy constructor
    if (!(this->vi_)) {
      *this = var_value<T>(other);
      return *this;
    }
    arena_t<plain_type_t<T>> prev_val(vi_->val_.rows(), vi_->val_.cols());
    prev_val.deep_copy(vi_->val_);
    vi_->val_.deep_copy(other.val());
    // no need to change any adjoints - these are just zeros before the reverse
    // pass

    reverse_pass_callback(
        [this_vi = this->vi_, other_vi = other.vi_, prev_val]() mutable {
          this_vi->val_.deep_copy(prev_val);

          // we have no way of detecting aliasing between this->vi_->adj_ and
          // other.vi_->adj_, so we must copy adjoint before reseting to zero

          // we can reuse prev_val instead of allocating a new matrix
          prev_val.deep_copy(this_vi->adj_);
          this_vi->adj_.setZero();
          other_vi->adj_ += prev_val;
        });
    return *this;
  }
  /**
   * Assignment of another var value, when either both `this` or other does not
   * contain a plain type.
   * @note Here we do not need to use `deep_copy` as the `var_value`'s
   * inner `vari_type` holds a view which will call the assignment operator
   *  that does not perform a placement new.
   * @tparam S type of the value in the `var_value` to assign
   * @param other the value to assign
   * @return this
   */
  template <typename S, typename T_ = T,
            require_assignable_t<value_type, S>* = nullptr,
            require_not_plain_type_t<T_>* = nullptr>
  inline var_value<T>& operator=(const var_value<S>& other) {
    // If vi_ is nullptr then the var needs initialized via copy constructor
    if (!(this->vi_)) {
      []() STAN_COLD_PATH {
        throw std::domain_error(
            "var_value<matrix>::operator=(var_value<expression>):"
            " Internal Bug! Please report this with an example"
            " of your model to the Stan math github repository.");
      }();
    }
    arena_t<plain_type_t<T>> prev_val = vi_->val_;
    vi_->val_ = other.val();
    // no need to change any adjoints - these are just zeros before the reverse
    // pass

    reverse_pass_callback(
        [this_vi = this->vi_, other_vi = other.vi_, prev_val]() mutable {
          this_vi->val_ = prev_val;

          // we have no way of detecting aliasing between this->vi_->adj_ and
          // other.vi_->adj_, so we must copy adjoint before reseting to zero

          // we can reuse prev_val instead of allocating a new matrix
          prev_val = this_vi->adj_;
          this_vi->adj_.setZero();
          other_vi->adj_ += prev_val;
        });
    return *this;
  }

  /**
   * No-op to match with Eigen methods which call eval
   */
  template <typename T_ = T, require_plain_type_t<T_>* = nullptr>
  inline auto& eval() noexcept {
    return *this;
  }
  template <typename T_ = T, require_plain_type_t<T_>* = nullptr>
  inline const auto& eval() const noexcept {
    return *this;
  }

  /**
   * For non-plain types evaluate to the plain type
   */
  template <typename T_ = T, require_not_plain_type_t<T_>* = nullptr>
  inline auto eval() {
    return var_value<plain_type_t<T>>(*this);
  }
  template <typename T_ = T, require_not_plain_type_t<T_>* = nullptr>
  inline auto eval() const {
    return var_value<plain_type_t<T>>(*this);
  }

  /**
   * Copy assignment operator delegates to general assignment operator
   * @param other the value to assign
   * @return this
   */
  inline var_value<T>& operator=(const var_value<T>& other) {
    return operator=<T>(other);
  }
};

// For backwards compatability the default value is double
using var = var_value<double>;

}  // namespace math

/**
 * Template specialization defining the scalar type of
 * values stored in var_value.
 *
 * @tparam T type to check.
 * @ingroup type_trait
 */
template <typename T>
struct scalar_type<T, std::enable_if_t<is_var<T>::value>> {
  using type
      = math::var_value<scalar_type_t<typename std::decay_t<T>::value_type>>;
};

}  // namespace stan
#endif
