#ifndef STAN_MATH_MEMORY_STACK_ALLOC_HPP
#define STAN_MATH_MEMORY_STACK_ALLOC_HPP

// TODO(Bob): <cstddef> replaces this ifdef in C++11, until then this
//            is best we can do to get safe pointer casts to uints.
#include <stdint.h>
#include <stan/math/prim/meta.hpp>
#include <cstdlib>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
namespace nico {
namespace auto_chunking {
//// (cut NW1: the place of the numbers of the evaluation now, and whether p was carved from them after a place kept;
////  defined in operations_piece_00.hpp beside place_of_the_store_of_the_evaluation, read by c09_save and
////  c09_in_window below, so a node carved from those numbers in a window is the window's, as the arena's are)
//// (cut BS2 b: each with the big requests' cursor too)
inline void the_place_of_the_numbers_now(long& evaluation, int& current, long& used, int& big_current);
inline bool lies_in_the_numbers_since(const long evaluation,
                                      const int current,
                                      const long used,
                                      const int big_current,
                                      const void* p);
//// (cut NW1 d: the bytes carved from the numbers of the evaluation since a place kept, counted by c09_bytes_since
////  with the arena's, so a window's budget sees the nodes the store holds for it)
inline std::size_t bytes_of_the_numbers_since(const long evaluation,
                                              const int current,
                                              const long used,
                                              const int big_current);
}  // namespace auto_chunking
}  // namespace nico
#endif

namespace stan {
namespace math {

/**
 * Return <code>true</code> if the specified pointer is aligned
 * on the number of bytes.
 *
 * This doesn't really make sense other than for powers of 2.
 *
 * @param ptr Pointer to test.
 * @param bytes_aligned Number of bytes of alignment required.
 * @return <code>true</code> if pointer is aligned.
 * @tparam Type of object to which pointer points.
 */
template <typename T>
bool is_aligned(T* ptr, unsigned int bytes_aligned) {
  return (reinterpret_cast<uintptr_t>(ptr) % bytes_aligned) == 0U;
}

namespace internal {
const size_t DEFAULT_INITIAL_NBYTES = 1 << 16;  // 64KB

// FIXME: enforce alignment
// big fun to inline, but only called twice
inline char* eight_byte_aligned_malloc(size_t size) {
  char* ptr = static_cast<char*>(malloc(size));
  if (!ptr) {
    return ptr;  // malloc failed to alloc
  }
  if (!is_aligned(ptr, 8U)) {
    std::stringstream s;
    s << "invalid alignment to 8 bytes, ptr="
      << reinterpret_cast<uintptr_t>(ptr) << std::endl;
    throw std::runtime_error(s.str());
  }
  return ptr;
}
}  // namespace internal

/**
 * An instance of this class provides a memory pool through
 * which blocks of raw memory may be allocated and then collected
 * simultaneously.
 *
 * This class is useful in settings where large numbers of small
 * objects are allocated and then collected all at once.  This may
 * include objects whose destructors have no effect.
 *
 * Memory is allocated on a stack of blocks.  Each block allocated
 * is twice as large as the previous one.  The memory may be
 * recovered, with the blocks being reused, or all blocks may be
 * freed, resetting the stack of blocks to its original state.
 *
 * Alignment up to 8 byte boundaries guaranteed for the first malloc,
 * and after that it's up to the caller.  On 64-bit architectures,
 * all struct values should be padded to 8-byte boundaries if they
 * contain an 8-byte member or a virtual function.
 */
class stack_alloc {
 private:
  std::vector<char*> blocks_;  // storage for blocks,
                               // may be bigger than cur_block_
  std::vector<size_t> sizes_;  // could store initial & shift for others
  size_t cur_block_;           // index into blocks_ for next alloc
  char* cur_block_end_;        // ptr to cur_block_ptr_ + sizes_[cur_block_]
  char* next_loc_;             // ptr to next available spot in cur
                               // block
  // next three for keeping track of nested allocations on top of stack:
  std::vector<size_t> nested_cur_blocks_;
  std::vector<char*> nested_next_locs_;
  std::vector<char*> nested_cur_block_ends_;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut BS1: the block the arena last moved away from and the end of the bytes it used there, so the bytes since a
  ////  checkpoint in that block count only what was used, never the tail a request did not fit into)
  size_t c09_switch_from_block_ = static_cast<size_t>(-1);
  char* c09_switch_used_end_ = nullptr;
#endif

  /**
   * Moves us to the next block of memory, allocating that block
   * if necessary, and allocates len bytes of memory within that
   * block.
   *
   * @param len Number of bytes to allocate.
   * @return A pointer to the allocated memory.
   */
  //// (cut K2: out of line and cold, so alloc, inlined at every request, is the bump alone, and an operator new
  ////  that calls it keeps no frame and no stack-protector canary of this block switch)
  __attribute__((noinline, cold)) char* move_to_next_block(size_t len) {
    char* result;
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (cut BS1: alloc has moved next_loc_ past the request that did not fit, len here with its pad, so the bytes used in
    ////  the block left end len before it)
    c09_switch_from_block_ = cur_block_;
    c09_switch_used_end_ = next_loc_ - len;
#endif
    ++cur_block_;
    // Find the next block (if any) containing at least len bytes.
    while ((cur_block_ < blocks_.size()) && (sizes_[cur_block_] < len)) {
      ++cur_block_;
    }
    // Allocate a new block if necessary.
    if (unlikely(cur_block_ >= blocks_.size())) {
      // New block should be max(2*size of last block, len) bytes.
      size_t newsize = sizes_.back() * 2;
      if (newsize < len) {
        newsize = len;
      }
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (the container rule: Stan's arena grows only before the seal. A new block taken whilst an evaluation runs
      ////  after the workspace is sealed, inside a chunk or outside one, is storage made during sampling outside the
      ////  workspace made once, so the run stops, naming it, as any other request does; a block is far more than
      ////  min(50, chunk_size) elements)
      ::nico::auto_chunking::check_a_request_for_rule_0((newsize + 7) / 8, "a new block of Stan's arena", false);
#endif
      blocks_.push_back(internal::eight_byte_aligned_malloc(newsize));
      if (!blocks_.back()) {
        throw std::bad_alloc();
      }
      sizes_.push_back(newsize);
    }
    result = blocks_[cur_block_];
    // Get the object's state back in order.
    next_loc_ = result + len;
    cur_block_end_ = result + sizes_[cur_block_];
    return result;
  }

 public:
#ifdef __linux__
  // Discard complete interior pages; malloc metadata and boundary
  // pages remain intact. Call only for unused, still-allocated storage.
  static size_t nicostan_discard_pages(void* pointer, size_t bytes) {
    if (pointer == nullptr || bytes == 0) return 0;
    const long page_value = sysconf(_SC_PAGESIZE);
    if (page_value <= 0) throw std::runtime_error("Page size unavailable");
    const uintptr_t page = static_cast<uintptr_t>(page_value);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    const uintptr_t end = begin + bytes;
    if (end < begin) throw std::runtime_error("Discard range overflow");
    const uintptr_t first = begin + ((page - (begin % page)) % page);
    const uintptr_t last = end - (end % page);
    if (first >= last) return 0;
    if (madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED) != 0)
      throw std::runtime_error("MADV_DONTNEED failed");
    return last - first;
  }

  size_t nicostan_discard_unused_pages() {
    if (!nested_cur_blocks_.empty() || !nested_next_locs_.empty()
        || !nested_cur_block_ends_.empty() || cur_block_ != 0
        || next_loc_ != blocks_[0])
      throw std::runtime_error("Cannot discard a live Stan arena");
    size_t bytes = 0;
    for (size_t i = 0; i < blocks_.size(); ++i)
      bytes += nicostan_discard_pages(blocks_[i], sizes_[i]);
    return bytes;
  }
#endif
  /**
   * Construct a resizable stack allocator initially holding the
   * specified number of bytes.
   *
   * @param initial_nbytes Initial number of bytes for the
   * allocator.  Defaults to <code>(1 << 16) = 64KB</code> initial bytes.
   * @throws std::runtime_error if the underlying malloc is not 8-byte
   * aligned.
   */
  explicit stack_alloc(size_t initial_nbytes = internal::DEFAULT_INITIAL_NBYTES)
      : blocks_(1, internal::eight_byte_aligned_malloc(initial_nbytes)),
        sizes_(1, initial_nbytes),
        cur_block_(0),
        cur_block_end_(blocks_[0] + initial_nbytes),
        next_loc_(blocks_[0]) {
    if (!blocks_[0]) {
      throw std::bad_alloc();  // no msg allowed in bad_alloc ctor
    }
  }

  /**
   * Destroy this memory allocator.
   *
   * This is implemented as a no-op as there is no destruction
   * required.
   */
  ~stack_alloc() {
    // free ALL blocks
    for (auto& block : blocks_) {
      if (block) {
        free(block);
      }
    }
  }

  /**
   * Return a newly allocated block of memory of the appropriate
   * size managed by the stack allocator.
   *
   * The allocated pointer will be 8-byte aligned. If the number
   * of bytes requested is not a multiple of 8, the reserved space
   * will be padded up to the next multiple of 8.
   *
   * This function may call C++'s <code>malloc()</code> function,
   * with any exceptions percolated through this function.
   *
   * @param len Number of bytes to allocate.
   * @return A pointer to the allocated memory.
   */
  //// (cut K1: inlined at every request; only the block switch below is a call)
  __attribute__((always_inline)) inline void* alloc(size_t len) {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (the container rule in the running program: a request of min(50, chunk_size) elements or more during
    ////  sampling, outside a chunk, stops the run; inside a chunk a request within the arena's existing blocks, the
    ////  chunk's workspace, is allowed (true), and a new block is checked in move_to_next_block; defined in
    ////  storage_of_a_vector_of_var.hpp, the first header of every auto-chunking build)
    ::nico::auto_chunking::check_a_request_for_rule_0((len + 7) / 8, "a request to Stan's arena", true);
#endif
    size_t pad = len % 8 == 0 ? 0 : 8 - len % 8;

    // Typically, just return and increment the next location.
    char* result = next_loc_;
    next_loc_ += len + pad;
    // Occasionally, we have to switch blocks.
    if (unlikely(next_loc_ >= cur_block_end_)) {
#ifdef NICOSTAN_AUTO_CHUNKING
      result = move_to_next_block(len + pad);
#else
      result = move_to_next_block(len);
#endif
    }
    return reinterpret_cast<void*>(result);
  }

  /**
   * Allocate an array on the arena of the specified size to hold
   * values of the specified template parameter type.
   *
   * @tparam T type of entries in allocated array.
   * @param[in] n size of array to allocate.
   * @return new array allocated on the arena.
   */
  template <typename T>
  inline T* alloc_array(size_t n) {
    return static_cast<T*>(alloc(n * sizeof(T)));
  }

  /**
   * Recover all the memory used by the stack allocator.  The stack
   * of memory blocks allocated so far will be available for further
   * allocations.  To free memory back to the system, use the
   * function free_all().
   */
  inline void recover_all() {
    cur_block_ = 0;
    next_loc_ = blocks_[0];
    cur_block_end_ = next_loc_ + sizes_[0];
  }

  /**
   * Store current positions before doing nested operation so can
   * recover back to start.
   */
  inline void start_nested() {
    nested_cur_blocks_.push_back(cur_block_);
    nested_next_locs_.push_back(next_loc_);
    nested_cur_block_ends_.push_back(cur_block_end_);
  }

  /**
   * recover memory back to the last start_nested call.
   */
  inline void recover_nested() {
    if (unlikely(nested_cur_blocks_.empty())) {
      recover_all();
    }

    cur_block_ = nested_cur_blocks_.back();
    nested_cur_blocks_.pop_back();

    next_loc_ = nested_next_locs_.back();
    nested_next_locs_.pop_back();

    cur_block_end_ = nested_cur_block_ends_.back();
    nested_cur_block_ends_.pop_back();
  }

  /**
   * Free all memory used by the stack allocator other than the
   * initial block allocation back to the system.  Note:  the
   * destructor will free all memory.
   */
  inline void free_all() {
    // frees all BUT the first (index 0) block
    for (size_t i = 1; i < blocks_.size(); ++i) {
      if (blocks_[i]) {
        free(blocks_[i]);
      }
    }
    sizes_.resize(1);
    blocks_.resize(1);
    recover_all();
  }

  /**
   * Return number of bytes allocated to this instance by the heap.
   * This is not the same as the number of bytes allocated through
   * calls to memalloc_.  The latter number is not calculatable
   * because space is wasted at the end of blocks if the next
   * alloc request doesn't fit.  (Perhaps we could trim down to
   * what is actually used?)
   *
   * @return number of bytes allocated to this instance
   */
  inline size_t bytes_allocated() const {
    size_t sum = 0;
    for (size_t i = 0; i <= cur_block_; ++i) {
      sum += sizes_[i];
    }
    return sum;
  }

  /**
   * Indicates whether the memory in the pointer
   * is in the stack.
   *
   * @param[in] ptr memory location
   * @return true if the pointer is in the stack,
   *    false otherwise.
   */
  inline bool in_stack(const void* ptr) const {
    for (size_t i = 0; i < cur_block_; ++i) {
      if (ptr >= blocks_[i] && ptr < blocks_[i] + sizes_[i]) {
        return true;
      }
    }
    if (ptr >= blocks_[cur_block_] && ptr < next_loc_) {
      return true;
    }
    return false;
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  //// -------------------------------------------------------------------------------------
  //// Per-chunk tape and arena checkpoint helpers
  struct c09_checkpoint {
    std::size_t cur_block;
    char* next_loc;
    char* cur_block_end;
    //// (cut NW1: the numbers of the evaluation's place at the save; evaluation -1 is none, so a mark made by hand
    ////  or zeroed keeps the arena's answer alone)
    long numbers_evaluation = -1;
    int numbers_current = 0;
    long numbers_used = 0;
    //// (cut BS2 b: the big requests' cursor of the numbers of the evaluation)
    int numbers_big_current = 0;
  };
  __attribute__((always_inline)) inline void c09_arena_save_into(c09_checkpoint& cp) const noexcept {
    cp.cur_block = cur_block_;
    cp.next_loc = next_loc_;
    cp.cur_block_end = cur_block_end_;
  }
  inline c09_checkpoint c09_save() const noexcept {
    c09_checkpoint cp;
    c09_arena_save_into(cp);
    ::nico::auto_chunking::the_place_of_the_numbers_now(cp.numbers_evaluation, cp.numbers_current, cp.numbers_used,
                                                        cp.numbers_big_current);
    return cp;
  }
  inline void c09_restore(
      const c09_checkpoint& cp) noexcept {
    cur_block_ = cp.cur_block;
    next_loc_ = cp.next_loc;
    cur_block_end_ = cp.cur_block_end;
  }
  //// (cut NW1 e: a window's bytes for its budget, the arena's and the numbers of the evaluation carved since the
  ////  mark; the arena's alone, c09_arena_bytes_since below, wherever the arena's own layout is measured)
  __attribute__((always_inline)) inline std::size_t c09_bytes_since(
      const c09_checkpoint& cp) const noexcept {
    return c09_arena_bytes_since(cp)
           + ::nico::auto_chunking::bytes_of_the_numbers_since(cp.numbers_evaluation, cp.numbers_current,
                                                               cp.numbers_used, cp.numbers_big_current);
  }
  __attribute__((always_inline)) inline std::size_t c09_arena_bytes_since(
      const c09_checkpoint& cp) const noexcept {
    if (cur_block_ == cp.cur_block) {
      if (next_loc_ >= cp.next_loc) {
        return static_cast<std::size_t>(next_loc_ - cp.next_loc);
      }
      return 0;
    }
    if (cur_block_ < cp.cur_block || cp.cur_block >= blocks_.size()) {
      return 0;
    }
    //// (cut M1: the sum over the blocks the arena crossed, out of line and cold, so its wide loop puts no aligned
    ////  stack slot into every caller that inlines this test, where the same block is the case of every element)
    ////  (captureless, its captures given as arguments: no closure object, so no address-taken local and no canary)
    return [](const stack_alloc* const self, const c09_checkpoint& c) __attribute__((noinline, cold)) -> std::size_t {
      //// (cut BS1: the checkpoint block's share ends where its bytes were last used, when it is the block the arena last
      ////  moved away from; a request that did not fit leaves the rest of it unused, so it is not counted)
      const char* const end_of_the_first = (c.cur_block == self->c09_switch_from_block_
                                            && self->c09_switch_used_end_ >= c.next_loc)
                                               ? self->c09_switch_used_end_
                                               : self->blocks_[c.cur_block] + self->sizes_[c.cur_block];
      std::size_t total = static_cast<std::size_t>(end_of_the_first - c.next_loc);
      for (std::size_t blk = c.cur_block + 1; blk < self->cur_block_; blk++) {
        total += self->sizes_[blk];
      }
      total += static_cast<std::size_t>(self->next_loc_ - self->blocks_[self->cur_block_]);
      return total;
    }(this, cp);
  }
  __attribute__((always_inline)) inline bool c09_above_cur_top(const void* const ptr) const noexcept {
    const char* const p = static_cast<const char*>(ptr);
    return p >= next_loc_ && p < cur_block_end_;
  }
  __attribute__((always_inline)) inline bool c09_arena_in_window(const c09_checkpoint& cp,
                                                                 const void* ptr) const noexcept {
    if (ptr == nullptr) {
      return false;
    }
    const char* const p = static_cast<const char*>(ptr);
    if (cur_block_ == cp.cur_block) {
      return p >= cp.next_loc && p < next_loc_;
    }
    if (cur_block_ < cp.cur_block || cp.cur_block >= blocks_.size()) {
      return false;
    }
    if (p >= blocks_[cur_block_] && p < next_loc_) {
      return true;
    }
    return [](const stack_alloc* const self, const c09_checkpoint& c, const char* const q)
               __attribute__((noinline, cold)) -> bool {
      if (q >= c.next_loc && q < self->blocks_[c.cur_block] + self->sizes_[c.cur_block]) {
        return true;
      }
      for (std::size_t blk = c.cur_block + 1; blk < self->cur_block_; blk++) {
        if (q >= self->blocks_[blk] && q < self->blocks_[blk] + self->sizes_[blk]) {
          return true;
        }
      }
      return false;
    }(this, cp, p);
  }
  inline bool c09_in_window(const c09_checkpoint& cp,
                            const void* ptr) const noexcept {
    if (ptr == nullptr) {
      return false;
    }
    if (c09_arena_in_window(cp, ptr)) {
      return true;
    }
    //// (cut NW1: where the arena says no, the numbers of the evaluation carved since the place kept)
    return ::nico::auto_chunking::lies_in_the_numbers_since(cp.numbers_evaluation, cp.numbers_current,
                                                            cp.numbers_used, cp.numbers_big_current, ptr);
  }
#endif
};

}  // namespace math
}  // namespace stan
#endif
