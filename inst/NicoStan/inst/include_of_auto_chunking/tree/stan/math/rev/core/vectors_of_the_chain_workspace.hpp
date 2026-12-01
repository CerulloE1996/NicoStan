#ifndef STAN_MATH_REV_CORE_VECTORS_OF_THE_CHAIN_WORKSPACE_HPP
#define STAN_MATH_REV_CORE_VECTORS_OF_THE_CHAIN_WORKSPACE_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/math/rev/core/arena_allocator.hpp>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <malloc.h>
#include <new>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

namespace nico {
namespace made_once_per_chain {

//// -------------------------------------------------------------------------------------
//// The kinds of object of NicoStan's gradient calls, each made once in the chain's workspace: the parameters as the
//// chain's own vector, the nuisance block of the call, and the record of a chunk-local leapfrog step
struct the_parameters_of_the_gradient_of_the_chain {};
struct the_nuisance_block_of_the_gradient_call_of_the_chain {};
struct the_chunk_local_leapfrog_step_of_the_chain {};

template <typename Scalar,
          int Rows,
          int Cols>
struct matrix_of_the_workspace;

//// -------------------------------------------------------------------------------------
//// The chain's vector of kind (T, Tag): made once in the chain's workspace, sized at the chain's first call, and the
//// same vector at every later call. A vector of numbers takes its numbers from the one workspace and only ever grows
//// (a smaller size reuses its block; a larger one after the seal is take()'s error naming it); a vector of vars is
//// sized again only when the size asked for changes, which after the seal is an error naming it
template <typename T,
          typename Tag>
inline std::conditional_t<std::is_same<T, double>::value,
                          matrix_of_the_workspace<double, -1, 1>,
                          Eigen::Matrix<T, -1, 1>>& vector_of_the_chain(const Eigen::Index size) {

      if constexpr (std::is_same<T, double>::value) {
            matrix_of_the_workspace<double, -1, 1>& numbers = object_made_once<matrix_of_the_workspace<double, -1, 1>, Tag>();
            //// (named by its kind, so the report and take()'s error say which vector of the chain asked)
            numbers.name_of_the_store = typeid(Tag).name();
            numbers.resize(size);
            return numbers;
      } else {
      Eigen::Matrix<T, -1, 1>& vector = object_made_once<Eigen::Matrix<T, -1, 1>, Tag>();
      if (__builtin_expect(vector.size() != size, 0)) {
            //// (sized by the sizing gradients before the seal; a new size after it is an error naming it)
            if (state_of_this_chain().is_sealed) {
                  const std::string message = "auto-chunking: the chain's vector of the gradient call asked for "
                                              + std::to_string(size)
                                              + " elements during sampling, outside the workspace of the chain made"
                                              + " once before sampling (sealed at "
                                              + std::to_string(vector.size())
                                              + ")";
                  std::fprintf(
                      stderr,
                      "%s\n",
                      message.c_str());
                  throw std::runtime_error(message);
            }
            vector.resize(size);
      }
      return vector;
      }

}

//// -------------------------------------------------------------------------------------
//// How many chains of the process are sealed now: while any is, every thread is sampling or waiting to
inline std::atomic<long>& chains_sealed_in_the_process() {

      static std::atomic<long> sealed(0);
      return sealed;

}

//// -------------------------------------------------------------------------------------
//// Sealed once the filling gradients have made every store, before the first iteration of sampling
inline void seal() {

      state_of_a_chain& chain = state_of_this_chain();
      if (!chain.is_sealed) {
            chain.is_sealed = true;
            chains_sealed_in_the_process().fetch_add(
                1,
                std::memory_order_acq_rel);
      }

}

//// -------------------------------------------------------------------------------------
//// The one workspace of the chain (its places are in state_of_a_chain): allocated once per sampling call, after the
//// sizing evaluations, twice the bytes they asked for; everything the engine kept from them is freed first, so the
//// evaluations that follow carve every store from it
inline void allocate() {

      state_of_a_chain& chain = state_of_this_chain();
      if (chain.is_allocated) {
            return;
      }
      const std::size_t asked_by_take = chain.bytes_asked_before_it_was_allocated;
      chain.counting_blocks_freed_by_reset = true;
      chain.bytes_freed_by_reset = 0;
      chain.reset();
      chain.counting_blocks_freed_by_reset = false;
      const std::size_t asked = asked_by_take + chain.bytes_freed_by_reset;
      const std::size_t page = 4096;
      const std::size_t max_headroom = std::size_t{32} << 20;
      const std::size_t headroom = asked < max_headroom ? asked : max_headroom;
      const std::size_t target = asked + headroom;
      const std::size_t bytes = ((target > page ? target : page) + page - 1) / page * page;
      //// (one page more than take() carves: the record of the workspace if it is ever given up, recover_memory below)
      chain.workspace = static_cast<char*>(std::aligned_alloc(
          page,
          bytes + page));
      if (chain.workspace == nullptr) {
            throw std::bad_alloc();
      }
      chain.allocated_bytes = bytes;
      chain.used_bytes = 0;
      chain.bytes_asked_before_it_was_allocated = 0;
      chain.bytes_freed_by_reset = 0;
      chain.is_allocated = true;
      chain.is_sealed = false;

}

//// -------------------------------------------------------------------------------------
//// The bytes a store of the engine asks for: the heap, counted, before the workspace is allocated; carved from it
//// after; an error naming the store once the workspace is sealed (before the first iteration of sampling) or full
inline void* take(const std::size_t alignment,
                  const std::size_t bytes,
                  const char* const name_of_the_store) {

      const std::size_t rounded = bytes == 0 ? alignment : (bytes + alignment - 1) / alignment * alignment;
      //// (a thread with no tape has no chain, so no workspace: its blocks are made before any gradient; once any
      ////  chain of the process is sealed, such a request is during sampling and is an error naming the store)
      if (!this_thread_has_a_chain()) {
            if (chains_sealed_in_the_process().load(std::memory_order_acquire) > 0) {
                  const std::string message = std::string("auto-chunking: ")
                                              + name_of_the_store
                                              + " asked for "
                                              + std::to_string(bytes)
                                              + " bytes during sampling on a thread with no chain, outside every"
                                              + " workspace made once before sampling";
                  std::fprintf(
                      stderr,
                      "%s\n",
                      message.c_str());
                  throw std::runtime_error(message);
            }
            void* const memory = std::aligned_alloc(
                alignment,
                rounded);
            if (memory == nullptr) {
                  throw std::bad_alloc();
            }
            return memory;
      }
      state_of_a_chain& chain = state_of_this_chain();
      if (!chain.is_allocated && !chain.is_sealed) {
            void* const memory = std::aligned_alloc(
                alignment,
                rounded);
            if (memory == nullptr) {
                  throw std::bad_alloc();
            }
            chain.bytes_asked_before_it_was_allocated += rounded + alignment;
            return memory;
      }
      const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(chain.workspace);
      const std::uintptr_t start = (base + chain.used_bytes + alignment - 1) / alignment * alignment;
      const std::size_t used = static_cast<std::size_t>(start - base) + rounded;
      if (chain.is_sealed || used > chain.allocated_bytes) {
            const std::string message = std::string("auto-chunking: ")
                                        + name_of_the_store
                                        + " asked for "
                                        + std::to_string(bytes)
                                        + " bytes during sampling, outside the workspace of the chain made once"
                                        + " before sampling ("
                                        + (chain.is_sealed ? "sealed, " : "full, ")
                                        + std::to_string(chain.used_bytes)
                                        + " of "
                                        + std::to_string(chain.allocated_bytes)
                                        + " bytes used)";
            std::fprintf(
                stderr,
                "%s\n",
                message.c_str());
            throw std::runtime_error(message);
      }
      chain.used_bytes = used;
      return reinterpret_cast<void*>(start);

}

//// -------------------------------------------------------------------------------------
//// A block a store gives back: nothing when it was carved from the workspace (given back with it), freed when it
//// came from the heap
inline void release(void* const p) {

      if (p == nullptr) {
            return;
      }
      if (!this_thread_has_a_chain()) {
            std::free(p);
            return;
      }
      const state_of_a_chain& chain = state_of_this_chain();
      const char* const c = static_cast<const char*>(p);
      if (chain.is_allocated && c >= chain.workspace && c < chain.workspace + chain.allocated_bytes) {
            return;
      }
      std::free(p);

}

//// -------------------------------------------------------------------------------------
//// A matrix (or vector) of numbers whose numbers are taken from the one workspace of the chain: read and written as
//// the Eigen matrix it maps, sized with resize(), which takes a new block only when it grows (so only before the
//// seal); nothing is freed through it, the workspace gives its numbers back
template <typename Scalar,
          int Rows,
          int Cols>
struct matrix_of_the_workspace : public Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>> {

      Eigen::Index numbers_taken = 0;
      const char* name_of_the_store = "a matrix of the workspace";

      matrix_of_the_workspace()
          : Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>(nullptr,
                                                          Rows == 1 ? 1 : 0,
                                                          Cols == 1 ? 1 : 0) {}

      //// (moved, never copied: one owner per block, which gives it back when it grows or goes)
      matrix_of_the_workspace(const matrix_of_the_workspace&) = delete;

      matrix_of_the_workspace(matrix_of_the_workspace&& other) noexcept
          : Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>(other.data(),
                                                          other.rows(),
                                                          other.cols()),
            numbers_taken(other.numbers_taken),
            name_of_the_store(other.name_of_the_store) {
            new (static_cast<Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>*>(&other))
                Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>(nullptr,
                                                              Rows == 1 ? 1 : 0,
                                                              Cols == 1 ? 1 : 0);
            other.numbers_taken = 0;
      }

      ~matrix_of_the_workspace() {
            if (numbers_taken > 0) {
                  release(this->data());
            }
      }

      //// (sized to what is assigned first, as an Eigen matrix is, then its numbers written)
      matrix_of_the_workspace& operator=(const matrix_of_the_workspace& other) {
            resize(other.rows(),
                   other.cols());
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::operator=(other);
            return *this;
      }

      template <typename OtherDerived>
      matrix_of_the_workspace& operator=(const Eigen::DenseBase<OtherDerived>& other) {
            resize(other.rows(),
                   other.cols());
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::operator=(other);
            return *this;
      }

      void resize(const Eigen::Index rows,
                  const Eigen::Index cols) {
            if (rows == this->rows() && cols == this->cols()) {
                  return;
            }
            Scalar* numbers = this->data();
            if (rows * cols > numbers_taken) {
                  numbers = static_cast<Scalar*>(take(64,
                                                      static_cast<std::size_t>(rows * cols) * sizeof(Scalar),
                                                      name_of_the_store));
                  if (numbers_taken > 0) {
                        release(this->data());
                  }
                  numbers_taken = rows * cols;
            }
            new (static_cast<Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>*>(this))
                Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>(numbers,
                                                              rows,
                                                              cols);
      }

      void resize(const Eigen::Index size) {
            resize(Rows == 1 ? 1 : size,
                   Rows == 1 ? size : 1);
      }

      //// (a vector grown with its numbers kept, as conservativeResize: a new block from the one workspace, the old
      ////  numbers copied into it, the old block given back)
      void grow_keeping(const Eigen::Index size) {
            if (size <= this->size()) {
                  return;
            }
            const Eigen::Index kept = this->size();
            Scalar* const old_numbers = this->data();
            Scalar* numbers = old_numbers;
            if (size > numbers_taken) {
                  //// (cut GK1: at least twice what it held, so a store grown one element at a time copies each element
                  ////  O(1) times in all, never R times; the map below still shows exactly size)
                  const Eigen::Index capacity = std::max<Eigen::Index>(size, 2 * numbers_taken);
                  numbers = static_cast<Scalar*>(take(64,
                                                      static_cast<std::size_t>(capacity) * sizeof(Scalar),
                                                      "a vector of the workspace grown with its numbers kept"));
                  for (Eigen::Index k = 0; k < kept; k++) {
                        numbers[k] = old_numbers[k];
                  }
                  if (numbers_taken > 0) {
                        release(old_numbers);
                  }
                  numbers_taken = capacity;
            }
            new (static_cast<Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>*>(this))
                Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>(numbers,
                                                              Rows == 1 ? 1 : size,
                                                              Rows == 1 ? size : 1);
      }

      matrix_of_the_workspace& setZero(const Eigen::Index rows,
                                       const Eigen::Index cols) {
            resize(rows,
                   cols);
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::setZero();
            return *this;
      }

      matrix_of_the_workspace& setZero(const Eigen::Index size) {
            resize(size);
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::setZero();
            return *this;
      }

      matrix_of_the_workspace& setZero() {
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::setZero();
            return *this;
      }

      matrix_of_the_workspace& setConstant(const Eigen::Index size,
                                           const Scalar value) {
            resize(size);
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::setConstant(value);
            return *this;
      }

      matrix_of_the_workspace& setConstant(const Scalar value) {
            Eigen::Map<Eigen::Matrix<Scalar, Rows, Cols>>::setConstant(value);
            return *this;
      }

};

//// -------------------------------------------------------------------------------------
//// A list of the engine (numbers or pointers) whose elements are taken from the one workspace of the chain: read and
//// written with the calls of a std::vector the engine uses (clear, reserve, push_back, size, empty, [], assign); it
//// only grows (a larger block from take(), the kept elements copied, the old block given back), so it grows only before
//// the seal; moved never copied, it gives its block back when it goes
template <typename Element>
struct list_of_the_workspace {

      Element* elements = nullptr;
      std::size_t taken = 0;
      std::size_t count = 0;

      list_of_the_workspace() = default;
      list_of_the_workspace(const list_of_the_workspace&) = delete;
      list_of_the_workspace& operator=(const list_of_the_workspace&) = delete;

      ~list_of_the_workspace() {
            if (elements != nullptr) {
                  release(elements);
            }
      }

      void reserve(const std::size_t n) {
            if (n <= taken) {
                  return;
            }
            Element* const grown = static_cast<Element*>(take(64,
                                                              n * sizeof(Element),
                                                              "a list of the engine grown with its elements kept"));
            for (std::size_t k = 0; k < count; k++) {
                  grown[k] = elements[k];
            }
            if (elements != nullptr) {
                  release(elements);
            }
            elements = grown;
            taken = n;
      }

      void push_back(const Element element) {
            if (count == taken) {
                  reserve(taken > 0 ? 2 * taken : 1);
            }
            elements[count] = element;
            count++;
      }

      void assign(const std::size_t n,
                  const Element element) {
            reserve(n);
            for (std::size_t k = 0; k < n; k++) {
                  elements[k] = element;
            }
            count = n;
      }

      //// (sized once, for a set-up call made at every gradient (the bridge's set-up of the nuisance block): n elements
      ////  of the given value only when the list holds fewer, so it grows at the first call, before the seal, and after
      ////  it is left as it is; a larger n after the seal stops by name in take())
      void assign_once(const std::size_t n,
                       const Element element) {
            if (count < n) {
                  assign(n, element);
            }
      }

      void clear() {
            count = 0;
      }

      std::size_t size() const {
            return count;
      }

      bool empty() const {
            return count == 0;
      }

      Element& operator[](const std::size_t k) {
            return elements[k];
      }

      const Element& operator[](const std::size_t k) const {
            return elements[k];
      }

};

//// -------------------------------------------------------------------------------------
//// The storage of the elements of an accumulator's buffer: a block of take(), given back with release(), so the
//// buffer made once per chain grows only before the seal (Stan's arena allocator's other members kept)
template <typename T>
struct storage_from_the_workspace : public ::stan::math::arena_allocator<T> {

      storage_from_the_workspace() = default;
      storage_from_the_workspace(const storage_from_the_workspace&) = default;
      template <typename U>
      storage_from_the_workspace(const storage_from_the_workspace<U>&) noexcept {}

      T* allocate(const std::size_t n) {
            return static_cast<T*>(take(64,
                                        n * sizeof(T),
                                        "the elements of the buffer of a Stan accumulator of vars"));
      }

      void deallocate(T* const p,
                      const std::size_t) noexcept {
            release(static_cast<void*>(p));
      }

      template <typename U, typename V>
      __attribute__((always_inline)) void construct(U* const p,
                                                    const V& src) {
            if constexpr (std::is_same<U, ::stan::math::var_value<double>>::value
                          && std::is_same<std::decay_t<V>, ::stan::math::var_value<double>>::value) {
                  const std::uintptr_t raw = src.vi_.raw();
                  ::stan::math::ChainableStack::AutodiffStackStorage* const tape
                      = ::stan::math::ChainableStack::instance_;
                  if (__builtin_expect((raw & 3) == 0
                                           && (tape == nullptr
                                               || tape->nico_state_of_the_chain_.c09_slot_nodes_live == 0),
                                       1)) {
                        ::new (static_cast<void*>(p)) U(reinterpret_cast<::stan::math::vari_value<double>*>(raw));
                        return;
                  }
                  [](U* const dst, const V* const s) __attribute__((noinline, cold)) {
                        ::new (static_cast<void*>(dst)) U(*s);
                  }(p, &src);
                  return;
            }
            ::new (static_cast<void*>(p)) U(src);
      }

      template <typename U, typename... Args>
      __attribute__((always_inline)) void construct(U* const p,
                                                    Args&&... args) {
            ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
      }

      constexpr bool operator==(const storage_from_the_workspace&) const noexcept {
            return true;
      }
      constexpr bool operator!=(const storage_from_the_workspace&) const noexcept {
            return false;
      }

};

//// -------------------------------------------------------------------------------------
//// The buffers of Stan's accumulators of vars (one for each accumulator alive at once), made once per chain: each one
//// block of take(), its elements from take() too (Storage), linked from the chain's object made once; an accumulator
//// takes a free one by reference, clears it, fills it in place, and gives it back free when it goes
template <typename T,
          typename Storage>
struct buffer_of_an_accumulator_of_the_chain {

      std::vector<T, Storage> elements;
      buffer_of_an_accumulator_of_the_chain* next = nullptr;
      bool in_use = false;

};
template <typename T,
          typename Storage>
struct buffers_of_the_accumulators_of_the_chain {

      buffer_of_an_accumulator_of_the_chain<T, Storage>* first = nullptr;

      buffers_of_the_accumulators_of_the_chain() = default;
      buffers_of_the_accumulators_of_the_chain(const buffers_of_the_accumulators_of_the_chain&) = delete;
      buffers_of_the_accumulators_of_the_chain& operator=(const buffers_of_the_accumulators_of_the_chain&) = delete;

      ~buffers_of_the_accumulators_of_the_chain() {
            while (first != nullptr) {
                  buffer_of_an_accumulator_of_the_chain<T, Storage>* const next = first->next;
                  first->~buffer_of_an_accumulator_of_the_chain<T, Storage>();
                  release(static_cast<void*>(first));
                  first = next;
            }
      }

};
struct the_buffers_of_the_accumulators {};

//// (a free buffer of the chain, by reference; a new one, made once, only when every one made so far is in use)
template <typename T,
          typename Storage>
inline buffer_of_an_accumulator_of_the_chain<T, Storage>& a_free_buffer_of_an_accumulator() {

      if (!this_thread_has_a_chain()) {
            throw std::logic_error("auto-chunking: a Stan accumulator of vars made on a thread with no autodiff storage");
      }
      buffers_of_the_accumulators_of_the_chain<T, Storage>& all
          = object_made_once<buffers_of_the_accumulators_of_the_chain<T, Storage>, the_buffers_of_the_accumulators>();
      for (buffer_of_an_accumulator_of_the_chain<T, Storage>* b = all.first; b != nullptr; b = b->next) {
            if (!b->in_use) {
                  b->in_use = true;
                  return *b;
            }
      }
      void* const block = take(64,
                               sizeof(buffer_of_an_accumulator_of_the_chain<T, Storage>),
                               "a buffer of a Stan accumulator of vars (stan/math/rev/fun/accumulator.hpp)");
      buffer_of_an_accumulator_of_the_chain<T, Storage>* const b
          = ::new (block) buffer_of_an_accumulator_of_the_chain<T, Storage>();
      b->next = all.first;
      b->in_use = true;
      all.first = b;
      return *b;

}

//// -------------------------------------------------------------------------------------
//// When the sampling call ends: everything the engine keeps for the chain, then the workspace, so the next sampling
//// call sizes and allocates its own once again. A workspace a block of the library's operator new carved from it still
//// lies in (held by an object that outlived the call) is given up instead of freed: the chain keeps it until the last
//// of those blocks is given back (a_block_of_the_given_up_workspace_given_back), then frees it
inline void recover_memory() {

      state_of_a_chain& chain = state_of_this_chain();
      if (chain.is_sealed) {
            chains_sealed_in_the_process().fetch_sub(
                1,
                std::memory_order_acq_rel);
      }
      chain.is_sealed = false;
      chain.reset();
      if (chain.workspace != nullptr) {
            const long blocks_held = static_cast<long>(chain.blocks_of_the_classes_carved)
                                     - static_cast<long>(chain.blocks_of_the_classes_dropped);
            if (blocks_held > 0) {
                  a_workspace_given_up_with_blocks_still_held* const record
                      = ::new (static_cast<void*>(chain.workspace + chain.allocated_bytes))
                          a_workspace_given_up_with_blocks_still_held{chain.workspace,
                                                                      chain.allocated_bytes,
                                                                      blocks_held,
                                                                      chain.given_up_workspaces};
                  chain.given_up_workspaces = record;
            } else {
                  std::free(chain.workspace);
            }
      }
      chain.blocks_of_the_classes_carved = 0;
      chain.blocks_of_the_classes_dropped = 0;
      chain.workspace = nullptr;
      chain.allocated_bytes = 0;
      chain.used_bytes = 0;
      chain.bytes_asked_before_it_was_allocated = 0;
      chain.counting_blocks_freed_by_reset = false;
      chain.bytes_freed_by_reset = 0;
      chain.is_allocated = false;
      chain.is_sealed = false;

}

}  // namespace made_once_per_chain

namespace auto_chunking {

//// -------------------------------------------------------------------------------------
//// The blocks of the library's operator new (the byte classes of storage_of_a_vector_of_var.hpp) on a thread with a
//// chain: before the chain's workspace is allocated, the heap's, their bytes counted for it; once it is allocated,
//// carved from it by take() (above), the class kept in the 64 bytes in front of the block, and never given to the heap;
//// once it is sealed, a block no class list holds is an error naming its class
inline bool lies_inside_the_workspace(const void* const p) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return false;
      }
      const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      const char* const c = static_cast<const char*>(p);
      return chain.is_allocated && c >= chain.workspace && c < chain.workspace + chain.allocated_bytes;

}
inline bool the_workspace_is_sealed() noexcept {

      return ::nico::made_once_per_chain::this_thread_has_a_chain()
             && ::nico::made_once_per_chain::state_of_this_chain().is_sealed;

}
inline int class_of_a_block_of_the_workspace(const void* const p) noexcept {

      return *reinterpret_cast<const int*>(static_cast<const char*>(p) - 64);

}
//// (a block of class c, of the bytes of the class, from the chain's workspace; none (the heap's then) on a thread with
////  no chain or before the workspace is allocated, when its bytes are counted for it)
inline void* block_of_a_class_from_the_workspace(const int c,
                                                 const std::size_t bytes) {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return nullptr;
      }
      ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      if (!chain.is_allocated) {
            return nullptr;
      }
      if (chain.is_sealed) {
            const std::string message = "auto-chunking: a block of the library's operator new of class "
                                        + std::to_string(c)
                                        + " ("
                                        + std::to_string(bytes)
                                        + " bytes) asked for during sampling, outside the workspace of the chain made"
                                        + " once before sampling (sealed, "
                                        + std::to_string(chain.used_bytes)
                                        + " of "
                                        + std::to_string(chain.allocated_bytes)
                                        + " bytes used)";
            std::fprintf(
                stderr,
                "%s\n",
                message.c_str());
            throw std::runtime_error(message);
      }
      char* const start = static_cast<char*>(::nico::made_once_per_chain::take(
          64,
          bytes + 64,
          "a block of the library's operator new (a byte class of storage_of_a_vector_of_var.hpp)"));
      *reinterpret_cast<int*>(start) = c;
      chain.blocks_of_the_classes_carved++;
      return static_cast<void*>(start + 64);

}
//// (a block given back that lies in the chain's given-up workspace: counted off, and that workspace freed with its last
////  block; false for any other block)
inline bool a_block_of_the_given_up_workspace_given_back(const void* const p) noexcept {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return false;
      }
      ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      const char* const c = static_cast<const char*>(p);
      ::nico::made_once_per_chain::a_workspace_given_up_with_blocks_still_held** link = &chain.given_up_workspaces;
      while (*link != nullptr) {
            ::nico::made_once_per_chain::a_workspace_given_up_with_blocks_still_held* const record = *link;
            if (c >= record->start && c < record->start + record->bytes) {
                  if (--record->blocks_held <= 0) {
                        *link = record->next;
                        std::free(record->start);
                  }
                  return true;
            }
            link = &record->next;
      }
      return false;

}
//// (a block the allocator gives up: dropped and counted when it lies in the chain's workspace, counted off when it lies
////  in its given-up one, else the heap's, freed)
inline void drop_or_free_a_block(void* const p) noexcept {

      if (lies_inside_the_workspace(p)) {
            ::nico::made_once_per_chain::state_of_this_chain().blocks_of_the_classes_dropped++;
            return;
      }
      if (a_block_of_the_given_up_workspace_given_back(p)) {
            return;
      }
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (__builtin_expect(chain.counting_blocks_freed_by_reset, 0)) {
                  chain.bytes_freed_by_reset += malloc_usable_size(p) + 128;
            }
      }
      std::free(p);

}

}  // namespace auto_chunking
}  // namespace nico

#endif
