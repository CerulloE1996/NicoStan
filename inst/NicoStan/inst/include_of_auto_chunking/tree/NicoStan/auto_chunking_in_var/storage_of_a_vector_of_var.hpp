#pragma once

#include <stan/math/version.hpp>
#ifndef NICOSTAN_BUNDLED_MATH_ABI
#error "NicoStan auto-chunking requires bundled NicoStan::stan::math headers (stock stan/math was resolved on the include path)."
#endif

//// -------------------------------------------------------------------------------------------------------------
//// The storage of an Eigen column vector of var. A vector made by an operation auto-chunking took holds no
//// element: its data pointer is the operation's number, its lowest bit set; its values are only ever made
//// chunk by chunk, in the operation's own workspace, when a closing runs. A vector of cut rows only given its
//// size (a declaration) waits for its buffer. Every other vector is Eigen's own, its element buffer on the
//// tape's arena while an evaluation runs at its own level (the arena keeps its blocks across evaluations), else
//// the heap's, marked by the second lowest bit. Same two members and the same 16 bytes as Eigen's own storage,
//// and the same two bits as the storage BridgeStan's pre-built object was compiled with. The storage of a matrix
//// of var is the same, by columns (below).
////
//// Included before any Eigen::Matrix of var is instantiated (the first header of every auto-chunking build,
//// -include); it needs Eigen and the forward declaration of var_value only.
//// -------------------------------------------------------------------------------------------------------------

//// (the container rule in the running program, defined below: declared before Eigen and Stan's arena are read, so
////  Eigen's Memory.h, stack_alloc.hpp and every buffer below call it, whatever header the build reads first after
////  this one)
#include <cstddef>
namespace nico {
namespace auto_chunking {
inline void check_a_request_for_rule_0(const std::size_t elements,
                                       const char* const what,
                                       const bool inside_a_chunk_is_allowed);
inline void stop_if_rule_0_was_broken();
}  // namespace auto_chunking
}  // namespace nico

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

#include <malloc.h>
#include <dlfcn.h>
#include <execinfo.h>

#include <atomic>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <thread>
#include <vector>

namespace nico {
namespace auto_chunking {

//// (defined in operations.hpp)
//// the deserializer of a var model: an evaluation starts
inline void start_of_an_evaluation_at(const void* frame);
__attribute__((always_inline)) inline void start_of_an_evaluation() {

      start_of_an_evaluation_at(__builtin_frame_address(0));

}
//// the vars the deserializer of a var model reads from, m of them: the block of the parameters of the evaluation
inline void the_parameters_of_the_evaluation(const stan::math::var_value<double>* vars,
                                             const long m);
//// true while an evaluation runs at its own level: a new buffer goes on its tape's arena
inline bool buffers_go_on_the_arena();
//// n vars on the tape's arena, not yet written
inline stan::math::var_value<double>* vars_on_the_arena(const Eigen::Index n);
//// (s1) the buffer of n vars of a storage made while an evaluation runs, from the thread's pool; given back by
//// its storage when it lets go of it
inline stan::math::var_value<double>* vars_of_a_storage(const Eigen::Index n);
inline void a_storage_lets_go_of_its_vars(stan::math::var_value<double>* p, const Eigen::Index n) noexcept;
//// (cut LB2: a storage that lent its own buffer of the pool to an operation (a view now) lets go of it: noted free
////  once, never put on a free list, as the operation may still read it; defined in piece_07)
inline void a_storage_lets_go_of_its_lent_vars(stan::math::var_value<double>* p, const Eigen::Index n) noexcept;
inline void c09_maybe_fire_deferred_flush();
inline void c09_note_heap_alloc(
    const void* base,
    const std::size_t bytes,
    std::uint64_t* out_epoch,
    std::uint64_t* out_idx);
inline void c09_note_heap_free(
    const void* base,
    const std::uint64_t epoch,
    const std::uint64_t idx) noexcept;
//// n bytes on the tape's arena
inline void* bytes_on_the_arena(const std::size_t n);
//// true when a vector of these rows, only given its size, waits for its buffer: rows cut, an evaluation running
inline bool buffer_can_wait(const Eigen::Index rows);
//// true when the evaluation is cut into more than one chunk
inline bool more_than_one_chunk();
inline bool bigger_than_min_of_50_and_chunk_size(const long elements);
//// (cut RG1: his chunk_size, the largest long while unset, operations_piece_00 :137-139; read by the gate below)
inline long chunk_size_of_the_model();
inline double* numbers_kept_for_a_read(const long n);
template <typename Body>
inline void for_each_chunk(const long R, const Body& body);
inline stan::math::var_value<double> row_of_an_operation(const long k, const long i);
template <typename F>
inline const stan::math::var_value<double>* vars_gathered_into_one_block(const long R, const F& var_of_r);
//// true whilst a chunk pass or replay runs inside the engine
inline bool inside_a_chunk();

////
//// ---- The container rule in the running program. Once the chain's one workspace is sealed (before the first
//// ---- iteration of sampling), a request of the library's own code for min(49, chunk_size) elements or more whilst an
//// ---- evaluation runs stops the run, naming what asked: outside a chunk, any such request; inside a chunk, a new
//// ---- block of Stan's arena or any heap request (a request within the arena's existing blocks, the chunk's
//// ---- workspace, is allowed there). It reads no code text, so no edit, copy, alias or old file passes it: every block
//// ---- of the library's operator new (below), every buffer of a vector or matrix of numbers or of autodiff
//// ---- variables, every panel of Eigen's product, every block of the library's allocator, every block of Eigen's
//// ---- aligned_malloc (Memory.h) and every request to Stan's arena (stack_alloc.hpp) comes through
//// ---- check_a_request_for_rule_0. A request of n bytes with no element type counts (n + 7) / 8 elements (8 bytes:
//// ---- a number, an autodiff variable, a pointer)
////
inline bool chunking_is_on();
inline bool evaluation_runs();
inline bool the_workspace_is_sealed() noexcept;
//// (cut RG2 b: the count of check messages being made on this thread, operations_piece_00; while it is above 0 the
////  container rule's gate lets a request through, the text of a failed check that stock rejects the proposal with)
inline int& count_of_the_check_messages_being_made();
struct a_check_message_is_made {

      int& count;
      a_check_message_is_made()
          : count(count_of_the_check_messages_being_made()) {

            count++;

      }
      ~a_check_message_is_made() {

            count--;

      }

};
//// (the store of the evaluation, carved from the workspace made once: Eigen's packing panels during an evaluation)
inline double* numbers_of_the_evaluation(const long n);
inline double* numbers_in_storage_made_once(const long n);
//// (cut MW1: Eigen's packed blocks capped by the run's share from his calculator; defined in operations_piece_00)
inline void cap_the_blocking_by_one_chunk(const long kc,
                                          long& mc,
                                          long& nc,
                                          const long nr);
inline bool give_back_the_last_numbers_of_the_evaluation(const double* p,
                                                         const long n);
//// (the first request that broke it, kept for the process: a stop thrown into a catch of the library is thrown
////  again at the start of every later evaluation, by stop_if_rule_0_was_broken, so no catch can swallow it)
inline std::atomic<const char*> what_broke_rule_0{nullptr};
inline std::atomic<long> elements_that_broke_rule_0{0};
//// (cut OA1 b: outer arrays whose buffer the numbers of the evaluation could not take back when freed (not the last
////  carve), counted for the process, so an outer array made again and again in one evaluation shows how it grows)
inline std::atomic<long> outer_arrays_not_given_back{0};
//// (inside_a_chunk_is_allowed, given at every call: true only for stack_alloc::alloc's own per-request check, a
////  request within the arena's existing blocks, which are the chunk's workspace (grown by the sizing gradients
////  before the seal, reset per chunk by nested autodiff); false everywhere else, the new-block check in
////  stack_alloc::move_to_next_block included)
[[gnu::cold, gnu::noinline]] inline void stop_if_a_request_breaks_rule_0(const std::size_t elements,
                                                                         const char* const what,
                                                                         const bool inside_a_chunk_is_allowed) {

      if (!the_workspace_is_sealed() || !chunking_is_on() || !evaluation_runs()) return;
      //// (cut RG2 b: a failed check's message, made in one of Stan's throw functions or check_in_stocks_order's catch)
      if (count_of_the_check_messages_being_made() > 0) return;
      const bool asked_inside_a_chunk = inside_a_chunk();
      if (asked_inside_a_chunk && inside_a_chunk_is_allowed) return;
      if (!bigger_than_min_of_50_and_chunk_size(static_cast<long>(elements))) return;
      //// (the first to break it is kept; the stop's own message takes fewer than 49 elements)
      const char* nothing_broke_it = nullptr;
      if (!what_broke_rule_0.compare_exchange_strong(nothing_broke_it, what)) return;
      elements_that_broke_rule_0.store(static_cast<long>(elements));
      //// (the caller named: the 24 frames of the backtrace, each as its library's offset, printed before the throw, as
      ////  operations_piece_00.hpp's own stops print them; a stop thrown on a sampler's thread ends in terminate, which
      ////  prints no frames of its own)
      {
            //// (stays: the 24 frames of the backtrace printed with an error; never data of the model)
            void* frames[24];
            const int count = backtrace(frames, 24);
            std::fprintf(stderr, "auto-chunking (the container rule): %s asked for %ld elements; its callers:\n", what,
                         static_cast<long>(elements));
            for (int i = 1; i < count; i++) {
                  Dl_info where;
                  if (dladdr(frames[i], &where) != 0 && where.dli_fbase != nullptr) {
                        std::fprintf(stderr, "  from %s +0x%lx\n",
                                     where.dli_fname != nullptr ? where.dli_fname : "?",
                                     static_cast<unsigned long>(static_cast<char*>(frames[i])
                                                                - static_cast<char*>(where.dli_fbase)));
                  }
            }
      }
      throw std::logic_error(std::string("auto-chunking (the container rule): ") + what + " asked for "
                             + std::to_string(elements) + " elements during sampling, "
                             + (asked_inside_a_chunk ? "inside" : "outside") + " a chunk and outside the"
                             + " workspace made once before sampling (min(49, chunk_size) elements or more are"
                             + " banned)");

}
//// (every request of the library's own code: one compare against min(49, chunk_size), the rule's own bound (cut
////  RG1: the gate at 49 let a request of chunk_size .. 48 elements pass when chunk_size < 49); chunk_size is the
////  largest long while unset, so the bound is 49 then; the whole test only at or above it)
__attribute__((always_inline)) inline void check_a_request_for_rule_0(const std::size_t elements,
                                                                      const char* const what,
                                                                      const bool inside_a_chunk_is_allowed) {

      // if (__builtin_expect(elements >= 49, 0)) stop_if_a_request_breaks_rule_0(elements, what,
      //                                                                          inside_a_chunk_is_allowed);
      const long bound = std::min(49L, chunk_size_of_the_model());
      if (__builtin_expect(static_cast<long>(elements) >= bound, 0)) {
            stop_if_a_request_breaks_rule_0(elements, what, inside_a_chunk_is_allowed);
      }

}
//// (at the start of every evaluation, the deserializer of a model of autodiff variables: a break of the container
////  rule by any chain stops it)
inline void stop_if_rule_0_was_broken() {

      const char* const what = what_broke_rule_0.load();
      if (__builtin_expect(what != nullptr, 0)) {
            throw std::logic_error(std::string("auto-chunking (the container rule): ") + what + " asked for "
                                   + std::to_string(elements_that_broke_rule_0.load())
                                   + " elements during sampling, outside the workspace made once before sampling,"
                                   + " in an earlier evaluation (min(49, chunk_size) elements or more are banned)");
      }

}
//// true when a matrix of these rows, only given its size, waits for its columns: more than one row (cut or one
//// piece), an evaluation running
inline bool columns_can_wait(const Eigen::Index rows);
//// the vars of all rows of an operation's result, made once in its evaluation (counted as rows made whole)
inline const stan::math::var_value<double>* whole_vars_of_the_operation(const std::uintptr_t number);
//// an operation held by a copy of its vector too: a recurrence it is takes no more rows
inline void operation_is_shared(const std::uintptr_t number);
inline bool gp_element_raw_is_read(const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
                                   Eigen::Index row,
                                   Eigen::Index col,
                                   std::uintptr_t& out_raw);
inline bool gp_element_is_read(const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
                               Eigen::Index row,
                               Eigen::Index col,
                               stan::math::var_value<double>& out);
inline bool clone_gp_matrix_if_tagged(Eigen::Matrix<stan::math::var_value<double>, -1, -1>& dst,
                                      const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& src);
//// a column vector of vars takes hold of an operation, or lets go of the one it held (counted by the
//// operation: one a vector holds when a closing that reads values only runs it keeps its values)
inline void a_vector_holds_the_operation(const std::uintptr_t number);
inline void a_vector_lets_go_of_the_operation(const std::uintptr_t number);
//// (cut RP1 b r1: a vector at this address that held the operation of this number lets go of it by a free, a move, a
////  swap or a resize; when that is the evaluation's completed-fill mark, its fill's entry goes too, so no later holder
////  at the address, or a vector moved there, ever meets it)
inline void a_vector_lets_go_of_the_completed_fill_mark(const void* address,
                                                        const std::uintptr_t number) noexcept;
//// the deserializer's reads of a var model: a vector of its parameters' vars where they are; a vector of the
//// nuisance block (cut rows: a read auto-chunking holds; else one var per value); one value of the block
template <typename V>
inline void view_of_the_parameters(V& x,
                                   const stan::math::var_value<double>* first,
                                   const Eigen::Index m);
template <typename V>
inline void read_of_the_parameters(V& x,
                                   const stan::math::var_value<double>* first,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols);
inline bool vars_are_deserializer_parameters(const stan::math::var_value<double>* p,
                                             const long n) noexcept;
inline std::uintptr_t hold_a_read_of_the_parameters(const stan::math::var_value<double>* first,
                                                    const Eigen::Index rows,
                                                    const Eigen::Index stride);
template <typename V>
inline void read_of_the_nuisance_block(V& x,
                                       const std::size_t position,
                                       const Eigen::Index m);
template <typename V>
inline void read_of_the_nuisance_block(V& x,
                                       const std::size_t position,
                                       const Eigen::Index rows,
                                       const Eigen::Index cols);
inline std::uintptr_t hold_a_read_of_the_nuisance_block(const std::size_t position,
                                                       const Eigen::Index m);
inline stan::math::var_value<double> nuisance_value(const std::size_t position);
inline stan::math::var_value<double>* values_of_a_nuisance_row(const std::size_t position,
                                                              const Eigen::Index cols);
template <typename M, typename A>
inline bool matrix_from_nuisance_rows(M& out,
                                      const A& rows);
struct kept_heap_blocks_of_the_thread;
struct state_of_the_thread;
//// (the engine's state of the chain, kept in the chain's workspace made once; defined in operations_piece_00.hpp,
////  after Stan's own autodiff storage is declared)
inline state_of_the_thread*& pointer_to_the_state_of_this_chain();
struct alignas(64) engine_tls_prefix {

      std::uintptr_t nuisance_lo = 0;
      std::uintptr_t nuisance_hi = 0;
      kept_heap_blocks_of_the_thread* kept_heap = nullptr;

};
//// (defined in operations_piece_00.hpp, after the chain's workspace can be reached)
inline engine_tls_prefix* engine_prefix_if_any() noexcept;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((noinline, visibility("hidden"))) inline state_of_the_thread& make_the_state_of_this_thread();
#pragma GCC diagnostic pop
inline engine_tls_prefix& ensure_engine_prefix() {

      if (__builtin_expect(pointer_to_the_state_of_this_chain() == nullptr, 0)) {
            (void)make_the_state_of_this_thread();
      }
      return *(reinterpret_cast<engine_tls_prefix*>(pointer_to_the_state_of_this_chain()) - 1);

}
struct nuisance_lo_tls_proxy {

      operator std::uintptr_t() const noexcept {
            const engine_tls_prefix* const p = engine_prefix_if_any();
            return p != nullptr ? p->nuisance_lo : 0;
      }
      std::uintptr_t operator=(const std::uintptr_t v) const {
            if (v == 0) {
                  engine_tls_prefix* const p = engine_prefix_if_any();
                  if (p != nullptr) p->nuisance_lo = 0;
                  return 0;
            }
            return ensure_engine_prefix().nuisance_lo = v;
      }

};
struct nuisance_hi_tls_proxy {

      operator std::uintptr_t() const noexcept {
            const engine_tls_prefix* const p = engine_prefix_if_any();
            return p != nullptr ? p->nuisance_hi : 0;
      }
      std::uintptr_t operator=(const std::uintptr_t v) const {
            if (v == 0) {
                  engine_tls_prefix* const p = engine_prefix_if_any();
                  if (p != nullptr) p->nuisance_hi = 0;
                  return 0;
            }
            return ensure_engine_prefix().nuisance_hi = v;
      }

};
inline constexpr nuisance_lo_tls_proxy nuisance_row_array_lo{};
inline constexpr nuisance_hi_tls_proxy nuisance_row_array_hi{};
inline void invalidate_nuisance_array_hints_if_hit(const void* addr);
inline void invalidate_nuisance_row_array_if_hit(const void* addr) {

      const engine_tls_prefix* const pref = engine_prefix_if_any();
      if (pref == nullptr) return;
      const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(addr);
      if (p >= pref->nuisance_lo && p < pref->nuisance_hi) {
            invalidate_nuisance_array_hints_if_hit(addr);
      }

}
inline bool can_read_nuisance_row_array_fast();
inline void hold_nuisance_row_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, 1, -1>* rows_ptr,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols);
inline void hold_nuisance_vec_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>* vecs_ptr,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols);
inline void hold_nuisance_2d_array_fast(
    std::vector<std::vector<stan::math::var_value<double>>>& out,
    const std::size_t position,
    const Eigen::Index rows,
    const Eigen::Index cols);
inline void hold_column_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>* vecs_ptr,
    const Eigen::Index rows,
    const Eigen::Index cols,
    const std::uintptr_t* col_ops);
inline void hold_column_array_fast(
    Eigen::Matrix<stan::math::var_value<double>, 1, -1>* rows_ptr,
    const Eigen::Index rows,
    const Eigen::Index cols,
    const std::uintptr_t* col_ops);
inline void hold_column_array_fast(
    std::vector<std::vector<stan::math::var_value<double>>>& out,
    const Eigen::Index rows,
    const Eigen::Index cols,
    const std::uintptr_t* col_ops);
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> exclusive_cumulative_sum_of(
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x);
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> simplex_shift_subtract_of(
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& y);
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> sum_to_zero_scale_of(
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& y,
    const bool neg_idx);
inline stan::math::var_value<double> nuisance_value(const std::size_t position);
inline void fill_nuisance_values(stan::math::var_value<double>* dst,
                                 const std::size_t position,
                                 const Eigen::Index count);
inline bool is_a_held_op_array(const std::vector<stan::math::var_value<double>>& v) noexcept;
//// (cut MR2 b: the operation plus one of a held op array, defined in operations_piece_01.hpp, declared here for
////  rvalue.hpp's lean read of an array's row, MR2)
inline std::uintptr_t operation_of_a_held_array(const std::vector<stan::math::var_value<double>>& v);
inline bool is_a_nuisance_array(const std::vector<stan::math::var_value<double>>& v) noexcept;
inline std::size_t nuisance_position_of_array(
    const std::vector<stan::math::var_value<double>>& v) noexcept;
template <typename M, typename A>
inline bool matrix_from_nuisance_2d_array(M& out,
                                          const A& rows);
//// (cut NH2: the in-place hold of a nuisance array, defined in operations_piece_05.hpp, declared here for rvalue.hpp)
inline bool lift_or_materialize_nuisance_array(std::vector<stan::math::var_value<double>>& x);
inline std::uintptr_t hold_a_strided_nuisance_column(const std::size_t position, const Eigen::Index rows, const Eigen::Index stride);
inline constexpr bool is_col_array_row_pos(const std::size_t pos) noexcept;
inline stan::math::var_value<double> col_array_element_at(const std::size_t pos, const Eigen::Index col_j);
inline bool rows_are_cut(const long R);
inline std::vector<stan::math::var_value<double>> make_a_held_op_array(
    const std::uintptr_t number,
    const long rows);
template <typename A, typename Idx1>
inline std::vector<stan::math::var_value<double>> column_slice_of_nuisance_array(
    const A& rows,
    const Idx1& idx1,
    const Eigen::Index col_1based,
    const char* name,
    bool& ok);
template <typename A, typename Idx1>
inline std::decay_t<A> sub_array_of_held_col_array(
    const A& rows,
    const Idx1& idx1,
    const char* name,
    bool& ok);
template <typename A, typename Idx1, typename Idx2>
inline std::decay_t<A> sub_array_of_held_col_array_cols(
    const A& rows,
    const Idx1& idx1,
    const Idx2& idx2,
    const char* name,
    bool& ok);
template <typename A, typename Y>
inline bool array_2d_row_is_written(
    A& x,
    const Y& y,
    const Eigen::Index row_zero_based,
    const char* name);
template <typename A, typename Y>
inline bool array_2d_cell_is_written(
    A& x,
    const Y& y,
    const Eigen::Index row_zero_based,
    const Eigen::Index col_zero_based,
    const char* name);
inline void keep_an_array_read_of_the_nuisance_block(const void* vars,
                                                     const std::size_t position,
                                                     const Eigen::Index m);
template <typename M, typename X>
inline bool matrix_from_an_array_read_of_the_nuisance_block(M& out,
                                                            const X& x,
                                                            const Eigen::Index rows,
                                                            const Eigen::Index cols);
template <typename V, typename M>
inline bool vector_from_held_columns(V& out,
                                     const M& matrix);
template <typename S, int R, int C>
inline bool hold_a_constant_vector(Eigen::Matrix<stan::math::var_value<double>, R, C>& x,
                                    const S& value,
                                    const Eigen::Index rows);
template <typename S>
inline bool hold_a_constant_matrix(Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
                                    const S& value,
                                    const Eigen::Index rows,
                                    const Eigen::Index cols);
//// n vars of one value not a number (a declared vector read before it is written)
inline void write_not_a_number(stan::math::var_value<double>* x,
                               const Eigen::Index n);
//// the table of a matrix's columns on the tape's arena, every column not yet written
inline std::uintptr_t* columns_on_the_arena(const Eigen::Index cols);
//// a matrix of held columns made whole: each held column its operation's vars of all rows, the others not a number
inline void make_the_rows_whole(stan::math::var_value<double>* x,
                                const std::uintptr_t* table,
                                const Eigen::Index rows,
                                const Eigen::Index cols);
inline void make_the_columns_whole(stan::math::var_value<double>* x,
                                   const std::uintptr_t* table,
                                   const Eigen::Index rows,
                                   const Eigen::Index cols);
//// Stan's v[idx]: a vector held by the operation that reads v at the rows of idx (rows cut), else the elements
template <typename V, typename I>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> gather_by_an_index(const V& v,
                                                                             I&& index);
template <typename I>
inline std::vector<stan::math::var_value<double>> array_by_an_index(
    const std::vector<stan::math::var_value<double>>& x,
    I&& index,
    const char* name);
//// Stan's M[idx, :]: held columns sharing the retained index
template <typename I>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> gather_matrix_by_an_index(
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
    I&& index);
//// Stan's v[i]: true when v is held and an evaluation runs (the element is then the engine's)
template <typename V>
inline bool element_is_the_engines(const V& v);
//// Stan's v[i] of a held vector: the value of its row i alone, its adjoint to that row
template <typename V>
inline stan::math::var_value<double> element_of_a_held_vector(const V& v,
                                                             const Eigen::Index i);
//// (cut RD2 (2) d: Stan's v[i] while v is the target of an armed fill, defined with the loop engine in piece_07,
////  read by rvalue.hpp's hook: true with out set when the fill serves the read)
inline bool vec_collapse_read_a_row_raw_of_its_target(const void* const vec_obj,
                                                     const long k,
                                                     std::uintptr_t& out_raw);
inline bool vec_collapse_read_a_row_of_its_target(const void* const vec_obj,
                                                 const long k,
                                                 stan::math::var_value<double>& out);
template <typename V>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> range_of_a_vector(const V& v,
                                                                          const Eigen::Index first,
                                                                          const Eigen::Index count,
                                                                          const Eigen::Index stride);
inline std::vector<stan::math::var_value<double>> range_of_a_held_array(
    const std::vector<stan::math::var_value<double>>& x,
    const Eigen::Index first,
    const Eigen::Index count);
template <typename V, typename Y>
inline bool write_a_vector_range(V& x,
                                  const Y& y,
                                  const Eigen::Index first,
                                  const Eigen::Index count);
inline bool array_range_is_written(std::vector<stan::math::var_value<double>>& x,
                                    const std::vector<stan::math::var_value<double>>& y,
                                    const Eigen::Index first,
                                    const Eigen::Index count,
                                    const char* name);
template <typename V, typename Y, typename I>
inline bool write_a_vector_index(V& x,
                                  const Y& y,
                                  const I& index,
                                  const char* name);
template <typename M, typename V, typename I>
inline bool write_a_matrix_column_index(M& x,
                                         const V& y,
                                         const I& index,
                                         const Eigen::Index j,
                                         const char* name);
template <typename I>
inline bool array_index_is_written(std::vector<stan::math::var_value<double>>& x,
                                    const std::vector<stan::math::var_value<double>>& y,
                                    const I& index,
                                    const char* name);
template <typename A, typename Y, typename I>
inline bool array_2d_column_index_is_written(
    A& x,
    const Y& y,
    const I& index,
    const Eigen::Index col_one_based,
    const char* name);
template <typename A, typename Y>
inline bool array_2d_column_range_is_written(
    A& x,
    const Y& y,
    const Eigen::Index first_zero_based,
    const Eigen::Index count,
    const Eigen::Index col_one_based);
template <typename A, typename Y>
inline bool array_2d_subarray_range_is_written(
    A& x,
    const Y& y,
    const Eigen::Index first_zero_based,
    const Eigen::Index count,
    const char* name);
template <typename A, typename Y, typename I>
inline bool array_2d_subarray_index_is_written(
    A& x,
    const Y& y,
    const I& idx_one_based,
    const char* name);
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> row_of_a_matrix_slice(
    const M& x,
    const Eigen::Index i,
    const Eigen::Index col_start,
    const Eigen::Index col_count);
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> row_of_a_matrix(const M& x,
                                                                        const Eigen::Index i);
template <typename M, typename I>
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> indexed_row_of_a_matrix(
    const M& x,
    const Eigen::Index row,
    I&& index);
inline stan::math::var_value<double> element_of_a_connected_row(
    const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
    const Eigen::Index i);
inline Eigen::Matrix<stan::math::var_value<double>, 1, -1> range_of_a_row(
    const Eigen::Matrix<stan::math::var_value<double>, 1, -1>& x,
    const Eigen::Index first,
    const Eigen::Index count);
template <typename V>
inline bool vector_write_is_connected(const V& x);
//// (t1: v[i] = y of Stan's own vector of vars: a handle folded into the rows of an operation; false: Stan's own write)
template <typename V>
inline bool a_handle_written_into_stans_own_vector(V& x,
                                                   const stan::math::var_value<double>& y,
                                                   long i);
//// (v2: v[i] = y of a plain var y into Stan's own vector, a plain pointer: t1's bookkeeping and Stan's own
////  store,
////  inline; false: the write as before)
template <typename V>
inline bool plain_write_into_stans_own_vector(V& x,
                                              const stan::math::var_value<double>& y,
                                              long i);
//// Stan's v[i] = y of a held vector: v then holds the operation that is v with its row i y
template <typename V, typename T>
inline void write_an_element(V& x,
                             const T& y,
                             const Eigen::Index i);
template <typename V, typename T>
inline void write_an_element_of_a_vector_of_the_model(V& x,
                                                     const T& y,
                                                     const Eigen::Index i);
//// (Stan's v[i] and v[i] = y of a column vector of vars that holds an operation, inline in the tree's Stan copy:
////  the row of a confirmed recurrence)
__attribute__((always_inline)) inline std::uintptr_t
lean_read_of_a_confirmed_row(std::uintptr_t operation_plus_one,
                             Eigen::Index i);
__attribute__((always_inline)) inline bool
lean_write_of_a_confirmed_row(std::uintptr_t operation_plus_one,
                              Eigen::Index i,
                              const stan::math::var_value<double>& y);
template <typename T>
inline bool array_element_is_written(std::vector<stan::math::var_value<double>>& x,
                                      const T& value,
                                      const Eigen::Index index);
//// Stan's M[i, j] = y of a matrix: true when auto-chunking took the write
template <typename T>
inline bool matrix_element_is_written(Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
                                      const T& value,
                                      const Eigen::Index row,
                                      const Eigen::Index column);
//// Stan's M[:, j]: the vector the column holds, else a view of the column's elements
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, 1> column_of_a_matrix(const M& x,
                                                                             const Eigen::Index j);
//// Stan's M[i, j] of a matrix held in rows: row j of the operation of row i (false when it has none)
template <typename M>
inline bool element_of_a_matrix_held_in_rows_raw(const M& x,
                                                 const Eigen::Index i,
                                                 const Eigen::Index j,
                                                 std::uintptr_t& out_raw);
template <typename M>
inline bool element_of_a_matrix_held_in_rows(const M& x,
                                             const Eigen::Index i,
                                             const Eigen::Index j,
                                             stan::math::var_value<double>& out);
template <typename M>
inline bool can_materialize_simple_written_matrix(const M& m);
//// Stan's M[:, a:b]: a matrix holding the columns' operations when every one waits, else a copy of the columns
template <typename M>
inline Eigen::Matrix<stan::math::var_value<double>, -1, -1> columns_of_a_matrix(const M& x,
                                                                               const Eigen::Index first,
                                                                               const Eigen::Index count);
//// Stan's M[:, j] = y: true when the column now holds y's operation (M of held columns, y held, the same rows)
template <typename M, typename V>
inline bool row_is_held(M& x,
                        const V& y,
                        const Eigen::Index i);
template <typename M, typename V>
inline bool column_is_held(M& x,
                           const V& y,
                           const Eigen::Index j);
template <typename X, typename Y>
inline bool full_eigen_assignment_is_taken(X& x,
                                            const Y& y);
//// Stan's own body of a call auto-chunking does not take: while one runs inside an evaluation, the buffer of an
//// Eigen vector of numbers goes on the tape's arena, 64-byte aligned (counted: nested bodies keep it there)
//// (the start gives the chain's state it counted on, none if the thread has none yet; the end counts down on the
////  state it is given, so a body is counted up and down on one state)
inline state_of_the_thread* stans_own_body_starts_at(const void* frame);
__attribute__((always_inline)) inline void stans_own_body_starts() {

      stans_own_body_starts_at(__builtin_frame_address(0));

}
inline void stans_own_body_ends(state_of_the_thread* st);
inline bool numbers_go_on_the_arena();
inline bool in_the_evaluations_lifetime(const void* storage);
inline bool numbers_go_on_the_arena_for(const void* storage);
inline double* numbers_on_the_arena(const Eigen::Index n);
struct inside_stans_own_body {

      //// (the state the body's start counted on, kept: its end is one load of it and a test, and a state first made
      ////  inside the body, none at its start, is never counted down)
      state_of_the_thread* const state_at_the_start;
      __attribute__((always_inline)) inside_stans_own_body()
          : state_at_the_start(stans_own_body_starts_at(__builtin_frame_address(0))) {}
      __attribute__((always_inline)) ~inside_stans_own_body() {

            stans_own_body_ends(state_at_the_start);

      }

};

////
//// ---- The heap blocks of the library's own code: kept on their thread once freed, given again --------------------
////
//// Every block the library's code takes from operator new (an index Stan's indexing holds, an array of integers,
//// the buffer of a std::vector) or that Eigen's storage of numbers takes (below) is, once freed, kept on its
//// thread by its size class and given to the next request of that class (a request above 1024 bytes and under
//// 256 KB also takes a kept block of any larger class to 256 KB), so the blocks made at every
//// gradient are made at the first only. Every block is the heap's own, kept by the size the
//// heap gives it: one freed by code outside the library, or one the heap made elsewhere and freed here, is a
//// heap block as any other. Blocks are kept from the thread's first evaluation on, none freed while the model is
//// made; at most the most bytes the thread has taken at once (or 16 MB) are kept. Once the chain's one workspace is
//// allocated, every new block is carved from it by take() (stan/math/rev/core/vectors_of_the_chain_workspace.hpp:122),
//// its class in the 64 bytes in front of it, kept on its class list when freed and never given to the heap; after the
//// seal a block no class list holds is an error naming its class.
//// (the chain's one workspace, for these blocks: defined in stan/math/rev/core/vectors_of_the_chain_workspace.hpp)
inline bool lies_inside_the_workspace(const void* p) noexcept;
inline bool the_workspace_is_sealed() noexcept;
inline int class_of_a_block_of_the_workspace(const void* p) noexcept;
inline void* block_of_a_class_from_the_workspace(int c,
                                                 std::size_t bytes);
inline bool a_block_of_the_given_up_workspace_given_back(const void* p) noexcept;
inline void drop_or_free_a_block(void* p) noexcept;
struct kept_heap_blocks_of_the_thread {

      //// (64-byte classes to 1024 bytes (the classes 4, 8, ..., 64), then 8 classes to every doubling, to 2^40 bytes)
      static constexpr int classes = 305;
      //// (the first kept block of each class, each block holding the next in its first 8 bytes; [1]: 64-byte
      ////  aligned)
      void* first[2][classes];
      long bytes_kept;
      long bytes_taken;
      long most_bytes_taken;
      bool armed;
      //// (blocks of numbers an operation still reads, freed by their vectors: given back when the next evaluation
      ////  starts; the lowest bit marks a 64-byte aligned one; at most most_lent buffers lent in an evaluation, so
      ////  every one freed has its place)
      static constexpr int most_lent = 4096;
      void* lent[most_lent];
      int n_lent;
      int n_lendings;
      //// (spare blocks kept in every class to 448 KB (every class a medium block may be taken from), aligned and
      ////  not, made at the first evaluation, so a later one that holds more blocks at once than the first, or
      ////  reaches a branch the first did not, takes none from the heap: 32 in each class to 1024 bytes, 2 in each
      ////  above)
      void give_spares_to_the_small_classes() noexcept {

            for (int a = 0; a < 2; a++) {
                  for (int c = 4; c <= 64; c += 4) {
                        const int target = 2;
                        int n = 0;
                        for (void* p = first[a][c]; p != nullptr && n < target; p = *static_cast<void**>(p)) {
                              n++;
                        }
                        const std::size_t size = static_cast<std::size_t>(c) << 4;
                        for (; n < target; n++) {
                              //// (from the workspace once it is allocated, none after the seal; the heap's before)
                              if (the_workspace_is_sealed()) {
                                    return;
                              }
                              void* p = nullptr;
                              try {
                                    p = block_of_a_class_from_the_workspace(c, size);
                              } catch (...) {
                                    return;
                              }
                              if (p == nullptr) {
                                    p = a == 1
                                        ? std::aligned_alloc(
                                              64,
                                              (size + 63) & ~std::size_t{63})
                                        : std::malloc(size);
                              }
                              if (p == nullptr) {
                                    return;
                              }
                              *static_cast<void**>(p) = first[a][c];
                              first[a][c] = p;
                              bytes_kept += static_cast<long>(size);
                        }
                  }
            }

      }
      void give_back_every_block() noexcept {

            //// (a block of the workspace is dropped, given back with the workspace; only the heap's are freed)
            while (n_lent > 0) {
                  drop_or_free_a_block(reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(lent[--n_lent])
                                                               & ~std::uintptr_t{1}));
            }
            for (int a = 0; a < 2; a++) {
                  for (int c = 0; c < classes; c++) {
                        while (first[a][c] != nullptr) {
                              void* p = first[a][c];
                              first[a][c] = *static_cast<void**>(p);
                              drop_or_free_a_block(p);
                        }
                  }
            }
            bytes_kept = 0;

      }

};
//// (the kept blocks of the thread: made on the heap at its first block, 8 bytes of its own storage, given back when
////  the thread ends)
inline kept_heap_blocks_of_the_thread* kept_heap_blocks() noexcept {

      const engine_tls_prefix* const pref = engine_prefix_if_any();
      return pref != nullptr ? pref->kept_heap : nullptr;

}
//// (the smallest class that holds n bytes, n at least 1; -1 beyond 2^40 bytes. The 1024 and 2^40 here and the 72,
////  1032 and 1152 of class_held_by below are the bounds of the byte classes of an allocator every block of which, once
////  the chain's workspace is allocated, is carved from it by take() (stan/math/rev/core/vectors_of_the_chain_workspace.hpp:
////  122) and sealed with it: no size test of the container rule)
inline int class_of_the_bytes(const std::size_t n) {

      if (n <= 1024) return static_cast<int>(((n + 63) >> 6) << 2);
      if (n > (std::size_t{1} << 40)) return -1;
      const int t = 63 - __builtin_clzll(n - 1);
      return 65 + (t - 10) * 8 + static_cast<int>(((n - 1) >> (t - 3)) & 7);

}
inline std::size_t bytes_of_the_class(const int c) {

      if (c <= 64) return static_cast<std::size_t>(c) << 4;
      return static_cast<std::size_t>(9 + (c - 65) % 8) << (7 + (c - 65) / 8);

}
//// (the class a block of n usable bytes is kept in: to 1024 bytes the 64-byte class of the request it was made for,
////  the heap's 8 to 40 bytes over the request taken off, so every small block goes back to the class it was taken
////  from; above, the largest class it holds; -1 below 72 bytes or beyond the last class)
inline int class_held_by(const std::size_t n) {

      if (n < 72) return -1;
      if (n < 1152) return n < 1032 ? static_cast<int>(((n - 8) >> 6) << 2) : 64;
      const int T = 63 - __builtin_clzll(n);
      const int k = static_cast<int>(n >> (T - 3));
      const int c = k == 8 ? 65 + (T - 11) * 8 + 7 : 65 + (T - 10) * 8 + k - 9;
      return c < kept_heap_blocks_of_the_thread::classes ? c : -1;

}
//// a block of at least the bytes given (aligned 1: 64-byte aligned), kept or the heap's new one
inline void* heap_block_of(
    const std::size_t bytes,
    const int aligned) {

      if (__builtin_expect(bytes > 0 && bytes <= 1024, 1)) {
            const int c = static_cast<int>(((bytes + 63) >> 6) << 2);
            kept_heap_blocks_of_the_thread* const kept_blocks = kept_heap_blocks();
            if (__builtin_expect(kept_blocks != nullptr, 1)) {
                  void* const p = kept_blocks->first[aligned][c];
                  if (__builtin_expect(p != nullptr, 1)) {
                        kept_blocks->first[aligned][c] = *static_cast<void**>(p);
                        const long kept = static_cast<long>(c) << 4;
                        kept_blocks->bytes_kept -= kept;
                        kept_blocks->bytes_taken += kept;
                        if (kept_blocks->bytes_taken > kept_blocks->most_bytes_taken) {
                              kept_blocks->most_bytes_taken = kept_blocks->bytes_taken;
                        }
                        return p;
                  }
            }
      }
      const int c = class_of_the_bytes(bytes == 0 ? 1 : bytes);
      if (c < 0) {
            return aligned ? std::aligned_alloc(
                                 64,
                                 (bytes + 63) & ~std::size_t{63})
                           : std::malloc(bytes);
      }
      const std::size_t size = bytes_of_the_class(c);
      kept_heap_blocks_of_the_thread* kept_blocks = kept_heap_blocks();
      if (kept_blocks != nullptr) {
            kept_heap_blocks_of_the_thread& k = *kept_blocks;
            //// (a small block only from its own class, so no request takes the block of another class; one above
            ////  1024 bytes from any larger medium class)
            const int cap = aligned ? 134 : 129;
            const int limit = c <= 64 ? c + 1
                              : ((c >= 65 && c < cap)
                                 ? cap
                                 : (c + 5 < kept_heap_blocks_of_the_thread::classes
                                    ? c + 5 : kept_heap_blocks_of_the_thread::classes));
            for (int d = c; d < limit; d++) {
                  void* p = k.first[aligned][d];
                  if (p == nullptr) continue;
                  k.first[aligned][d] = *static_cast<void**>(p);
                  const long kept = static_cast<long>(bytes_of_the_class(d));
                  k.bytes_kept -= kept;
                  k.bytes_taken += kept;
                  if (k.bytes_taken > k.most_bytes_taken) k.most_bytes_taken = k.bytes_taken;
                  return p;
            }
            k.bytes_taken += static_cast<long>(size);
            if (k.bytes_taken > k.most_bytes_taken) k.most_bytes_taken = k.bytes_taken;
      }
      //// (no class list holds one: from the chain's workspace once it is allocated, the heap's before)
      void* const from_the_workspace = block_of_a_class_from_the_workspace(c, size);
      if (from_the_workspace != nullptr) {
            return from_the_workspace;
      }
      return aligned ? std::aligned_alloc(
                           64,
                           (size + 63) & ~std::size_t{63})
                     : std::malloc(size);

}
//// a block freed: kept by the class its usable size holds, else given back to the heap
inline void give_back_the_heap_block(
    void* p,
    const int aligned) noexcept {

      if (p == nullptr) return;
      kept_heap_blocks_of_the_thread* kept_blocks = kept_heap_blocks();
      //// (a block of the workspace: onto the list of the class in front of it, whatever the lists hold; never freed;
      ////  dropped and counted when no armed lists can take it, as while the engine's state is being freed)
      if (lies_inside_the_workspace(p)) {
            if (kept_blocks == nullptr || !kept_blocks->armed) {
                  drop_or_free_a_block(p);
                  return;
            }
            const int c_of_the_workspace = class_of_a_block_of_the_workspace(p);
            kept_heap_blocks_of_the_thread& k = *kept_blocks;
            const long kept = static_cast<long>(bytes_of_the_class(c_of_the_workspace));
            k.bytes_taken = k.bytes_taken > kept ? k.bytes_taken - kept : 0;
            *static_cast<void**>(p) = k.first[aligned][c_of_the_workspace];
            k.first[aligned][c_of_the_workspace] = p;
            k.bytes_kept += kept;
            return;
      }
      //// (a block of the chain's given-up workspace, held past its sampling call: counted off, never the heap's)
      if (a_block_of_the_given_up_workspace_given_back(p)) {
            return;
      }
      const int c = kept_blocks == nullptr || !kept_blocks->armed
                    || (aligned == 1 && (reinterpret_cast<std::uintptr_t>(p) & 63) != 0)
                    ? -1
                    : class_held_by(malloc_usable_size(p));
      if (c < 0) {
            drop_or_free_a_block(p);
            return;
      }
      kept_heap_blocks_of_the_thread& k = *kept_blocks;
      const long kept = static_cast<long>(bytes_of_the_class(c));
      k.bytes_taken = k.bytes_taken > kept ? k.bytes_taken - kept : 0;
      if (k.bytes_kept + kept > (2 * k.most_bytes_taken > (64L << 20) ? 2 * k.most_bytes_taken : (64L << 20))) {
            drop_or_free_a_block(p);
            return;
      }
      *static_cast<void**>(p) = k.first[aligned][c];
      k.first[aligned][c] = p;
      k.bytes_kept += kept;

}
//// a block freed when the requested byte count is known: direct class return for small blocks without malloc_usable_size
inline void give_back_the_heap_block_sized(
    void* p,
    const std::size_t bytes,
    const int aligned) noexcept {

      if (p == nullptr) {
            return;
      }
      if (__builtin_expect(bytes > 0 && bytes <= 1024, 1)) {
            kept_heap_blocks_of_the_thread* const kept_blocks = kept_heap_blocks();
            if (__builtin_expect(
                    kept_blocks != nullptr
                        && kept_blocks->armed
                        && (aligned == 0 || (reinterpret_cast<std::uintptr_t>(p) & 63) == 0),
                    1)) {
                  const int c = static_cast<int>(((bytes + 63) >> 6) << 2);
                  kept_heap_blocks_of_the_thread& k = *kept_blocks;
                  const long kept = static_cast<long>(c) << 4;
                  k.bytes_taken = k.bytes_taken > kept ? k.bytes_taken - kept : 0;
                  const long cap_bytes = 2 * k.most_bytes_taken > (64L << 20)
                                         ? 2 * k.most_bytes_taken
                                         : (64L << 20);
                  //// (a block of the workspace always goes on its list; any block past the cap is dropped (one of the
                  ////  workspace or of its given-up one) or freed (the heap's))
                  if (__builtin_expect(k.bytes_kept + kept <= cap_bytes, 1) || lies_inside_the_workspace(p)) {
                        *static_cast<void**>(p) = k.first[aligned][c];
                        k.first[aligned][c] = p;
                        k.bytes_kept += kept;
                        return;
                  }
                  drop_or_free_a_block(p);
                  return;
            }
      }
      give_back_the_heap_block(
          p,
          aligned);

}
template <typename T, bool Align>
inline T* new_var_heap_buffer(const Eigen::Index size) {

      c09_maybe_fire_deferred_flush();
      check_a_request_for_rule_0(static_cast<std::size_t>(size), "the buffer of a vector or matrix of autodiff variables",
                                 false);
      static constexpr std::size_t header = Align ? 64 : 16;
      const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(T);
      void* const raw = heap_block_of(
          header + bytes,
          Align ? 1 : 0);
      if (raw == nullptr) {
            throw std::bad_alloc();
      }
      std::uint64_t* const hdr = static_cast<std::uint64_t*>(raw);
      T* const p = reinterpret_cast<T*>(static_cast<char*>(raw) + header);
      if constexpr (std::is_same<T, stan::math::var_value<double>>::value) {
            std::memset(
                static_cast<void*>(p),
                0,
                bytes);
      } else {
            for (Eigen::Index i = 0; i < size; i++) {
                  ::new (static_cast<void*>(p + i)) T();
            }
      }
      c09_note_heap_alloc(static_cast<const void*>(p), bytes, &hdr[0], &hdr[1]);
      return p;

}
template <typename T, bool Align>
inline void delete_var_heap_buffer(
    T* const p,
    const Eigen::Index size) noexcept {

      if (p == nullptr) {
            return;
      }
      static constexpr std::size_t header = Align ? 64 : 16;
      char* const raw = reinterpret_cast<char*>(p) - header;
      const std::uint64_t* const hdr = reinterpret_cast<const std::uint64_t*>(raw);
      c09_note_heap_free(static_cast<const void*>(p), hdr[0], hdr[1]);
      if constexpr (!std::is_trivially_destructible<T>::value) {
            for (Eigen::Index i = size; i-- > 0;) {
                  p[i].~T();
            }
      }
      give_back_the_heap_block_sized(
          raw,
          header + static_cast<std::size_t>(size) * sizeof(T),
          Align ? 1 : 0);

}
//// (a buffer of numbers may be lent while fewer than most_lent are lent in this evaluation)
inline bool a_buffer_can_be_lent() noexcept {

      kept_heap_blocks_of_the_thread* kept_blocks = kept_heap_blocks();
      if (kept_blocks == nullptr) return false;
      if (kept_blocks->n_lendings == kept_heap_blocks_of_the_thread::most_lent) return false;
      ++kept_blocks->n_lendings;
      return true;

}
//// a block of numbers an operation still reads, freed by its vector: kept until the next evaluation starts (every
//// lent buffer has its place, as no more are lent in an evaluation than the list holds)
inline void give_back_when_the_next_evaluation_starts(void* p,
                                                      const int aligned) noexcept {

      kept_heap_blocks_of_the_thread* kept_blocks = kept_heap_blocks();
      if (kept_blocks == nullptr) {
            drop_or_free_a_block(p);
            return;
      }
      if (kept_blocks->n_lent == kept_heap_blocks_of_the_thread::most_lent) return;
      kept_blocks->lent[kept_blocks->n_lent++] = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(p)
                                                                         | static_cast<std::uintptr_t>(aligned));

}
inline void give_back_the_lent_blocks() noexcept {

      kept_heap_blocks_of_the_thread* kept_blocks = kept_heap_blocks();
      if (kept_blocks == nullptr) return;
      while (kept_blocks->n_lent > 0) {
            const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(kept_blocks->lent[--kept_blocks->n_lent]);
            give_back_the_heap_block(reinterpret_cast<void*>(b & ~std::uintptr_t{1}), static_cast<int>(b & 1));
      }
      kept_blocks->n_lendings = 0;

}

}  // namespace auto_chunking
}  // namespace nico

////
//// ---- operator new and delete of the library's own code: its kept heap blocks (above) ----------------------------
////
//// (hidden: the library's own calls bind to them, every other library's to the heap's own)
__attribute__((weak)) void* operator new(std::size_t n) {

      nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
      void* p = nico::auto_chunking::heap_block_of(n, 0);
      if (p == nullptr) throw std::bad_alloc();
      return p;

}
__attribute__((weak)) void* operator new[](std::size_t n) {

      nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
      void* p = nico::auto_chunking::heap_block_of(n, 0);
      if (p == nullptr) throw std::bad_alloc();
      return p;

}
//// (the nothrow forms give no block, as the heap's do, where a block after the seal is an error)
__attribute__((weak)) void* operator new(std::size_t n,
                                         const std::nothrow_t&) noexcept {

      try {
            nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
            return nico::auto_chunking::heap_block_of(n, 0);
      } catch (...) {
            return nullptr;
      }

}
__attribute__((weak)) void* operator new[](std::size_t n,
                                           const std::nothrow_t&) noexcept {

      try {
            nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
            return nico::auto_chunking::heap_block_of(n, 0);
      } catch (...) {
            return nullptr;
      }

}
__attribute__((weak)) void operator delete(void* p) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void operator delete[](void* p) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void operator delete(void* p,
                                           std::size_t) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void operator delete[](void* p,
                                             std::size_t) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void operator delete(void* p,
                                           const std::nothrow_t&) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void operator delete[](void* p,
                                             const std::nothrow_t&) noexcept {

      nico::auto_chunking::give_back_the_heap_block(p, 0);

}
__attribute__((weak)) void* operator new(std::size_t n,
                                         std::align_val_t al) {

      const std::size_t a = static_cast<std::size_t>(al);
      nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
      void* p = a <= 64 ? nico::auto_chunking::heap_block_of(n, 1)
                        : std::aligned_alloc(a, n == 0 ? a : ((n + a - 1) & ~(a - 1)));
      if (p == nullptr) throw std::bad_alloc();
      return p;

}
__attribute__((weak)) void* operator new[](std::size_t n,
                                           std::align_val_t al) {

      const std::size_t a = static_cast<std::size_t>(al);
      nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
      void* p = a <= 64 ? nico::auto_chunking::heap_block_of(n, 1)
                        : std::aligned_alloc(a, n == 0 ? a : ((n + a - 1) & ~(a - 1)));
      if (p == nullptr) throw std::bad_alloc();
      return p;

}
__attribute__((weak)) void* operator new(std::size_t n,
                                         std::align_val_t al,
                                         const std::nothrow_t&) noexcept {

      const std::size_t a = static_cast<std::size_t>(al);
      try {
            nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
            return a <= 64 ? nico::auto_chunking::heap_block_of(n, 1)
                           : std::aligned_alloc(a, n == 0 ? a : ((n + a - 1) & ~(a - 1)));
      } catch (...) {
            return nullptr;
      }

}
__attribute__((weak)) void* operator new[](std::size_t n,
                                           std::align_val_t al,
                                           const std::nothrow_t&) noexcept {

      const std::size_t a = static_cast<std::size_t>(al);
      try {
            nico::auto_chunking::check_a_request_for_rule_0((n + 7) / 8, "a block of the library's operator new", false);
            return a <= 64 ? nico::auto_chunking::heap_block_of(n, 1)
                           : std::aligned_alloc(a, n == 0 ? a : ((n + a - 1) & ~(a - 1)));
      } catch (...) {
            return nullptr;
      }

}
__attribute__((weak)) void operator delete(void* p,
                                           std::align_val_t al) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__attribute__((weak)) void operator delete[](void* p,
                                             std::align_val_t al) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__attribute__((weak)) void operator delete(void* p,
                                           std::size_t,
                                           std::align_val_t al) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__attribute__((weak)) void operator delete[](void* p,
                                             std::size_t,
                                             std::align_val_t al) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__attribute__((weak)) void operator delete(void* p,
                                           std::align_val_t al,
                                           const std::nothrow_t&) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__attribute__((weak)) void operator delete[](void* p,
                                             std::align_val_t al,
                                             const std::nothrow_t&) noexcept {

      if (static_cast<std::size_t>(al) <= 64) nico::auto_chunking::give_back_the_heap_block(p, 1);
      else std::free(p);

}
__asm__(".hidden _Znwm\n\t.hidden _Znam\n\t.hidden _ZnwmRKSt9nothrow_t\n\t.hidden _ZnamRKSt9nothrow_t\n\t"
        ".hidden _ZdlPv\n\t.hidden _ZdaPv\n\t.hidden _ZdlPvm\n\t.hidden _ZdaPvm\n\t"
        ".hidden _ZdlPvRKSt9nothrow_t\n\t.hidden _ZdaPvRKSt9nothrow_t\n\t"
        ".hidden _ZnwmSt11align_val_t\n\t.hidden _ZnamSt11align_val_t\n\t"
        ".hidden _ZnwmSt11align_val_tRKSt9nothrow_t\n\t.hidden _ZnamSt11align_val_tRKSt9nothrow_t\n\t"
        ".hidden _ZdlPvSt11align_val_t\n\t.hidden _ZdaPvSt11align_val_t\n\t"
        ".hidden _ZdlPvmSt11align_val_t\n\t.hidden _ZdaPvmSt11align_val_t\n\t"
        ".hidden _ZdlPvSt11align_val_tRKSt9nothrow_t\n\t.hidden _ZdaPvSt11align_val_tRKSt9nothrow_t");

namespace Eigen {

template <int _Options>
class DenseStorage<stan::math::var_value<double>, -1, -1, 1, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr std::uintptr_t held_bit = 1;
      static constexpr std::uintptr_t heap_bit = 2;
      static constexpr std::uintptr_t view_bit = 4;
      static constexpr std::uintptr_t nuisance_bits = heap_bit | view_bit;
      static constexpr std::uintptr_t waiting = 1;

      mutable T* m_data;
      Index m_rows;

      static std::uintptr_t bits_of(const T* p) {

            return reinterpret_cast<std::uintptr_t>(p);

      }
      static bool is_held(const T* p) {

            return (bits_of(p) & held_bit) != 0;

      }
      static bool is_a_nuisance(const T* p) {

            return (bits_of(p) & 7) == nuisance_bits;

      }
      static T* elements_of(const T* p) {

            return reinterpret_cast<T*>(bits_of(p) & ~(heap_bit | view_bit));

      }
      static bool is_a_view(const T* p) {

            return (bits_of(p) & 7) == view_bit;

      }
      void make_the_buffer(const Index size) const {

            if (size <= 0) {
                  m_data = nullptr;
            } else if (::nico::auto_chunking::buffers_go_on_the_arena() || ::nico::auto_chunking::inside_a_chunk()) {
                  //// (during an evaluation or inside a chunk, at every size: the storage made once, never the heap;
                  ////  a size of at most 48 in its fixed bucket of 48, given back for the next)
                  m_data = ::nico::auto_chunking::vars_of_a_storage(size);
            } else {
                  m_data = reinterpret_cast<T*>(
                      bits_of(::nico::auto_chunking::new_var_heap_buffer<T, Align>(size)) | heap_bit);
            }

      }
      void free_the_buffer() {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            if ((bits_of(m_data) & 7) == heap_bit) {
                  nico::auto_chunking::delete_var_heap_buffer<T, Align>(elements_of(m_data), m_rows);
            } else if (m_data != nullptr && (bits_of(m_data) & 7) == 0) {
                  nico::auto_chunking::a_storage_lets_go_of_its_vars(elements_of(m_data), m_rows);
            } else if (m_data != nullptr && is_a_view(m_data)) {
                  //// (cut LB2: its own buffer lent to an operation (nico_lends_its_buffer) is let go of too, once; any
                  ////  other view is not the pool's own and is left as it is)
                  nico::auto_chunking::a_storage_lets_go_of_its_lent_vars(elements_of(m_data), m_rows);
            }
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_operation(nico_operation());
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            m_data = nullptr;

      }
      //// a reader: a declared vector's not-a-number vars; an operation's vars of all rows, made once
      const T* elements_for_a_reader() const {

            if (bits_of(m_data) == waiting) {
                  make_the_buffer(m_rows);
                  nico::auto_chunking::write_not_a_number(elements_of(m_data), m_rows);
                  return elements_of(m_data);
            }
            return nico::auto_chunking::whole_vars_of_the_operation(bits_of(m_data) >> 3);

      }
      //// a writer: the same, always in a buffer of its own (an operation's vars are shared by its holders)
      T* elements_for_a_writer() {

            if (bits_of(m_data) == waiting) {
                  make_the_buffer(m_rows);
                  nico::auto_chunking::write_not_a_number(elements_of(m_data), m_rows);
                  return elements_of(m_data);
            }
            const T* whole = nico::auto_chunking::whole_vars_of_the_operation(bits_of(m_data) >> 3);
            nico::auto_chunking::a_vector_lets_go_of_the_operation(bits_of(m_data) >> 3);
            make_the_buffer(m_rows);
            internal::smart_copy(whole, whole + m_rows, elements_of(m_data));
            return elements_of(m_data);

      }

 public:
      DenseStorage() : m_data(nullptr), m_rows(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert) : m_data(nullptr), m_rows(0) {}
      DenseStorage(Index size, Index rows, Index) : m_data(nullptr), m_rows(rows) {

            make_the_buffer(size);

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_rows(other.m_rows) {

            if (is_held(other.m_data) || is_a_nuisance(other.m_data)) {
                  m_data = other.m_data;
                  if (other.nico_holds_an_operation()) {
                        nico::auto_chunking::operation_is_shared(other.nico_operation());
                        nico::auto_chunking::a_vector_holds_the_operation(other.nico_operation());
                  }
            } else {
                  make_the_buffer(m_rows);
                  if (m_rows > 0) {
                        internal::smart_copy(elements_of(other.m_data), elements_of(other.m_data) + m_rows,
                                             elements_of(m_data));
                  }
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_rows(other.m_rows) {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(&other);
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            other.m_data = nullptr;
            other.m_rows = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(&other);
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            return *this;

      }
      ~DenseStorage() {

            free_the_buffer();

      }
      void swap(DenseStorage& other) {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(&other);
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);

      }
      Index rows(void) const EIGEN_NOEXCEPT { return m_rows; }
      static EIGEN_CONSTEXPR Index cols(void) { return 1; }
      void conservativeResize(Index size, Index rows, Index) {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            const T* old = data();
            const Index kept = numext::mini(size, m_rows);
            T* old_buffer = m_data;
            m_data = nullptr;
            make_the_buffer(size);
            if (kept > 0) internal::smart_copy(old, old + kept, elements_of(m_data));
            if ((bits_of(old_buffer) & 7) == heap_bit) {
                  nico::auto_chunking::delete_var_heap_buffer<T, Align>(
                      elements_of(old_buffer), m_rows);
            } else if (old_buffer != nullptr && (bits_of(old_buffer) & 7) == 0) {
                  //// (cut LB2: its old own buffer of the pool given back after the copy, as free_the_buffer gives it back;
                  ////  a view became an own buffer in data() above, which let go of a lent one)
                  nico::auto_chunking::a_storage_lets_go_of_its_vars(elements_of(old_buffer), m_rows);
            }
            m_rows = rows;

      }
      EIGEN_STRONG_INLINE void resize(Index size, Index rows, Index) {

            if (size != m_rows) {
                  free_the_buffer();
                  m_rows = rows;
                  if (size > 0 && nico::auto_chunking::buffer_can_wait(rows)) {
                        m_data = reinterpret_cast<T*>(waiting);
                  } else {
                        make_the_buffer(size);
                  }
            }
            m_rows = rows;

      }
      //// (a plain buffer, 0/2/4 in low 3 bits: its pointer at once, inline; 1/6 out of line)
      __attribute__((always_inline)) inline const T* data() const {

            const std::uintptr_t b = bits_of(m_data) & 7;
            if (__builtin_expect(((0x15u >> b) & 1u) != 0, 1)) return elements_of(m_data);
            return data_of_a_held_vector_for_a_reader();

      }
      __attribute__((always_inline)) inline T* data() {

            if (__builtin_expect((bits_of(m_data) & (held_bit | view_bit)) == 0, 1)) return elements_of(m_data);
            return data_of_a_view_or_a_held_vector_for_a_writer();

      }
      __attribute__((noinline)) const T* data_of_a_held_vector_for_a_reader() const {

            if (is_a_nuisance(m_data)) {
                  T* vals = nico::auto_chunking::values_of_a_nuisance_row(
                      nico_nuisance_position(), m_rows);
                  if (nico::auto_chunking::buffers_go_on_the_arena()
                      && !nico::auto_chunking::rows_are_cut(m_rows)) {
                        m_data = reinterpret_cast<T*>(bits_of(vals) | view_bit);
                  }
                  return vals;
            }
            return is_held(m_data) ? elements_for_a_reader() : elements_of(m_data);

      }
      __attribute__((noinline)) T* data_of_a_view_or_a_held_vector_for_a_writer() {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            if (is_a_nuisance(m_data)) {
                  const std::size_t pos = nico_nuisance_position();
                  make_the_buffer(m_rows);
                  if (m_rows > 0) nico::auto_chunking::fill_nuisance_values(elements_of(m_data), pos, m_rows);
                  return elements_of(m_data);
            }
            if (is_a_view(m_data)) {
                  //// (a writer of a view of the parameters' vars: a buffer of its own)
                  const T* viewed = elements_of(m_data);
                  make_the_buffer(m_rows);
                  internal::smart_copy(viewed, viewed + m_rows, elements_of(m_data));
                  //// (cut LB2: the viewed buffer, when it was its own lent to an operation, is let go of once, after the
                  ////  copy; it stays where it is for the operation)
                  nico::auto_chunking::a_storage_lets_go_of_its_lent_vars(const_cast<T*>(viewed), m_rows);
            }
            return is_held(m_data) ? elements_for_a_writer() : elements_of(m_data);

      }

      ////
      //// ---- Auto-chunking's own side -----------------------------------------------------------------------
      ////
      bool nico_holds_an_operation() const {

            return is_held(m_data) && bits_of(m_data) != waiting;

      }
      bool nico_waits() const {

            return bits_of(m_data) == waiting;

      }
      bool nico_is_a_nuisance() const {

            return is_a_nuisance(m_data);

      }
      std::size_t nico_nuisance_position() const {

            return bits_of(m_data) >> 3;

      }
      //// (its own buffer on the heap: made outside an evaluation, freed when the vector lets it go)
      bool nico_on_the_heap() const {

            return (bits_of(m_data) & 7) == heap_bit;

      }
      std::uintptr_t nico_operation() const {

            return bits_of(m_data) >> 3;

      }
      void nico_hold(const std::uintptr_t operation,
                     const Index rows) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>((operation << 3) | held_bit);
            m_rows = rows;
            nico::auto_chunking::a_vector_holds_the_operation(operation);

      }
      void nico_hold_nuisance(const std::size_t position,
                              const Index rows) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>((position << 3) | nuisance_bits);
            m_rows = rows;

      }
      //// (its buffer read by an operation from now on: the vector views it, so that a writer takes a buffer of
      ////  its own first and the operation's vars are never written; true when the buffer is one a view may
      ////  read: on the arena, or the parameters' own; a buffer on the heap is the vector's to free, not lent)
      bool nico_lends_its_buffer() const {

            if (is_held(m_data) || is_a_nuisance(m_data) || elements_of(m_data) == nullptr) return false;
            if ((bits_of(m_data) & view_bit) != 0) return true;
            if ((bits_of(m_data) & heap_bit) != 0) return false;
            m_data = reinterpret_cast<T*>(bits_of(m_data) | view_bit);
            return true;

      }
      //// the vector reads these vars where they are (the parameters' own: never written, never freed by it)
      void nico_view(const T* vars,
                     const Index rows) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>(bits_of(vars) | view_bit);
            m_rows = rows;

      }
      void nico_wait(const Index rows) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>(waiting);
            m_rows = rows;

      }

};

//// The storage of an Eigen column vector (or column array) of numbers: Eigen's own, its buffer on the tape's arena
//// while Stan's own body of a call auto-chunking did not take runs inside an evaluation, else a kept heap block,
//// marked by the second lowest bit. Same two members and the same 16 bytes as Eigen's own storage. A buffer an
//// operation reads (the third lowest bit) is never written: a writer takes a buffer of its own first, and a freed
//// one is given back when the next evaluation starts.
template <int _Options>
class DenseStorage<double, -1, -1, 1, _Options> {

      static constexpr int aligned = (_Options & DontAlign) == 0 ? 1 : 0;
      static constexpr std::uintptr_t heap_bit = 2;
      static constexpr std::uintptr_t lent_bit = 4;

      double* m_data;
      Index m_rows;

      static std::uintptr_t bits_of(const double* p) {

            return reinterpret_cast<std::uintptr_t>(p);

      }
      static double* elements_of(const double* p) {

            return reinterpret_cast<double*>(bits_of(p) & ~(heap_bit | lent_bit));

      }
      static double* heap_buffer_of(const Index size) {

            if (size <= 0) return nullptr;
            nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(size),
                                                            "the buffer of a vector of numbers", false);
            const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(size);
            void* p = nico::auto_chunking::heap_block_of(bytes, aligned);
            if (p == nullptr) throw std::bad_alloc();
            return reinterpret_cast<double*>(bits_of(static_cast<double*>(p)) | heap_bit);

      }
      static bool is_on_the_arena(const double* p) noexcept {

            return p != nullptr && (bits_of(p) & heap_bit) == 0;

      }
      static double* heap_copy_of(const double* p,
                                  const Index rows) {

            double* copy = heap_buffer_of(rows);
            if (rows > 0) {
                  internal::smart_copy(elements_of(p), elements_of(p) + rows, elements_of(copy));
            }
            return copy;

      }
      double* buffer_of(const Index size) const {

            if (size <= 0) return nullptr;
            if (nico::auto_chunking::numbers_go_on_the_arena_for(this)) {
                  return nico::auto_chunking::numbers_on_the_arena(size);
            }
            return heap_buffer_of(size);

      }
      static void free_of(
          double* p,
          const Index rows) {

            if ((bits_of(p) & heap_bit) == 0) {
                  return;
            }
            if ((bits_of(p) & lent_bit) != 0) {
                  ::nico::auto_chunking::give_back_when_the_next_evaluation_starts(
                      elements_of(p),
                      aligned);
            } else {
                  ::nico::auto_chunking::give_back_the_heap_block_sized(
                      elements_of(p),
                      static_cast<std::size_t>(rows) * sizeof(double),
                      aligned);
            }

      }

 public:
      DenseStorage() : m_data(nullptr), m_rows(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert) : m_data(nullptr), m_rows(0) {}
      DenseStorage(Index size, Index rows, Index) : m_data(buffer_of(size)), m_rows(rows) {}
      DenseStorage(const DenseStorage& other) : m_data(buffer_of(other.m_rows)), m_rows(other.m_rows) {

            if (m_rows > 0) {
                  internal::smart_copy(elements_of(other.m_data), elements_of(other.m_data) + m_rows,
                                       elements_of(m_data));
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  double* next = buffer_of(other.m_rows);
                  if (other.m_rows > 0) {
                        internal::smart_copy(elements_of(other.m_data),
                                             elements_of(other.m_data) + other.m_rows,
                                             elements_of(next));
                  }
                  free_of(m_data, m_rows);
                  m_data = next;
                  m_rows = other.m_rows;
            }
            return *this;

      }
      //// (noexcept: bad_alloc from heap_copy_of terminates)
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_rows(other.m_rows) {

            if (is_on_the_arena(m_data)
                && !nico::auto_chunking::in_the_evaluations_lifetime(this)) {
                  m_data = heap_copy_of(m_data, m_rows);
            }
            other.m_data = nullptr;
            other.m_rows = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            this->swap(other);
            return *this;

      }
      ~DenseStorage() {

            free_of(m_data, m_rows);

      }
      void swap(DenseStorage& other) noexcept {

            if (is_on_the_arena(other.m_data)
                && !nico::auto_chunking::in_the_evaluations_lifetime(this)) {
                  other.m_data = heap_copy_of(other.m_data, other.m_rows);
            }
            if (is_on_the_arena(m_data)
                && !nico::auto_chunking::in_the_evaluations_lifetime(&other)) {
                  m_data = heap_copy_of(m_data, m_rows);
            }
            std::swap(m_data, other.m_data);
            std::swap(m_rows, other.m_rows);

      }
      Index rows() const noexcept {

            return m_rows;

      }
      static Index cols() noexcept {

            return 1;

      }
      void conservativeResize(Index size,
                              Index rows,
                              Index) {

            if (size != m_rows) {
                  double* kept = buffer_of(size);
                  const Index n = size < m_rows ? size : m_rows;
                  if (n > 0) internal::smart_copy(elements_of(m_data), elements_of(m_data) + n, elements_of(kept));
                  free_of(m_data, m_rows);
                  m_data = kept;
            }
            m_rows = rows;

      }
      void resize(Index size,
                  Index rows,
                  Index) {

            if (size != m_rows) {
                  free_of(m_data, m_rows);
                  m_data = buffer_of(size);
            }
            m_rows = rows;

      }
      const double* data() const {

            return elements_of(m_data);

      }
      //// (numbers of its own: their pointer at once, inline; lent numbers: one call out of line)
      __attribute__((always_inline)) inline double* data() {

            if (__builtin_expect((bits_of(m_data) & lent_bit) == 0, 1)) return elements_of(m_data);
            return own_data_of_lent_numbers();

      }
      __attribute__((noinline)) double* own_data_of_lent_numbers() {

            double* own = buffer_of(m_rows);
            if (m_rows > 0) {
                  internal::smart_copy(elements_of(m_data), elements_of(m_data) + m_rows, elements_of(own));
            }
            free_of(m_data, m_rows);
            m_data = own;
            return elements_of(m_data);

      }
      //// (auto-chunking's side: an operation reads these numbers where they are until the evaluation ends)
      void nico_lend() const {

            const_cast<DenseStorage*>(this)->m_data = reinterpret_cast<double*>(bits_of(m_data) | lent_bit);

      }

};

//// The storage of an Eigen row vector of numbers, and of a column or row vector of integers: Eigen's own, its
//// buffer a kept heap block. Same two members and the same 16 bytes as Eigen's own storage.
template <typename Scalar,
          bool column,
          int _Options>
class nico_kept_vector_storage {

      static constexpr int aligned = (_Options & DontAlign) == 0 ? 1 : 0;

      Scalar* m_data;
      Index m_size;

      static Scalar* buffer_of(const Index size) {

            if (size <= 0) return nullptr;
            nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(size),
                                                            "the buffer of a kept vector or matrix of numbers", false);
            const std::size_t bytes = sizeof(Scalar) * static_cast<std::size_t>(size);
            void* p = nico::auto_chunking::heap_block_of(bytes, aligned);
            if (p == nullptr) throw std::bad_alloc();
            return static_cast<Scalar*>(p);

      }

 public:
      nico_kept_vector_storage() : m_data(nullptr), m_size(0) {}
      explicit nico_kept_vector_storage(internal::constructor_without_unaligned_array_assert)
          : m_data(nullptr), m_size(0) {}
      nico_kept_vector_storage(Index size,
                               Index,
                               Index)
          : m_data(buffer_of(size)), m_size(size) {}
      nico_kept_vector_storage(const nico_kept_vector_storage& other)
          : m_data(buffer_of(other.m_size)), m_size(other.m_size) {

            if (m_size > 0) internal::smart_copy(other.m_data, other.m_data + m_size, m_data);

      }
      nico_kept_vector_storage& operator=(const nico_kept_vector_storage& other) {

            if (this != &other) {
                  nico_kept_vector_storage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      nico_kept_vector_storage(nico_kept_vector_storage&& other) noexcept
          : m_data(other.m_data), m_size(other.m_size) {

            other.m_data = nullptr;
            other.m_size = 0;

      }
      nico_kept_vector_storage& operator=(nico_kept_vector_storage&& other) noexcept {

            std::swap(m_data, other.m_data);
            std::swap(m_size, other.m_size);
            return *this;

      }
      ~nico_kept_vector_storage() {

            nico::auto_chunking::give_back_the_heap_block(m_data, aligned);

      }
      void swap(nico_kept_vector_storage& other) {

            std::swap(m_data, other.m_data);
            std::swap(m_size, other.m_size);

      }
      Index rows() const noexcept {

            return column ? m_size : 1;

      }
      Index cols() const noexcept {

            return column ? 1 : m_size;

      }
      void conservativeResize(Index size,
                              Index,
                              Index) {

            if (size != m_size) {
                  Scalar* kept = buffer_of(size);
                  const Index n = size < m_size ? size : m_size;
                  if (n > 0) internal::smart_copy(m_data, m_data + n, kept);
                  nico::auto_chunking::give_back_the_heap_block(m_data, aligned);
                  m_data = kept;
            }
            m_size = size;

      }
      void resize(Index size,
                  Index,
                  Index) {

            if (size != m_size) {
                  nico::auto_chunking::give_back_the_heap_block(m_data, aligned);
                  m_data = buffer_of(size);
            }
            m_size = size;

      }
      const Scalar* data() const {

            return m_data;

      }
      Scalar* data() {

            return m_data;

      }

};
//// The storage of an Eigen matrix of numbers or of integers, both sizes dynamic: Eigen's own, its buffer a kept
//// heap block. Same three members and the same 24 bytes as Eigen's own storage.
template <typename Scalar,
          int _Options>
class nico_kept_matrix_storage {

      static constexpr int aligned = (_Options & DontAlign) == 0 ? 1 : 0;

      Scalar* m_data;
      Index m_rows;
      Index m_cols;

      static Scalar* buffer_of(const Index size) {

            if (size <= 0) return nullptr;
            nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(size),
                                                            "the buffer of a kept vector or matrix of numbers", false);
            const std::size_t bytes = sizeof(Scalar) * static_cast<std::size_t>(size);
            void* p = nico::auto_chunking::heap_block_of(bytes, aligned);
            if (p == nullptr) throw std::bad_alloc();
            return static_cast<Scalar*>(p);

      }

 public:
      nico_kept_matrix_storage() : m_data(nullptr), m_rows(0), m_cols(0) {}
      explicit nico_kept_matrix_storage(internal::constructor_without_unaligned_array_assert)
          : m_data(nullptr), m_rows(0), m_cols(0) {}
      nico_kept_matrix_storage(Index size,
                               Index rows,
                               Index cols)
          : m_data(buffer_of(size)), m_rows(rows), m_cols(cols) {}
      nico_kept_matrix_storage(const nico_kept_matrix_storage& other)
          : m_data(buffer_of(other.m_rows * other.m_cols)), m_rows(other.m_rows), m_cols(other.m_cols) {

            const Index n = m_rows * m_cols;
            if (n > 0) internal::smart_copy(other.m_data, other.m_data + n, m_data);

      }
      nico_kept_matrix_storage& operator=(const nico_kept_matrix_storage& other) {

            if (this != &other) {
                  nico_kept_matrix_storage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      nico_kept_matrix_storage(nico_kept_matrix_storage&& other) noexcept
          : m_data(other.m_data), m_rows(other.m_rows), m_cols(other.m_cols) {

            other.m_data = nullptr;
            other.m_rows = 0;
            other.m_cols = 0;

      }
      nico_kept_matrix_storage& operator=(nico_kept_matrix_storage&& other) noexcept {

            std::swap(m_data, other.m_data);
            std::swap(m_rows, other.m_rows);
            std::swap(m_cols, other.m_cols);
            return *this;

      }
      ~nico_kept_matrix_storage() {

            nico::auto_chunking::give_back_the_heap_block(m_data, aligned);

      }
      void swap(nico_kept_matrix_storage& other) {

            std::swap(m_data, other.m_data);
            std::swap(m_rows, other.m_rows);
            std::swap(m_cols, other.m_cols);

      }
      Index rows() const noexcept {

            return m_rows;

      }
      Index cols() const noexcept {

            return m_cols;

      }
      void conservativeResize(Index size,
                              Index rows,
                              Index cols) {

            const Index old_size = m_rows * m_cols;
            if (size != old_size) {
                  Scalar* kept = buffer_of(size);
                  const Index n = size < old_size ? size : old_size;
                  if (n > 0) internal::smart_copy(m_data, m_data + n, kept);
                  nico::auto_chunking::give_back_the_heap_block(m_data, aligned);
                  m_data = kept;
            }
            m_rows = rows;
            m_cols = cols;

      }
      void resize(Index size,
                  Index rows,
                  Index cols) {

            if (size != m_rows * m_cols) {
                  nico::auto_chunking::give_back_the_heap_block(m_data, aligned);
                  m_data = buffer_of(size);
            }
            m_rows = rows;
            m_cols = cols;

      }
      const Scalar* data() const {

            return m_data;

      }
      Scalar* data() {

            return m_data;

      }

};
template <int _Options>
class DenseStorage<double, -1, 1, -1, _Options>
    : public nico_kept_vector_storage<double, false, _Options> {

      using nico_kept_vector_storage<double, false, _Options>::nico_kept_vector_storage;

};
template <int _Options>
class DenseStorage<int, -1, -1, 1, _Options> : public nico_kept_vector_storage<int, true, _Options> {

      using nico_kept_vector_storage<int, true, _Options>::nico_kept_vector_storage;

};
template <int _Options>
class DenseStorage<int, -1, 1, -1, _Options> : public nico_kept_vector_storage<int, false, _Options> {

      using nico_kept_vector_storage<int, false, _Options>::nico_kept_vector_storage;

};
//// The storage of an Eigen column or row vector of complex autodiff variables, std::complex<var_value<double>> (its
//// two autodiff variables side by side, stan/math/rev/core/std_complex.hpp): Eigen's own, its buffer a kept heap block
//// checked by check_a_request_for_rule_0 as the kept vectors' are, or HELD AS ITS TWO PARTS: the operation of its real
//// parts and the operation of its imaginary parts (a chunked to_complex holds it so: stock's element
//// std::complex<var_value<double>>(re_i, im_i) copies the two autodiff variables, so each part of the result IS its
//// source's element), with no element made. get_real and get_imag read a held one as that part's operation; any other
//// reader of its elements stops by name (data() below), as a held column of autodiff variables made whole does. A held
//// one counts as a holder of both operations, as a held column of autodiff variables of its one (:1272, :1318, :1486).
//// (Scalar is std::complex<var_value<double>>, given by the two DenseStorage forms below: a template parameter, so
////  nothing here instantiates it before Stan's own specialization, rev/core/std_complex.hpp, is read)
template <typename Scalar,
          bool column,
          int _Options>
class nico_storage_of_a_vector_of_complex_vars {
      static constexpr int aligned = (_Options & DontAlign) == 0 ? 1 : 0;
      Scalar* m_data;
      Index m_size;
      std::uintptr_t m_real_part;
      std::uintptr_t m_imaginary_part;
      static Scalar* buffer_of(const Index size) {
            if (size <= 0) return nullptr;
            nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(size),
                                                            "the buffer of a vector of complex autodiff variables", false);
            void* p = nico::auto_chunking::heap_block_of(sizeof(Scalar) * static_cast<std::size_t>(size), aligned);
            if (p == nullptr) throw std::bad_alloc();
            Scalar* const first = static_cast<Scalar*>(p);
            for (Index i = 0; i < size; i++) new (first + i) Scalar();
            return first;
      }
      void let_go() {
            if (m_real_part != 0) {
                  nico::auto_chunking::a_vector_lets_go_of_the_operation(m_real_part);
                  nico::auto_chunking::a_vector_lets_go_of_the_operation(m_imaginary_part);
            } else {
                  nico::auto_chunking::give_back_the_heap_block(m_data, aligned);
            }
            m_data = nullptr;
            m_real_part = 0;
            m_imaginary_part = 0;
      }
 public:
      nico_storage_of_a_vector_of_complex_vars() : m_data(nullptr), m_size(0), m_real_part(0), m_imaginary_part(0) {}
      explicit nico_storage_of_a_vector_of_complex_vars(internal::constructor_without_unaligned_array_assert)
          : m_data(nullptr), m_size(0), m_real_part(0), m_imaginary_part(0) {}
      nico_storage_of_a_vector_of_complex_vars(Index size,
                                               Index,
                                               Index)
          : m_data(buffer_of(size)), m_size(size), m_real_part(0), m_imaginary_part(0) {}
      nico_storage_of_a_vector_of_complex_vars(const nico_storage_of_a_vector_of_complex_vars& other)
          : m_data(nullptr), m_size(other.m_size), m_real_part(other.m_real_part),
            m_imaginary_part(other.m_imaginary_part) {
            if (m_real_part != 0) {
                  nico::auto_chunking::a_vector_holds_the_operation(m_real_part);
                  nico::auto_chunking::a_vector_holds_the_operation(m_imaginary_part);
            } else {
                  m_data = buffer_of(m_size);
                  if (m_size > 0) internal::smart_copy(other.m_data, other.m_data + m_size, m_data);
            }
      }
      nico_storage_of_a_vector_of_complex_vars& operator=(const nico_storage_of_a_vector_of_complex_vars& other) {
            if (this != &other) {
                  nico_storage_of_a_vector_of_complex_vars tmp(other);
                  this->swap(tmp);
            }
            return *this;
      }
      nico_storage_of_a_vector_of_complex_vars(nico_storage_of_a_vector_of_complex_vars&& other) noexcept
          : m_data(other.m_data), m_size(other.m_size), m_real_part(other.m_real_part),
            m_imaginary_part(other.m_imaginary_part) {
            other.m_data = nullptr;
            other.m_size = 0;
            other.m_real_part = 0;
            other.m_imaginary_part = 0;
      }
      nico_storage_of_a_vector_of_complex_vars& operator=(nico_storage_of_a_vector_of_complex_vars&& other) noexcept {
            this->swap(other);
            return *this;
      }
      ~nico_storage_of_a_vector_of_complex_vars() {
            let_go();
      }
      void swap(nico_storage_of_a_vector_of_complex_vars& other) {
            std::swap(m_data, other.m_data);
            std::swap(m_size, other.m_size);
            std::swap(m_real_part, other.m_real_part);
            std::swap(m_imaginary_part, other.m_imaginary_part);
      }
      Index rows() const noexcept {
            return column ? m_size : 1;
      }
      Index cols() const noexcept {
            return column ? 1 : m_size;
      }
      void conservativeResize(Index size,
                              Index,
                              Index) {
            if (m_real_part != 0 && size != m_size) {
                  nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(m_size),
                                                                  "a resize of a complex vector held as its two parts",
                                                                  false);
            }
            if (size != m_size) {
                  Scalar* kept = buffer_of(size);
                  const Index n = size < m_size ? size : m_size;
                  if (n > 0 && m_data != nullptr) internal::smart_copy(m_data, m_data + n, kept);
                  let_go();
                  m_data = kept;
            }
            m_size = size;
      }
      void resize(Index size,
                  Index,
                  Index) {
            if (size != m_size || m_real_part != 0) {
                  let_go();
                  m_data = buffer_of(size);
            }
            m_size = size;
      }
      //// (the elements of a held one exist nowhere: a reader that asks for them is stopped by name, by
      ////  check_a_request_for_rule_0 of its size, as making it whole would be)
      const Scalar* data() const {
            if (m_real_part != 0) {
                  nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(m_size),
                                                                  "the elements of a complex vector held as its two parts",
                                                                  false);
            }
            return m_data;
      }
      Scalar* data() {
            if (m_real_part != 0) {
                  nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(m_size),
                                                                  "the elements of a complex vector held as its two parts",
                                                                  false);
            }
            return m_data;
      }
      //// (auto-chunking's side: the vector of size elements held as the operations of its real and imaginary parts)
      void nico_hold_the_two_parts(const std::uintptr_t real_part,
                                   const std::uintptr_t imaginary_part,
                                   const Index size) {
            nico::auto_chunking::a_vector_holds_the_operation(real_part);
            nico::auto_chunking::a_vector_holds_the_operation(imaginary_part);
            let_go();
            m_size = size;
            m_real_part = real_part;
            m_imaginary_part = imaginary_part;
      }
      std::uintptr_t nico_real_part() const {
            return m_real_part;
      }
      std::uintptr_t nico_imaginary_part() const {
            return m_imaginary_part;
      }
};
//// (the column and row forms: Eigen's three constructors forwarded to the storage above; copy, move and swap its own)
template <int _Options>
class DenseStorage<std::complex<stan::math::var_value<double>>, -1, -1, 1, _Options>
    : public nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, true, _Options> {

 public:
      DenseStorage()
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, true, _Options>() {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert c)
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, true, _Options>(c) {}
      DenseStorage(Index size,
                   Index rows,
                   Index cols)
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, true, _Options>(size, rows, cols) {}

};
template <int _Options>
class DenseStorage<std::complex<stan::math::var_value<double>>, -1, 1, -1, _Options>
    : public nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, false, _Options> {

 public:
      DenseStorage()
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, false, _Options>() {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert c)
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, false, _Options>(c) {}
      DenseStorage(Index size,
                   Index rows,
                   Index cols)
          : nico_storage_of_a_vector_of_complex_vars<std::complex<stan::math::var_value<double>>, false, _Options>(size, rows, cols) {}

};
template <int _Options>
class DenseStorage<double, -1, -1, -1, _Options>
    : public nico_kept_matrix_storage<double, _Options> {

      using nico_kept_matrix_storage<double, _Options>::nico_kept_matrix_storage;

};
template <int _Options>
class DenseStorage<int, -1, -1, -1, _Options> : public nico_kept_matrix_storage<int, _Options> {

      using nico_kept_matrix_storage<int, _Options>::nico_kept_matrix_storage;

};

//// The storage of an Eigen matrix of var, both sizes dynamic. A column-major matrix of cut rows, sized while an
//// evaluation runs, holds no element: its data pointer is the table of its columns on the tape's arena, its lowest
//// bit set, one entry per column (0: not yet written; else the operation the column holds, as a vector holds it).
//// A read or write of its elements makes the whole matrix once, on the arena. Every other matrix is Eigen's own,
//// its element buffer on the arena while an evaluation runs, else the heap's (the second lowest bit).
template <int _Options>
class DenseStorage<stan::math::var_value<double>, -1, -1, -1, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr bool column_major = (_Options & RowMajor) == 0;
      static constexpr std::uintptr_t columns_bit = 1;
      static constexpr std::uintptr_t rows_bit = 4;
      static constexpr std::uintptr_t heap_bit = 2;

      mutable T* m_data;
      Index m_rows;
      Index m_cols;

      static std::uintptr_t bits_of(const T* p) {

            return reinterpret_cast<std::uintptr_t>(p);

      }
      static T* elements_of(const T* p) {

            return reinterpret_cast<T*>(bits_of(p) & ~heap_bit);

      }
      //// (cut AM1: a cell of an array fill, its one word (number << 3) with both the columns and the rows bit, a pattern
      ////  no table or buffer ever has: a table's pointer is aligned to 8, so it carries one of the two bits only)
      static constexpr std::uintptr_t cell_bits = columns_bit | rows_bit;
      //// (cut E1: a matrix held whole, its one operation of rows x cols (number << 3) with the columns and the heap bit,
      ////  3: no buffer (0 or 2), table (1 or 4) or cell (5) has it. So each form is told by the low three bits together)
      static constexpr std::uintptr_t whole_bits = columns_bit | heap_bit;
      static constexpr std::uintptr_t form_bits = columns_bit | heap_bit | rows_bit;
      bool in_columns() const {

            return (bits_of(m_data) & form_bits) == columns_bit;

      }
      bool in_rows() const {

            return (bits_of(m_data) & form_bits) == rows_bit;

      }
      bool is_a_cell() const {

            return (bits_of(m_data) & form_bits) == cell_bits;

      }
      bool in_whole() const {

            return (bits_of(m_data) & form_bits) == whole_bits;

      }
      bool held() const {

            return in_columns() || in_rows();

      }
      std::uintptr_t* table() const {

            return reinterpret_cast<std::uintptr_t*>(bits_of(m_data) & ~(columns_bit | rows_bit));

      }
      //// (cut RP2 r1, p3: a matrix filled and completed holds the evaluation's mark in every view word; letting go of
      ////  its table by a free, a move, a swap or a resize takes its fill's entry with it. Every word is tested, as the
      ////  mark's own test needs only the number)
      void nico_lets_go_of_a_completed_fill_mark() const {

            //// (cut AF1 c (b): an active matrix fill's target need not be held yet; number 0 never meets the mark, so
            ////  only r1's test of the active fill's target acts)
            nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, 0);
            if (!held()) return;
            const Index words = in_rows() ? m_rows : m_cols;
            std::uintptr_t last_number = 0;
            for (Index w = 0; w < words; w++) {
                  const std::uintptr_t number = table()[w] >> 3;
                  if (number != 0 && number != last_number) {
                        nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, number);
                        last_number = number;
                  }
            }

      }
      void make_the_buffer(const Index size) const {

            if (size <= 0) {
                  m_data = nullptr;
            } else if (::nico::auto_chunking::buffers_go_on_the_arena() || ::nico::auto_chunking::inside_a_chunk()) {
                  //// (during an evaluation or inside a chunk, at every size: the storage made once, never the heap;
                  ////  a size of at most 48 in its fixed bucket of 48, given back for the next)
                  m_data = ::nico::auto_chunking::vars_of_a_storage(size);
            } else {
                  m_data = reinterpret_cast<T*>(
                      bits_of(::nico::auto_chunking::new_var_heap_buffer<T, Align>(size)) | heap_bit);
            }

      }
      void free_the_buffer() {

            nico_lets_go_of_a_completed_fill_mark();
            //// (cut AM1: a cell owns no elements: its word is let go of; cut E1: nor does a matrix held whole)
            if (is_a_cell() || in_whole()) {
                  m_data = nullptr;
                  return;
            }
            if (!held() && (bits_of(m_data) & heap_bit) != 0) {
                  nico::auto_chunking::delete_var_heap_buffer<T, Align>(
                      elements_of(m_data), m_rows * m_cols);
            } else if (m_data != nullptr && !held()) {
                  nico::auto_chunking::a_storage_lets_go_of_its_vars(elements_of(m_data), m_rows * m_cols);
            }
            m_data = nullptr;

      }
      void make_the_columns(const Index cols) {

            m_data = reinterpret_cast<T*>(bits_of(reinterpret_cast<const T*>(
                                                    nico::auto_chunking::columns_on_the_arena(cols)))
                                          | columns_bit);

      }
      void make_the_rows(const Index rows) {

            m_data = reinterpret_cast<T*>(bits_of(reinterpret_cast<const T*>(
                                                    nico::auto_chunking::columns_on_the_arena(rows)))
                                          | rows_bit);

      }
      //// a reader or a writer of the elements: the whole matrix, made once
      __attribute__((noinline)) T* whole() const {

            //// (cut AM1: a cell of an array fill is never read element by element: its rows are the fill's)
            if (is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) was read element by element before the fill closed");
            }
            T* x = nico::auto_chunking::vars_of_a_storage(m_rows * m_cols);
            //// (cut E1: a matrix held whole takes its one operation's rows x cols vars, made once in the evaluation,
            ////  copied into its own storage, so a free lets go of its own vars only)
            if (in_whole()) {
                  const T* const of_the_operation = nico::auto_chunking::whole_vars_of_the_operation(bits_of(m_data) >> 3);
                  internal::smart_copy(of_the_operation, of_the_operation + m_rows * m_cols, x);
            } else if (in_rows()) {
                  nico::auto_chunking::make_the_rows_whole(x, table(), m_rows, m_cols);
            } else {
                  nico::auto_chunking::make_the_columns_whole(x, table(), m_rows, m_cols);
            }
            m_data = x;
            return x;

      }

 public:
      DenseStorage() : m_data(nullptr), m_rows(0), m_cols(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert)
          : m_data(nullptr), m_rows(0), m_cols(0) {}
      DenseStorage(Index size, Index rows, Index cols) : m_data(nullptr), m_rows(rows), m_cols(cols) {

            if (column_major && size > 0 && rows > 0 && cols > rows
                && nico::auto_chunking::buffer_can_wait(cols)) {
                  make_the_rows(rows);
            } else if (column_major && size > 0 && cols > 0
                       && nico::auto_chunking::columns_can_wait(rows)) {
                  make_the_columns(cols);
            } else {
                  make_the_buffer(size);
            }

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_rows(other.m_rows), m_cols(other.m_cols) {

            //// (cut AM1: a cell of an array fill is never copied before its fill closes)
            if (other.is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) was copied before the fill closed");
            }
            //// (cut E1: a matrix held whole: its one word, its operation shared, as a held vector's copy)
            if (other.in_whole()) {
                  m_data = other.m_data;
                  nico::auto_chunking::operation_is_shared(bits_of(m_data) >> 3);
                  return;
            }
            if (other.held()) {
                  const Index count = other.in_rows() ? m_rows : m_cols;
                  if (other.in_rows()) make_the_rows(count);
                  else make_the_columns(count);
                  for (Index j = 0; j < count; j++) {
                        const std::uintptr_t entry = other.table()[j];
                        table()[j] = entry;
                        if ((entry >> 3) != 0) nico::auto_chunking::operation_is_shared(entry >> 3);
                  }
            } else {
                  make_the_buffer(m_rows * m_cols);
                  if (m_rows * m_cols > 0) {
                        internal::smart_copy(elements_of(other.m_data), elements_of(other.m_data) + m_rows * m_cols,
                                             elements_of(m_data));
                  }
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_rows(other.m_rows), m_cols(other.m_cols) {

            other.nico_lets_go_of_a_completed_fill_mark();
            other.m_data = nullptr;
            other.m_rows = 0;
            other.m_cols = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            nico_lets_go_of_a_completed_fill_mark();
            other.nico_lets_go_of_a_completed_fill_mark();
            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            numext::swap(m_cols, other.m_cols);
            return *this;

      }
      ~DenseStorage() {

            free_the_buffer();

      }
      void swap(DenseStorage& other) {

            nico_lets_go_of_a_completed_fill_mark();
            other.nico_lets_go_of_a_completed_fill_mark();
            numext::swap(m_data, other.m_data);
            numext::swap(m_rows, other.m_rows);
            numext::swap(m_cols, other.m_cols);

      }
      Index rows(void) const EIGEN_NOEXCEPT { return m_rows; }
      Index cols(void) const EIGEN_NOEXCEPT { return m_cols; }
      void conservativeResize(Index size, Index rows, Index cols) {

            nico_lets_go_of_a_completed_fill_mark();
            const T* old = data();
            const Index kept = numext::mini(size, m_rows * m_cols);
            T* old_buffer = m_data;
            m_data = nullptr;
            make_the_buffer(size);
            if (kept > 0) internal::smart_copy(old, old + kept, elements_of(m_data));
            //// (cut E1: a plain heap buffer only, its form bits 2; a whole word also carries the heap bit, and data()
            ////  above has already made it a plain buffer of the pool)
            if ((bits_of(old_buffer) & form_bits) == heap_bit) {
                  nico::auto_chunking::delete_var_heap_buffer<T, Align>(
                      elements_of(old_buffer), m_rows * m_cols);
            }
            m_rows = rows;
            m_cols = cols;

      }
      EIGEN_STRONG_INLINE void resize(Index size, Index rows, Index cols) {

            if (size != m_rows * m_cols || ((held() || in_whole()) && (rows != m_rows || cols != m_cols))) {
                  free_the_buffer();
                  if (column_major && size > 0 && rows > 0 && cols > rows
                      && nico::auto_chunking::buffer_can_wait(cols)) {
                        make_the_rows(rows);
                  } else if (column_major && size > 0 && cols > 0
                             && nico::auto_chunking::columns_can_wait(rows)) {
                        make_the_columns(cols);
                  } else {
                        make_the_buffer(size);
                  }
            }
            m_rows = rows;
            m_cols = cols;

      }
      __attribute__((always_inline)) inline const T* data() const {

            //// (cut AM1: a plain buffer only; a table or a cell goes to whole(), which stops by name for a cell)
            if (__builtin_expect((bits_of(m_data) & cell_bits) == 0, 1)) return elements_of(m_data);
            return whole();

      }
      __attribute__((always_inline)) inline T* data() {

            if (__builtin_expect((bits_of(m_data) & cell_bits) == 0, 1)) return elements_of(m_data);
            return whole();

      }

      ////
      //// ---- Auto-chunking's own side ------------------------------------------------------------------------------------
      ////
      bool nico_in_columns() const {

            return in_columns();

      }
      //// (cut AM1: a matrix of an array fill holds one word of the fill (the 2-d array form's handle word), rows x cols;
      ////  no element of it is read, copied or waited on until the fill closes, each a stop by name)
      void nico_hold_cell(const std::uintptr_t word,
                          const Index rows,
                          const Index cols) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>((word << 3) | cell_bits);
            m_rows = rows;
            m_cols = cols;

      }
      bool nico_is_a_cell() const {

            return is_a_cell();

      }
      std::uintptr_t nico_cell() const {

            return bits_of(m_data) >> 3;

      }
      bool nico_in_rows() const {

            return in_rows();

      }
      std::uintptr_t nico_operation_of_the_row(const Index i) const {

            return table()[i] >> 3;

      }
      void nico_hold_the_row(const Index i,
                             const std::uintptr_t operation) {

            table()[i] = (operation << 3) | 1;

      }
      void nico_wait_in_rows(const Index rows,
                             const Index cols) {

            //// (cut AM1: a cell of an array fill is never made to wait: its rows are the fill's)
            if (is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) was made to wait in rows");
            }
            free_the_buffer();
            m_rows = rows;
            m_cols = cols;
            make_the_rows(rows);

      }
      //// the operation column j holds, 0 when none
      std::uintptr_t nico_operation_of_the_column(const Index j) const {

            return table()[j] >> 3;

      }
      const std::uintptr_t* nico_table() const {

            return table();

      }
      void nico_hold_the_column(const Index j,
                                const std::uintptr_t operation) {

            table()[j] = (operation << 3) | 1;

      }
      void nico_wait(const Index rows,
                     const Index cols) {

            //// (cut AM1: a cell of an array fill is never made to wait)
            if (is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) was made to wait");
            }
            free_the_buffer();
            m_rows = rows;
            m_cols = cols;
            make_the_columns(cols);

      }
      //// (cut E1: a matrix held whole, rows x cols elements of one operation, column-major; made only for a matrix of
      ////  min(49, chunk_size) elements or more with no side cut, so never of size 0)
      bool nico_holds_the_whole() const {

            return in_whole();

      }
      std::uintptr_t nico_operation_of_the_whole() const {

            return bits_of(m_data) >> 3;

      }
      void nico_wait_whole(const Index rows,
                           const Index cols,
                           const std::uintptr_t operation) {

            if (is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) was made to wait whole");
            }
            //// (the held number, the operation + 1, as every hold takes it: 0 would name pool[-1])
            if (operation == 0) {
                  throw std::logic_error("auto-chunking: a matrix was made to wait whole on no operation (number 0)");
            }
            free_the_buffer();
            m_rows = rows;
            m_cols = cols;
            m_data = reinterpret_cast<T*>((operation << 3) | whole_bits);

      }
      void nico_copy_the_columns(const DenseStorage& other) {

            if (this == &other) return;
            //// (cut AM1: a cell's columns are the fill's, never copied, from it or over it)
            if (is_a_cell() || other.is_a_cell()) {
                  throw std::runtime_error("auto-chunking: a matrix of an array fill (a cell) had its columns copied");
            }
            free_the_buffer();
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            //// (cut E1: a matrix held whole has no table: its one word, its operation shared)
            if (other.in_whole()) {
                  m_data = other.m_data;
                  nico::auto_chunking::operation_is_shared(bits_of(m_data) >> 3);
                  return;
            }
            const Index count = other.in_rows() ? m_rows : m_cols;
            if (other.in_rows()) make_the_rows(count);
            else make_the_columns(count);
            for (Index j = 0; j < count; j++) table()[j] = other.table()[j];

      }

};

//// A row holds its connected operation or nuisance offset; other rows keep their element buffer.
template <int _Options>
class DenseStorage<stan::math::var_value<double>, -1, 1, -1, _Options> {

      using T = stan::math::var_value<double>;
      static constexpr bool Align = (_Options & DontAlign) == 0;
      static constexpr std::uintptr_t heap_bit = 2;
      static constexpr std::uintptr_t nuisance_bit = 1;
      static constexpr std::uintptr_t operation_bit = 4;
      static constexpr std::uintptr_t waiting = operation_bit;

      mutable T* m_data;
      Index m_cols;

      static bool on_the_heap(const T* p) {

            return (reinterpret_cast<std::uintptr_t>(p) & heap_bit) != 0;

      }
      static T* elements_of(const T* p) {

            return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) & ~heap_bit);

      }
      void make_the_buffer(const Index size) const {

            if (size <= 0) {
                  m_data = nullptr;
            } else if (::nico::auto_chunking::buffers_go_on_the_arena() || ::nico::auto_chunking::inside_a_chunk()) {
                  //// (during an evaluation or inside a chunk, at every size: the storage made once, never the heap;
                  ////  a size of at most 48 in its fixed bucket of 48, given back for the next)
                  m_data = ::nico::auto_chunking::vars_of_a_storage(size);
            } else {
                  m_data = reinterpret_cast<T*>(
                      reinterpret_cast<std::uintptr_t>(
                          ::nico::auto_chunking::new_var_heap_buffer<T, Align>(size))
                      | heap_bit);
            }

      }
      void free_the_buffer() {

            ::nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            if (!nico_is_a_nuisance_row() && !nico_holds_an_operation() && !nico_waits()) {
                  if (on_the_heap(m_data)) {
                        ::nico::auto_chunking::delete_var_heap_buffer<T, Align>(
                            elements_of(m_data),
                            m_cols);
                  } else if (m_data != nullptr) {
                        ::nico::auto_chunking::a_storage_lets_go_of_its_vars(
                            elements_of(m_data),
                            m_cols);
                  }
            }
            //// (cut RV2 (c): a row vector that held an operation lets go of it as a column does, so a fill's target or
            ////  the completed-fill mark at this address is forgotten (r1, AF1 c))
            if (nico_holds_an_operation()) {
                  ::nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            m_data = nullptr;

      }

 public:
      DenseStorage() : m_data(nullptr), m_cols(0) {}
      explicit DenseStorage(internal::constructor_without_unaligned_array_assert) : m_data(nullptr), m_cols(0) {}
      DenseStorage(Index size, Index, Index cols) : m_data(nullptr), m_cols(cols) {

            if (nico::auto_chunking::buffer_can_wait(cols)) m_data = reinterpret_cast<T*>(waiting);
            else make_the_buffer(size);

      }
      DenseStorage(const DenseStorage& other) : m_data(nullptr), m_cols(other.m_cols) {

            if (other.nico_is_a_nuisance_row() || other.nico_holds_an_operation() || other.nico_waits()) {
                  m_data = other.m_data;
                  if (other.nico_holds_an_operation()) {
                        nico::auto_chunking::operation_is_shared(other.nico_operation());
                  }
                  return;
            }
            make_the_buffer(m_cols);
            if (m_cols > 0) {
                  internal::smart_copy(elements_of(other.m_data), elements_of(other.m_data) + m_cols,
                                       elements_of(m_data));
            }

      }
      DenseStorage& operator=(const DenseStorage& other) {

            if (this != &other) {
                  DenseStorage tmp(other);
                  this->swap(tmp);
            }
            return *this;

      }
      DenseStorage(DenseStorage&& other) noexcept : m_data(other.m_data), m_cols(other.m_cols) {

            //// (cut RV2 (c): moved from, the old address lets go of its operation, as the column's)
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            other.m_data = nullptr;
            other.m_cols = 0;

      }
      DenseStorage& operator=(DenseStorage&& other) noexcept {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(&other);
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            numext::swap(m_data, other.m_data);
            numext::swap(m_cols, other.m_cols);
            return *this;

      }
      ~DenseStorage() {

            free_the_buffer();

      }
      void swap(DenseStorage& other) {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(&other);
            //// (cut RV2 (c): both addresses let go of their operations before the swap, as the column's)
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            if (other.nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(&other, other.nico_operation());
            }
            numext::swap(m_data, other.m_data);
            numext::swap(m_cols, other.m_cols);

      }
      static EIGEN_CONSTEXPR Index rows(void) { return 1; }
      Index cols(void) const EIGEN_NOEXCEPT { return m_cols; }
      void conservativeResize(Index size, Index, Index cols) {

            //// (cut RV2 (c): a held operation let go of first, as the column's)
            if (nico_holds_an_operation()) {
                  nico::auto_chunking::a_vector_lets_go_of_the_completed_fill_mark(this, nico_operation());
            }
            (void)data();
            T* old = m_data;
            const Index kept = numext::mini(size, m_cols);
            make_the_buffer(size);
            if (kept > 0) internal::smart_copy(elements_of(old), elements_of(old) + kept, elements_of(m_data));
            if (on_the_heap(old)) {
                  nico::auto_chunking::delete_var_heap_buffer<T, Align>(elements_of(old), m_cols);
            }
            m_cols = cols;

      }
      EIGEN_STRONG_INLINE void resize(Index size, Index, Index cols) {

            if (size != m_cols) {
                  free_the_buffer();
                  if (nico::auto_chunking::buffer_can_wait(cols)) m_data = reinterpret_cast<T*>(waiting);
                  else make_the_buffer(size);
            }
            m_cols = cols;

      }
      //// (a plain buffer, none of the bits of a nuisance row or an operation or waiting: its pointer at once,
      ////  inline; else one call out of line)
      __attribute__((always_inline)) inline const T* data() const {

            if (__builtin_expect((reinterpret_cast<std::uintptr_t>(m_data) & (nuisance_bit | operation_bit)) == 0,
                                 1)) {
                  return elements_of(m_data);
            }
            return data_of_a_row_that_is_not_plain_for_a_reader();

      }
      __attribute__((always_inline)) inline T* data() {

            if (__builtin_expect((reinterpret_cast<std::uintptr_t>(m_data) & (nuisance_bit | operation_bit)) == 0,
                                 1)) {
                  return elements_of(m_data);
            }
            return data_of_a_row_that_is_not_plain_for_a_writer();

      }
      __attribute__((noinline)) const T* data_of_a_row_that_is_not_plain_for_a_reader() const {

            if (nico_waits()) {
                  make_the_buffer(m_cols);
                  nico::auto_chunking::write_not_a_number(elements_of(m_data), m_cols);
            } else if (nico_holds_an_operation()) {
                  return nico::auto_chunking::whole_vars_of_the_operation(nico_operation());
            } else if (nico_is_a_nuisance_row()) {
                  return nico::auto_chunking::values_of_a_nuisance_row(nico_nuisance_position(), m_cols);
            }
            return elements_of(m_data);

      }
      __attribute__((noinline)) T* data_of_a_row_that_is_not_plain_for_a_writer() {

            nico::auto_chunking::invalidate_nuisance_row_array_if_hit(this);
            if (nico_holds_an_operation() || nico_is_a_nuisance_row()) {
                  const T* source = static_cast<const DenseStorage&>(*this).data();
                  make_the_buffer(m_cols);
                  if (m_cols > 0) internal::smart_copy(source, source + m_cols, elements_of(m_data));
            } else {
                  (void)static_cast<const DenseStorage&>(*this).data();
            }
            return elements_of(m_data);

      }
      bool nico_holds_an_operation() const {

            return !nico_waits() && (reinterpret_cast<std::uintptr_t>(m_data) & operation_bit) != 0;

      }
      bool nico_waits() const {

            return reinterpret_cast<std::uintptr_t>(m_data) == waiting;

      }
      bool nico_on_the_heap() const {

            return !nico_waits() && !nico_holds_an_operation() && !nico_is_a_nuisance_row() && on_the_heap(m_data);

      }
      void nico_wait(const Index cols) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>(waiting);
            m_cols = cols;

      }
      std::uintptr_t nico_operation() const {

            return reinterpret_cast<std::uintptr_t>(m_data) >> 3;

      }
      void nico_hold(const std::uintptr_t operation,
                     const Index cols) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>((operation << 3) | operation_bit);
            m_cols = cols;

      }
      bool nico_is_a_nuisance_row() const {

            return (reinterpret_cast<std::uintptr_t>(m_data) & nuisance_bit) != 0;

      }
      std::size_t nico_nuisance_position() const {

            return reinterpret_cast<std::uintptr_t>(m_data) >> 3;

      }
      void nico_hold_nuisance_row(const std::size_t position,
                                 const Index cols) {

            free_the_buffer();
            m_data = reinterpret_cast<T*>((position << 3) | nuisance_bit);
            m_cols = cols;

      }

};

namespace internal {

//// A row assignment preserves its connected operation or nuisance descriptor.
template <>
struct Assignment<Matrix<stan::math::var_value<double>, 1, -1>, Matrix<stan::math::var_value<double>, 1, -1>,
                  assign_op<stan::math::var_value<double>, stan::math::var_value<double>>, Dense2Dense, void> {

      using storage_t = DenseStorage<stan::math::var_value<double>, -1, 1, -1, RowMajor>;
      template <typename D, typename S, typename F>
      static void run(D& dst,
                      const S& src,
                      const F& func) {

            const storage_t& s = reinterpret_cast<const storage_t&>(src);
            if (s.nico_waits()) {
                  reinterpret_cast<storage_t&>(dst).nico_wait(src.cols());
                  return;
            }
            if (s.nico_holds_an_operation()) {
                  nico::auto_chunking::operation_is_shared(s.nico_operation());
                  reinterpret_cast<storage_t&>(dst).nico_hold(s.nico_operation(), src.cols());
                  return;
            }
            if (s.nico_is_a_nuisance_row()) {
                  reinterpret_cast<storage_t&>(dst).nico_hold_nuisance_row(s.nico_nuisance_position(),
                                                                          src.cols());
                  return;
            }
            call_dense_assignment_loop(dst, src, func);

      }

};

//// (a vector held by an operation, assigned: the other vector holds the same operation, no element made)
template <>
struct Assignment<Matrix<stan::math::var_value<double>, -1, 1>, Matrix<stan::math::var_value<double>, -1, 1>,
                  assign_op<stan::math::var_value<double>, stan::math::var_value<double>>, Dense2Dense, void> {

      template <typename D, typename S, typename F>
      static void run(D& dst,
                      const S& src,
                      const F& func) {

            if (nico::auto_chunking::full_eigen_assignment_is_taken(dst, src)) return;
            call_dense_assignment_loop(dst, src, func);

      }

};

//// (a declaration, Constant(rows, not a number), of cut rows: the vector waits for its buffer)
template <typename S, typename M, int R, int C>
struct Assignment<Matrix<stan::math::var_value<double>, R, C>,
                  CwiseNullaryOp<scalar_constant_op<S>, M>,
                  assign_op<stan::math::var_value<double>, S>, Dense2Dense,
                  std::enable_if_t<(std::is_arithmetic<S>::value
                                     || std::is_same<S, stan::math::var_value<double>>::value)
                                    && ((R == -1 && C == 1 && M::ColsAtCompileTime == 1)
                                        || (R == 1 && C == -1 && M::RowsAtCompileTime == 1))>> {

      using storage_t = DenseStorage<stan::math::var_value<double>, -1, R, C, R == 1 ? RowMajor : 0>;
      template <typename D, typename Source, typename F>
      static void run(D& dst,
                      const Source& src,
                      const F& func) {

            const auto& constant = src.functor()();
            if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                  const bool waits = nico::auto_chunking::buffer_can_wait(src.size());
                  if (constant.val() != constant.val() && waits) {
                        reinterpret_cast<storage_t&>(dst).nico_wait(src.size());
                        return;
                  }
            }
            if (nico::auto_chunking::hold_a_constant_vector(dst, constant, src.size())) return;
            if (nico::auto_chunking::full_eigen_assignment_is_taken(dst, src)) return;
            call_dense_assignment_loop(dst, src, func);

      }

};

//// (a matrix of held columns assigned: the other matrix holds the same columns, no element made)
template <>
struct Assignment<Matrix<stan::math::var_value<double>, -1, -1>, Matrix<stan::math::var_value<double>, -1, -1>,
                  assign_op<stan::math::var_value<double>, stan::math::var_value<double>>, Dense2Dense, void> {

      using storage_t = DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      template <typename D, typename S, typename F>
      static void run(D& dst,
                      const S& src,
                      const F& func) {

            const storage_t& s = reinterpret_cast<const storage_t&>(src);
            if (s.nico_in_columns() && nico::auto_chunking::clone_gp_matrix_if_tagged(dst, src)) {
                  return;
            }
            if (s.nico_in_columns() || s.nico_in_rows()) {
                  reinterpret_cast<storage_t&>(dst).nico_copy_the_columns(s);
                  return;
            }
            call_dense_assignment_loop(dst, src, func);

      }

};

//// (a declaration, Constant(rows, cols, not a number), of cut rows: the matrix's columns wait)
template <typename S, typename M>
struct Assignment<Matrix<stan::math::var_value<double>, -1, -1>,
                  CwiseNullaryOp<scalar_constant_op<S>, M>,
                  assign_op<stan::math::var_value<double>, S>, Dense2Dense,
                  std::enable_if_t<std::is_arithmetic<S>::value
                                   || std::is_same<S, stan::math::var_value<double>>::value>> {

      template <typename D, typename Source, typename F>
      static void run(D& dst,
                      const Source& src,
                      const F& func) {

            const auto& constant = src.functor()();
            if constexpr (std::is_same<S, stan::math::var_value<double>>::value) {
                  if (constant.val() != constant.val() && src.rows() > 0 && src.cols() > 0) {
                        using st = DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
                        const bool in_rows = src.cols() > src.rows()
                            && nico::auto_chunking::buffer_can_wait(src.cols());
                        if (in_rows) {
                              reinterpret_cast<st&>(dst).nico_wait_in_rows(src.rows(), src.cols());
                              return;
                        }
                        if (nico::auto_chunking::columns_can_wait(src.rows())) {
                              reinterpret_cast<st&>(dst).nico_wait(src.rows(), src.cols());
                              return;
                        }
                  }
            }
            if (nico::auto_chunking::hold_a_constant_matrix(dst, constant, src.rows(), src.cols())) return;
            call_dense_assignment_loop(dst, src, func);

      }

};

//// A write into a matrix of var goes through the matrix's own writer. Eigen's evaluator of an assignment's
//// destination is made from a const reference, so it holds the reader's pointer; a vector held by an operation
//// gives its reader the operation's vars, which every holder of the operation reads, and a write there would
//// change them all. The writer gives the vector a buffer of its own first.
template <typename P>
struct evaluator_of_a_plain_object_of_var : evaluator<PlainObjectBase<P>> {

      using XprType = P;
      P* m_object;

      evaluator_of_a_plain_object_of_var() : m_object(nullptr) {}
      explicit evaluator_of_a_plain_object_of_var(const P& m)
          : evaluator<PlainObjectBase<P>>(m), m_object(const_cast<P*>(&m)) {}
      stan::math::var_value<double>& coeffRef(const Index row,
                                              const Index col) {

            return P::IsRowMajor ? m_object->data()[row * m_object->outerStride() + col]
                                 : m_object->data()[row + col * m_object->outerStride()];

      }
      stan::math::var_value<double>& coeffRef(const Index index) {

            return m_object->data()[index];

      }

};
template <int R, int C, int O, int MR, int MC>
struct evaluator<Matrix<stan::math::var_value<double>, R, C, O, MR, MC>>
    : evaluator_of_a_plain_object_of_var<Matrix<stan::math::var_value<double>, R, C, O, MR, MC>> {

      using evaluator_of_a_plain_object_of_var<
            Matrix<stan::math::var_value<double>, R, C, O, MR, MC>>::evaluator_of_a_plain_object_of_var;

};
template <int R, int C, int O, int MR, int MC>
struct evaluator<Array<stan::math::var_value<double>, R, C, O, MR, MC>>
    : evaluator_of_a_plain_object_of_var<Array<stan::math::var_value<double>, R, C, O, MR, MC>> {

      using evaluator_of_a_plain_object_of_var<
            Array<stan::math::var_value<double>, R, C, O, MR, MC>>::evaluator_of_a_plain_object_of_var;

};

//// Dynamic BLAS-3 GEMM/SYRK/TRSM/TRMM panel buffers exceeding EIGEN_STACK_ALLOCATION_LIMIT come from the
//// thread's kept 64-byte-aligned heap blocks rather than calling Eigen::internal::aligned_malloc per kernel.
template <int StorageOrder, int MaxRows, int MaxCols, int MaxDepth, int KcFactor>
class gemm_blocking_space<StorageOrder, double, double, MaxRows, MaxCols, MaxDepth, KcFactor, false>
    : public level3_blocking<double, double> {

      enum { Transpose = (StorageOrder == RowMajor) };
      Index m_sizeA;
      Index m_sizeB;
      //// (a panel carved from the store of the evaluation: never given back to the heap)
      bool m_blockA_in_the_store = false;
      bool m_blockB_in_the_store = false;

      static double* take_panel(const Index elems,
                                bool& in_the_store) {

            in_the_store = false;
            if (elems <= 0) return nullptr;
            //// (while an evaluation runs, the panel is a block of the store of the evaluation, the workspace made once,
            ////  64-byte aligned as every block of it is)
            if (nico::auto_chunking::evaluation_runs()) {
                  in_the_store = true;
                  return nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(elems));
            }
            nico::auto_chunking::check_a_request_for_rule_0(static_cast<std::size_t>(elems),
                                                            "a panel of Eigen's matrix product", false);
            void* p = nico::auto_chunking::heap_block_of(
                sizeof(double) * static_cast<std::size_t>(elems), 1);
            if (p == nullptr) throw std::bad_alloc();
            return static_cast<double*>(p);

      }

 public:
      gemm_blocking_space(Index rows, Index cols, Index depth, Index num_threads, bool l3_blocking)
          : m_sizeA(0), m_sizeB(0) {

            this->m_mc = Transpose ? cols : rows;
            this->m_nc = Transpose ? rows : cols;
            this->m_kc = depth;
            if (l3_blocking) {
                  //// (cut MW1: Eigen's own blocking of the product, then capped by the run's share of the cache from his
                  ////  calculator, the one form of the GP's too; no read of this machine's L2 / L3 or its hardware thread
                  ////  count)
                  computeProductBlockingSizes<double, double, KcFactor>(this->m_kc, this->m_mc, this->m_nc, num_threads);
                  ::nico::auto_chunking::cap_the_blocking_by_one_chunk(static_cast<long>(this->m_kc),
                                                                       this->m_mc,
                                                                       this->m_nc,
                                                                       static_cast<long>(gebp_traits<double, double>::nr));
                  m_sizeA = this->m_mc * this->m_kc;
                  m_sizeB = this->m_kc * this->m_nc;
            } else {
                  Index n = this->m_nc;
                  computeProductBlockingSizes<double, double, KcFactor>(this->m_kc, this->m_mc, n, num_threads);
                  const Index max_n = numext::maxi(numext::maxi(this->m_nc, depth), numext::maxi(rows, cols));
                  m_sizeA = this->m_mc * this->m_kc;
                  m_sizeB = this->m_kc * max_n + EIGEN_MAX_ALIGN_BYTES / static_cast<Index>(sizeof(double));
            }
#if EIGEN_STACK_ALLOCATION_LIMIT > 0
            if (num_threads == 1) {
                  if (sizeof(double) * static_cast<std::size_t>(m_sizeA) > EIGEN_STACK_ALLOCATION_LIMIT) {
                        this->m_blockA = take_panel(m_sizeA, m_blockA_in_the_store);
                  }
                  if (sizeof(double) * static_cast<std::size_t>(m_sizeB) > EIGEN_STACK_ALLOCATION_LIMIT) {
                        this->m_blockB = take_panel(m_sizeB, m_blockB_in_the_store);
                  }
            }
#endif

      }
      void initParallel(Index rows, Index cols, Index depth, Index num_threads) {

            //// (a panel of the store given back as the last carve of the evaluation, B before A, the reverse of the
            ////  order they were taken in, so the next product takes the same numbers)
            if (this->m_blockB != nullptr) {
                  if (m_blockB_in_the_store) {
                        nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(this->m_blockB, static_cast<long>(m_sizeB));
                  } else {
                        nico::auto_chunking::give_back_the_heap_block(this->m_blockB, 1);
                  }
                  this->m_blockB = nullptr;
            }
            if (this->m_blockA != nullptr) {
                  if (m_blockA_in_the_store) {
                        nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(this->m_blockA, static_cast<long>(m_sizeA));
                  } else {
                        nico::auto_chunking::give_back_the_heap_block(this->m_blockA, 1);
                  }
                  this->m_blockA = nullptr;
            }
            this->m_mc = Transpose ? cols : rows;
            this->m_nc = Transpose ? rows : cols;
            this->m_kc = depth;
            Index m = this->m_mc;
            computeProductBlockingSizes<double, double, KcFactor>(this->m_kc, m, this->m_nc, num_threads);
            m_sizeA = this->m_mc * this->m_kc;
            m_sizeB = this->m_kc * this->m_nc;

      }
      void allocateA() {

            if (this->m_blockA == nullptr) this->m_blockA = take_panel(m_sizeA, m_blockA_in_the_store);

      }
      void allocateB() {

            if (this->m_blockB == nullptr) this->m_blockB = take_panel(m_sizeB, m_blockB_in_the_store);

      }
      void allocateAll() {

            allocateA();
            allocateB();

      }
      ~gemm_blocking_space() {

            //// (a panel of the store given back as the last carve of the evaluation, B before A, the reverse of the
            ////  order they were taken in; blocking objects end in the reverse of the order they were made)
            if (this->m_blockB != nullptr) {
                  if (m_blockB_in_the_store) {
                        nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(this->m_blockB, static_cast<long>(m_sizeB));
                  } else {
                        nico::auto_chunking::give_back_the_heap_block(this->m_blockB, 1);
                  }
                  this->m_blockB = nullptr;
            }
            if (this->m_blockA != nullptr) {
                  if (m_blockA_in_the_store) {
                        nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(this->m_blockA, static_cast<long>(m_sizeA));
                  } else {
                        nico::auto_chunking::give_back_the_heap_block(this->m_blockA, 1);
                  }
                  this->m_blockA = nullptr;
            }

      }

};

}  // namespace internal
}  // namespace Eigen

namespace stan {
namespace math {

template <typename T, typename>
class vari_value;

}  // namespace math
}  // namespace stan

namespace nico {
namespace made_once_per_chain {
//// (cut OA1: defined in stan/math/rev/core/chainablestack.hpp, read by buffer_of_vars below)
inline bool this_thread_has_a_chain();
}  // namespace made_once_per_chain
namespace auto_chunking {
//// (cut OA1: defined in stan/math/rev/core/var.hpp, read by buffer_of_vars below)
inline std::uint8_t& c09_chunk_active_of_this_chain();
//// (FIX-7d: defined in operations_piece_00.hpp, read by buffer_of_ints below)
inline bool pointer_is_in_numbers_of_the_evaluation(const void* p) noexcept;
}  // namespace auto_chunking
}  // namespace nico

namespace nico {
namespace auto_chunking {

//// The buffer of a std::vector of a type that holds vars (a var, a vari's pointer, a vector, row vector or matrix of
//// var, an array of those): on the tape's arena while an evaluation runs at its own level, the arena keeping its
//// blocks across evaluations, else the heap's; the 16 bytes before the elements say which.
template <typename T>
struct buffer_of_vars {

      using value_type = T;
      using size_type = std::size_t;
      using difference_type = std::ptrdiff_t;
      using propagate_on_container_move_assignment = std::true_type;
      using is_always_equal = std::true_type;
      static constexpr std::size_t header = 32;

      T* allocate(const std::size_t n) {

            if constexpr (std::is_same<T, int>::value) {
                  if (n == 0) return nullptr;
                  if (n > max_size()) throw std::bad_alloc();
                  ::nico::auto_chunking::c09_maybe_fire_deferred_flush();
                  if (::nico::auto_chunking::chunking_is_on()
                      && ::nico::auto_chunking::evaluation_runs()
                      && ::nico::auto_chunking::inside_a_chunk() == false
                      && ::nico::made_once_per_chain::this_thread_has_a_chain()) {
                        const long numbers = static_cast<long>((n * sizeof(int) + sizeof(double) - 1) / sizeof(double));
                        double* const base = (::nico::auto_chunking::c09_chunk_active_of_this_chain() == 0)
                                                 ? ::nico::auto_chunking::numbers_of_the_evaluation(numbers)
                                                 : ::nico::auto_chunking::numbers_in_storage_made_once(numbers);
                        return reinterpret_cast<int*>(base);
                  }
                  return static_cast<int*>(::operator new(n * sizeof(int)));
            }
            ::nico::auto_chunking::c09_maybe_fire_deferred_flush();
            const std::size_t payload_bytes = n * sizeof(T);
            const std::size_t bytes = header + payload_bytes;
            //// (cut OA1: the buffer of an outer array (an array of vectors, row vectors, matrices of vars or of arrays of
            ////  them, never an array of vars or of nodes) made while an evaluation runs, with no chunk, no loop window
            ////  and no nested gradient open (evaluation_runs() asks the tape's depth), comes from the numbers of the
            ////  evaluation, the workspace made once, whatever its size; tag 3. Anywhere else the guard first; an element
            ////  aligned over a number's 8 bytes (a fixed-size Eigen vector) is no outer array here, so it takes the guard)
            constexpr bool is_an_outer_array = !std::is_same<T, stan::math::var_value<double>>::value
                                               && !std::is_same<T, stan::math::vari_value<double, void>*>::value
                                               && alignof(T) <= alignof(double);
            if constexpr (is_an_outer_array) {
                  if (n > 0 && ::nico::auto_chunking::chunking_is_on() && ::nico::auto_chunking::evaluation_runs()
                      && !::nico::auto_chunking::inside_a_chunk() && ::nico::made_once_per_chain::this_thread_has_a_chain()
                      && ::nico::auto_chunking::c09_chunk_active_of_this_chain() == 0) {
                        const long numbers = static_cast<long>((bytes + sizeof(double) - 1) / sizeof(double));
                        char* const base = reinterpret_cast<char*>(::nico::auto_chunking::numbers_of_the_evaluation(numbers));
                        std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(base);
                        hdr[0] = 3;
                        hdr[1] = static_cast<std::uint64_t>(numbers);
                        T* const out = reinterpret_cast<T*>(base + header);
                        ::nico::auto_chunking::c09_note_heap_alloc(static_cast<const void*>(out), payload_bytes, &hdr[2], &hdr[3]);
                        return out;
                  }
            }
            ::nico::auto_chunking::check_a_request_for_rule_0(n, "a block of the library's allocator", false);
            if (::nico::auto_chunking::buffers_go_on_the_arena()) {
                  char* base = static_cast<char*>(
                      ::nico::auto_chunking::heap_block_of(
                          bytes,
                          0));
                  if (base == nullptr) {
                        throw std::bad_alloc();
                  }
                  std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(base);
                  hdr[0] = 2;
                  hdr[1] = bytes;
                  T* const out = reinterpret_cast<T*>(base + header);
                  ::nico::auto_chunking::c09_note_heap_alloc(
                      static_cast<const void*>(out), payload_bytes, &hdr[2], &hdr[3]);
                  return out;
            }
            char* base = static_cast<char*>(::operator new(bytes));
            std::uint64_t* const hdr = reinterpret_cast<std::uint64_t*>(base);
            hdr[0] = 0;
            hdr[1] = bytes;
            T* const out = reinterpret_cast<T*>(base + header);
            ::nico::auto_chunking::c09_note_heap_alloc(
                static_cast<const void*>(out), payload_bytes, &hdr[2], &hdr[3]);
            return out;

      }
      T* allocate(const std::size_t n,
                  const void*) {

            return allocate(n);

      }
      void deallocate(T* p,
                      const std::size_t n) noexcept {

            if constexpr (std::is_same<T, int>::value) {
                  if (p == nullptr) return;
                  if (::nico::auto_chunking::pointer_is_in_numbers_of_the_evaluation(static_cast<const void*>(p))) {
                        const long numbers = static_cast<long>((n * sizeof(int) + sizeof(double) - 1) / sizeof(double));
                        ::nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(reinterpret_cast<const double*>(p),
                                                                                            numbers);
                        return;
                  }
                  ::operator delete(p);
                  return;
            }
            //// (an array that holds an operation: no buffer)
            if ((reinterpret_cast<std::uintptr_t>(p) & 1) != 0) {
                  return;
            }
            char* base = reinterpret_cast<char*>(p) - header;
            const std::uint64_t* const hdr = reinterpret_cast<const std::uint64_t*>(base);
            ::nico::auto_chunking::c09_note_heap_free(static_cast<const void*>(p), hdr[2], hdr[3]);
            const std::size_t tag = static_cast<std::size_t>(hdr[0]);
            if (tag == 0) {
                  ::operator delete(base);
            } else if (tag == 2) {
                  ::nico::auto_chunking::give_back_the_heap_block_sized(
                      base,
                      static_cast<std::size_t>(hdr[1]),
                      0);
            } else if (tag == 3) {
                  //// (cut OA1: a carve of the numbers of the evaluation, taken back when it is the last one; cut OA1 b:
                  ////  one it could not take back is counted)
                  if (!::nico::auto_chunking::give_back_the_last_numbers_of_the_evaluation(reinterpret_cast<const double*>(base),
                                                                                            static_cast<long>(hdr[1]))) {
                        ::nico::auto_chunking::outer_arrays_not_given_back.fetch_add(1, std::memory_order_relaxed);
                  }
            }

      }
      //// (what std::allocator_traits of a std::allocator asks of it in C++17)
      template <typename U, typename... A>
      void construct(U* p,
                     A&&... a) {

            ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);

      }
      template <typename U>
      void destroy(U* p) {

            p->~U();

      }
      std::size_t max_size() const noexcept {

            return static_cast<std::size_t>(-1) / sizeof(T);

      }
      using pointer = T*;
      using const_pointer = const T*;
      using reference = T&;
      using const_reference = const T&;
      template <typename U>
      struct rebind {

            using other = std::allocator<U>;

      };

};

}  // namespace auto_chunking
}  // namespace nico

//// (each type that holds vars takes that buffer as its std::allocator, so every std::vector of it does)
#define NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(...)                                                              \
      template <>                                                                                                   \
      class allocator<__VA_ARGS__> : public ::nico::auto_chunking::buffer_of_vars<__VA_ARGS__> {                   \
       public:                                                                                                      \
            allocator() noexcept = default;                                                                         \
            allocator(const allocator&) noexcept = default;                                                         \
            template <typename U>                                                                                   \
            allocator(const allocator<U>&) noexcept {}                                                              \
      };

namespace std {

NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(int)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(stan::math::var_value<double>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(stan::math::vari_value<double, void>*)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(Eigen::Matrix<stan::math::var_value<double>, -1, 1>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(Eigen::Matrix<stan::math::var_value<double>, 1, -1>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(Eigen::Matrix<stan::math::var_value<double>, -1, -1>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<stan::math::var_value<double>>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<std::vector<stan::math::var_value<double>>>)
NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF(std::vector<std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>)

}  // namespace std

#undef NICO_BUFFER_OF_VARS_IS_THE_ALLOCATOR_OF

//// An array of vars that holds an operation (to_array_1d of a held vector, operations.hpp) has no element: every
//// member of std::vector of var that reads or keeps its elements makes it whole first (its copies, Stan's own
//// bodies, indexing), as a held vector's storage does; an operation reads it where it is. Defined in
//// operations.hpp.
namespace std {

template <>
inline vector<stan::math::var_value<double>>::vector(const vector& x);
template <>
inline vector<stan::math::var_value<double>>::vector(const vector& x,
                                                    const allocator_type& allocator);

template <>
inline vector<stan::math::var_value<double>>::~vector() noexcept;
template <>
inline void vector<stan::math::var_value<double>>::clear() noexcept;

template <>
inline vector<stan::math::var_value<double>>::iterator vector<stan::math::var_value<double>>::begin() noexcept;
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::begin()
    const noexcept;
template <>
inline vector<stan::math::var_value<double>>::iterator vector<stan::math::var_value<double>>::end() noexcept;
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::end()
    const noexcept;
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::cbegin()
    const noexcept;
template <>
inline vector<stan::math::var_value<double>>::const_iterator vector<stan::math::var_value<double>>::cend()
    const noexcept;
template <>
inline vector<stan::math::var_value<double>>::reference vector<stan::math::var_value<double>>::operator[](
    size_type n) noexcept;
template <>
inline vector<stan::math::var_value<double>>::const_reference vector<stan::math::var_value<double>>::operator[](
    size_type n) const noexcept;
template <>
inline stan::math::var_value<double>* vector<stan::math::var_value<double>>::data() noexcept;
template <>
inline const stan::math::var_value<double>* vector<stan::math::var_value<double>>::data() const noexcept;
template <>
inline vector<stan::math::var_value<double>>& vector<stan::math::var_value<double>>::operator=(const vector& x);
template <>
inline void vector<stan::math::var_value<double>>::reserve(size_type n);
template <>
inline void vector<stan::math::var_value<double>>::resize(size_type n);
template <>
inline void vector<stan::math::var_value<double>>::resize(size_type n,
                                                          const value_type& x);

}  // namespace std
