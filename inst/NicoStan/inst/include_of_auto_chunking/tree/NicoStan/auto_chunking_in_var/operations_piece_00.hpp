#pragma once
#include <unordered_map>

//// -------------------------------------------------------------------------------------------------------------
//// Auto-chunking: one chunk-sized workspace per operation, made once, and the chunk loop around the whole
//// connected computation (BayesMVP's workspace made once and its loop over the chunks, the chunk's forward on
//// numbers and then its gradient at once: MVP_lp_grad_MD_AD_fns.hpp 507-560).
////
//// Operation k of an evaluation is the k-th call auto-chunking takes in it. The pool of operations is made at
//// the first gradient and kept for the whole of sampling: each later evaluation binds operation k to its own
//// operands again, with no allocation. Each operation has one workspace of chunk_size rows (its values, its
//// adjoints, the values of its vars), sized once. A call whose result has the rows of its cut operands (add, exp,
//// the rows of a matrix times a vector, ...) is only bound: its result is a vector holding the operation's
//// number. A call whose result is a number (sum, a density, dot_product, ...) is a closing: one loop over
//// reduce_sum_static's chunks of its rows, each chunk's forward of every operation of the computation it is
//// connected to, then that chunk's reverse at once, the adjoints added into the operands' own (seed 1). The
//// closing's node, when its adjoint is not 1, runs the loop again with seed (adjoint - 1).
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/integers_of_an_index.hpp>
#include <NicoStan/auto_chunking_in_var/range_of_an_array.hpp>
#include <NicoStan/auto_chunking_in_var/model_workspace_of_the_chunks.hpp>
#include <stan/math/prim/fun/sort_indices.hpp>

#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <pthread.h>
#include <cstddef>
#include <mutex>
#include <thread>
#include <string>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>
#include <array>
#include <atomic>
#include <vector>
#ifdef NICO_HAND_WRITTEN_SIMD
#define NICO_HAND_WRITTEN_SIMD_PART 1
#include "../../NicoSIMD/hand_written_SIMD_of_the_auto_chunking_engine.hpp"
#undef NICO_HAND_WRITTEN_SIMD_PART
#endif

namespace nico {
namespace auto_chunking {

using var_vector = Eigen::Matrix<stan::math::var, -1, 1>;
using var_vector_storage = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
static_assert(sizeof(var_vector) == sizeof(var_vector_storage), "a vector of stan::math::var is its storage only");
using var_matrix = Eigen::Matrix<stan::math::var, -1, -1>;
using var_matrix_storage = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
static_assert(sizeof(var_matrix) == sizeof(var_matrix_storage), "a matrix of stan::math::var is its storage only");

inline ::nicostan::auto_chunking::chunk_workspace_struct*& chunk_ws_ptr_of_this_thread();
inline ::nicostan::auto_chunking::chunk_workspace_struct& workspace_of_the_chunks() {

      auto*& p = chunk_ws_ptr_of_this_thread();
      if (__builtin_expect(p == nullptr, 0)) {
            p = new ::nicostan::auto_chunking::chunk_workspace_struct();
      }
      return *p;

}

//// (a plain column of var, a vector or an array: its storage only)
template <typename T, typename = void>
struct is_a_column_of_var : std::false_type {};
template <typename T>
struct is_a_column_of_var<T, std::void_t<typename T::PlainObject>>
    : std::integral_constant<bool, std::is_same<T, typename T::PlainObject>::value
                                       && std::is_same<typename T::Scalar, stan::math::var>::value
                                       && T::ColsAtCompileTime == 1 && T::RowsAtCompileTime == -1> {};

template <typename T>
inline const var_vector_storage& storage_of(const T& v) {

      static_assert(is_a_column_of_var<T>::value && sizeof(T) == sizeof(var_vector_storage), "a column of stan::math::var");
      return reinterpret_cast<const var_vector_storage&>(v);

}
template <typename T>
inline var_vector_storage& storage_of(T& v) {

      static_assert(is_a_column_of_var<T>::value && sizeof(T) == sizeof(var_vector_storage), "a column of stan::math::var");
      return reinterpret_cast<var_vector_storage&>(v);

}

////
//// ---- The model's N and N_chunks (N_chunks = 1 cuts nothing) -----------------------------------------------------
////
struct chunks_of_the_model {

      long N = 0;
      long N_chunks = 1;
      //// (0: equal chunks; else the number of the lists of first rows given, so that what is kept for one cut is
      ////  never taken for another of the same N and N_chunks)
      long first_rows_given = 0;
      //// (the bytes of one chunk, from the calculator: M_bytes_per_chain / N_chunks, set from R by
      ////  nicostan_set_chunk_budget_bytes; the loop engine flushes a chunk when its tape and arena reach it; 0 = not set)
      double bytes_of_one_chunk = 0.0;
      //// (cut RZ: the elements of his calculator's chunk, its bytes over 16 B (the value and the adjoint), when there
      ////  are more chunks than one and the bytes are set, so chunk_size_of_the_model() is his chunk at every use; set by
      ////  the bytes' setter and the N_chunks setters alike, whichever runs last; the largest long while unset)
      long elements_of_his_chunk = std::numeric_limits<long>::max();
      //// (auto_chunking = TRUE: set by the setter R calls for an auto-chunking library, whatever the model's N is,
      ////  0 included; a model need not have an N)
      bool on = false;

};
inline chunks_of_the_model chunks;

//// (auto_chunking = TRUE, set from R; never the model's N, which a model need not have; the size test below holds at
////  every number of chunks, one included)
inline bool chunking_is_on() {

      return chunks.on;

}
//// (chunk_size, his calculator's alone (cut MW1: no read of this machine's L2): the elements of one chunk of the
////  bytes M_bytes_per_chain / N_chunks, the largest long while unset, so the rule's test below is min(49, it), 49
////  then; every size test of the engine and of the functions reads this one chunk_size, one load)
__attribute__((always_inline)) inline long chunk_size_of_the_model() {

      return chunks.elements_of_his_chunk;

}
//// (Rule 0, the one size test of the engine: at most min(48, chunk_size - 1) elements may be made outside the
////  workspace during sampling (his exception, 48 a multiple of 4); min(49, chunk_size) elements or more are
////  made in the workspace made once, chunk by chunk)
__attribute__((always_inline)) inline bool bigger_than_min_of_50_and_chunk_size(const long elements) {

      return chunking_is_on() && elements >= std::min(49L, chunk_size_of_the_model());

}

////
//// ---- The chunks given by their first rows (whole studies to a chunk, say): one list for the N rows and one for
//// ---- each length of fewer rows cut at the same places (the rows of the subjects who did a test); a length with no
//// ---- list given, or no list at all, is cut into the equal chunks below. Only the boundaries move: every
//// ---- operation runs as it runs over equal chunks
////
struct first_rows_of_the_chunks_of_a_length {

      long R = 0;
      std::vector<long> first_rows;
      long largest = 0;

};
inline std::vector<first_rows_of_the_chunks_of_a_length> first_rows_of_the_chunks;

//// (N_chunks, and the list of first rows when one is given: what is kept for a cut of the rows is kept for this)
inline long count_and_list_of_the_chunks() {

      return chunks.N_chunks + (chunks.first_rows_given << 32);

}
//// (the list of the first rows of the chunks of a vector of R rows, when one is given for that length: each list is
////  given for its own R, so it is found by R alone; never the model's N)
inline const first_rows_of_the_chunks_of_a_length* first_rows_given_for(const long R) {

      if (first_rows_of_the_chunks.empty() || chunks.N_chunks <= 1 || R <= 1) {
            return nullptr;
      }
      for (const first_rows_of_the_chunks_of_a_length& list : first_rows_of_the_chunks) {
            if (list.R == R) return &list;
      }
      return nullptr;

}
//// (the most rows a chunk of any length has: the N rows' chunk, or the largest chunk of a list given)
inline long most_rows_of_a_chunk_of_any_length();

//// (the rows of one chunk from the bytes of one chunk: his calculator's M_bytes_per_chain / N_chunks, set from R
////  (nicostan_set_chunk_budget_bytes) before the chunks are set, over 16 B an element, the value and the adjoint, as
////  chunk_size_of_the_model counts them; never the model's N, which a model need not have)
//// (the bytes of one chunk are set when they are a positive finite number: the one-chunk call made before M is measured
////  sends Inf today, which counts as not set, so no cast of it is ever made)
inline bool the_bytes_of_one_chunk_are_set() {

      return std::isfinite(chunks.bytes_of_one_chunk) && chunks.bytes_of_one_chunk > 0.0;

}
inline long rows_of_a_chunk_of_the_bytes() {

      if (!the_bytes_of_one_chunk_are_set()) return 0;
      return std::max(1L, static_cast<long>(chunks.bytes_of_one_chunk / (2.0 * sizeof(double))));

}
//// (a vector of fewer rows than a chunk is one chunk; a longer one is cut at the rows of a chunk, as reduce_sum_static
////  cuts it at that chunk size: fewer pieces, each one a chunk's workspace holds, never N_chunks pieces of a few rows)
inline long chunk_size_of(const long R) {

      //// (a list given: its largest chunk, which every workspace of its rows is given room for)
      if (const first_rows_of_the_chunks_of_a_length* list = first_rows_given_for(R)) return list->largest;
      //// (one chunk: the whole vector)
      if (chunks.N_chunks <= 1) return R;
      //// (the bytes of one chunk not set: no vector can be cut, so it stops by name; the one route, never the model's N)
      if (!the_bytes_of_one_chunk_are_set()) {
            throw std::logic_error("auto-chunking: the bytes of one chunk are not set (nicostan_set_chunk_budget_bytes, "
                                   "M_bytes_per_chain / N_chunks from the calculator), so no vector can be cut into chunks");
      }
      //// (cut EQ1: the count taken down to a multiple of 4 here, at its source, when the vector is cut (more than 4
      ////  rows and fewer than R), so every full piece starts and ends at a multiple of 4 from its first row; a whole
      ////  vector is never rounded. Every walker, bind site and loop reads this one count and rounds nothing again)
      const long n = std::min(R, rows_of_a_chunk_of_the_bytes());
      return n > 4 && n < R ? n & ~3L : n;

}
inline bool rows_are_cut(const long R) {

      return bigger_than_min_of_50_and_chunk_size(R);

}
inline long most_rows_of_a_chunk_of_any_length() {

      //// (the rows of a chunk from the bytes of one chunk, whatever the model's N, 0 included)
      long most = the_bytes_of_one_chunk_are_set() ? rows_of_a_chunk_of_the_bytes() : 0;
      for (const first_rows_of_the_chunks_of_a_length& list : first_rows_of_the_chunks) {
            most = std::max(most, list.largest);
      }
      return most;

}
//// (min(49, chunk_size) elements or more: waits, at every number of chunks)
inline bool rows_can_wait(const long R) {

      return bigger_than_min_of_50_and_chunk_size(R);

}
//// (at most min(48, chunk_size - 1) elements: made whole, as Stan makes it)
inline bool smaller_than_a_chunk(const long R) {

      return !bigger_than_min_of_50_and_chunk_size(R);

}
inline bool more_than_one_chunk() {

      return chunking_is_on();

}

//// (the chunks of [0, R): cut EQ1, his BayesMVP partition, equal pieces of chunk_size rows from the first row and
//// one remainder last (leaf_of_the_halving, the name kept), chunk_size already a multiple of 4 from its source, so
//// every chunk but the remainder holds a multiple of 4 rows; no stack, no storage)
template <typename Body>
inline void for_each_chunk_of(const long R,
                              const long chunk_size,
                              const Body& body);
template <typename Body>
inline void for_each_chunk(const long R,
                           const Body& body) {

      for_each_chunk_of(R, chunk_size_of(R), body);

}
//// (the chunks of a list of first rows at a chunk size given: the list's own chunks at its largest chunk; at more
////  rows, whole chunks of the list joined from the first while they fit (a closing of few operations); at fewer
////  rows, a chunk of the list larger than that halved as reduce_sum_static halves it; never a chunk across a first
////  row of the list)
//// (cut EQ1, his BayesMVP partition: the piece of [B, E) that holds row p, of equal pieces of cut rows from B and one
////  remainder [B + full x cut, E) last when cut does not divide E - B; a range of at most cut rows is one piece. cut
////  is the count already taken down to a multiple of 4 at its source (chunk_size_of, the closing's own rows), so every
////  full piece starts at B plus a multiple of 4. One division, no walk and no stack; the name kept for its callers.
////  A list of first rows: a list chunk longer than cut is cut the same way inside itself, a shorter one stays whole,
////  and the list keeps one workspace at its largest chunk with its pieces (subjects) in views, as it has no single
////  remainder)
inline void leaf_of_the_halving(const long B,
                                const long E,
                                const long cut,
                                const long p,
                                long& b,
                                long& e) {

      b = B;
      e = E;
      if (E - B <= cut) return;
      const long step = std::max(1L, cut);
      b = B + ((p - B) / step) * step;
      e = std::min(b + step, E);

}
//// (every leaf of the halving of [B, E), from the first, as the halving visits them; an empty range is one empty
////  leaf, as the halving gives it)
template <typename Body>
inline void for_each_leaf_of_the_halving(const long B,
                                         const long E,
                                         const long cut,
                                         const Body& body) {

      if (E <= B) {
            body(B, E - B);
            return;
      }
      long b = B;
      long e = B;
      for (long p = B; p < E; p = e) {
            leaf_of_the_halving(B, E, cut, p, b, e);
            body(b, e - b);
      }

}
//// (the same leaves from the last)
template <typename Body>
inline void for_each_leaf_of_the_halving_from_the_last(const long B,
                                                       const long E,
                                                       const long cut,
                                                       const Body& body) {

      if (E <= B) {
            body(B, E - B);
            return;
      }
      long b = E;
      long e = E;
      for (long p = E; p > B; p = b) {
            leaf_of_the_halving(B, E, cut, p - 1, b, e);
            body(b, e - b);
      }

}
template <typename Body>
inline void for_each_chunk_of_the_list(const first_rows_of_the_chunks_of_a_length& list,
                                       const long chunk_size,
                                       const Body& body) {

      const long count = static_cast<long>(list.first_rows.size());
      const long* first = list.first_rows.data();
      const auto end_of = [&](const long i) { return i + 1 < count ? first[i + 1] : list.R; };
      if (chunk_size > list.largest) {
            long i = 0;
            while (i < count) {
                  const long b = first[i];
                  long j = i + 1;
                  while (j < count && end_of(j) - b <= chunk_size) ++j;
                  body(b, end_of(j - 1) - b);
                  i = j;
            }
            return;
      }
      const long cut_at = std::max(1L, chunk_size);
      for (long i = 0; i < count; i++) {
            //// (the halving's leaves from the first, found without a stack: leaf_of_the_halving)
            for_each_leaf_of_the_halving(first[i], end_of(i), cut_at, body);
      }

}
inline double* numbers_in_storage_made_once(const long n);
//// (the same chunks from the last: the joined chunks found from the first, held in a block of the storage made once)
template <typename Body>
inline void for_each_chunk_of_the_list_from_the_last(const first_rows_of_the_chunks_of_a_length& list,
                                                     const long chunk_size,
                                                     const Body& body) {

      const long count = static_cast<long>(list.first_rows.size());
      const long* first = list.first_rows.data();
      const auto end_of = [&](const long i) { return i + 1 < count ? first[i + 1] : list.R; };
      if (chunk_size > list.largest) {
            //// (the first of each joined chunk: the chain's vector of this place, made once and the same at every
            ////  call; it grows only before the seal, a larger size after it is an error naming it; no array on the
            ////  stack)
            static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
            long* const first_of_the_joined = reinterpret_cast<long*>(
                ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240001L>>(
                    std::max(1L, count)).data());
            long joined = 0;
            const auto next_after = [&](const long i) {
                  long j = i + 1;
                  while (j < count && end_of(j) - first[i] <= chunk_size) ++j;
                  return j;
            };
            for (long i = 0; i < count; i = next_after(i)) {
                  first_of_the_joined[joined] = i;
                  ++joined;
            }
            for (long g = joined; g-- > 0;) {
                  const long i = first_of_the_joined[g];
                  const long j = next_after(i);
                  body(first[i], end_of(j - 1) - first[i]);
            }
            return;
      }
      const long cut_at = std::max(1L, chunk_size);
      for (long i = count; i-- > 0;) {
            //// (the halving's leaves from the last, found without a stack: leaf_of_the_halving)
            for_each_leaf_of_the_halving_from_the_last(first[i], end_of(i), cut_at, body);
      }

}
//// (the same halving at a chunk size given)
template <typename Body>
inline void for_each_chunk_of(const long R,
                              const long chunk_size,
                              const Body& body) {

      if (const first_rows_of_the_chunks_of_a_length* list = first_rows_given_for(R)) {
            for_each_chunk_of_the_list(*list, chunk_size, body);
            return;
      }
      //// (the halving's leaves from the first, found without a stack: leaf_of_the_halving)
      for_each_leaf_of_the_halving(0, R, chunk_size, body);

}

//// (the same chunks from the last: the right half first)
template <typename Body>
inline void for_each_chunk_from_the_last_of(const long R,
                                            const long chunk_size,
                                            const Body& body);
template <typename Body>
inline void for_each_chunk_from_the_last(const long R,
                                         const Body& body) {

      for_each_chunk_from_the_last_of(R, chunk_size_of(R), body);

}
//// (the same from the last at a chunk size given)
template <typename Body>
inline void for_each_chunk_from_the_last_of(const long R,
                                            const long chunk_size,
                                            const Body& body) {

      if (const first_rows_of_the_chunks_of_a_length* list = first_rows_given_for(R)) {
            for_each_chunk_of_the_list_from_the_last(*list, chunk_size, body);
            return;
      }
      //// (the halving's leaves from the last, found without a stack: leaf_of_the_halving)
      for_each_leaf_of_the_halving_from_the_last(0, R, chunk_size, body);

}
//// (cut MW1: the numbers of one chunk of his calculator's bytes, M_bytes_per_chain / N_chunks over 8, in place of a
////  number of our own; the largest long while the bytes are unset (one chunk). A closing's own rows are worked out
////  where it runs, from the bytes of its row (run_the_closing))
inline long numbers_of_one_chunk() {

      if (!the_bytes_of_one_chunk_are_set()) return std::numeric_limits<long>::max();
      const double numbers = chunks.bytes_of_one_chunk / static_cast<double>(sizeof(double));
      if (!(numbers < static_cast<double>(std::numeric_limits<long>::max()))) return std::numeric_limits<long>::max();
      return std::max(1L, static_cast<long>(numbers));

}
//// (cut MW1: the blocks of Eigen's packed product as Eigen gives them, capped by the run's share of the cache from his
////  calculator: kc x nc at most a quarter of one chunk, mc x kc at most one chunk, each down to its multiple (nr, 24)
////  and never above Eigen's own; with the bytes unset, Eigen's own as it is. The one form for every packed product)
inline void cap_the_blocking_by_one_chunk(const long kc,
                                          long& mc,
                                          long& nc,
                                          const long nr) {

      if ((the_bytes_of_one_chunk_are_set() == false) || kc <= 0 || nr <= 0) return;
      const long numbers = numbers_of_one_chunk();
      const long nc_cap = std::max(nr, ((numbers / 4L) / kc) / nr * nr);
      const long mc_cap = std::max(24L, (numbers / kc) / 24L * 24L);
      if (nc > nc_cap) nc = nc_cap;
      if (mc > mc_cap) mc = mc_cap;

}
//// (the number of pieces leaf_of_the_halving makes of R rows: cut EQ1, the full pieces and the one remainder,
////  ceil(R / chunk_size), worked out, not walked)
inline long count_of_the_halving(const long R,
                                 const long chunk_size) {

      if (R <= chunk_size) return 1;
      const long step = std::max(1L, chunk_size);
      return (R + step - 1) / step;

}
//// (the number of chunks of [0, R) at a chunk size given: the halving counted a level at a time, or a list's own
////  chunks, each halved the same way when the chunk size is below the list's largest; a list joined at a larger
////  chunk size, or a chunk size below 1, is walked)
inline long count_of_the_chunks_of(const long R,
                                   const long chunk_size) {

      if (chunk_size >= 1) {
            const first_rows_of_the_chunks_of_a_length* list = first_rows_given_for(R);
            if (list == nullptr) return count_of_the_halving(R, chunk_size);
            const long count = static_cast<long>(list->first_rows.size());
            if (chunk_size == list->largest) return count;
            if (chunk_size < list->largest) {
                  long chunks_of_the_list = 0;
                  for (long i = 0; i < count; i++) {
                        const long end = i + 1 < count ? list->first_rows[i + 1] : list->R;
                        chunks_of_the_list += count_of_the_halving(end - list->first_rows[i], chunk_size);
                  }
                  return chunks_of_the_list;
            }
      }
      long count = 0;
      for_each_chunk_of(R, chunk_size, [&](const long, const long) { ++count; });
      return count;

}
//// (the number of reduce_sum_static's chunks of [0, R))
inline long count_of_the_chunks(const long R) {

      return count_of_the_chunks_of(R, chunk_size_of(R));

}

//// hi + lo += x, the rounding of the sum kept in lo
inline void add_exactly(double& hi,
                        double& lo,
                        const double x) {

      const double s = hi + x;
      const double v = s - hi;
      lo += (hi - (s - v)) + (x - v);
      hi = s;

}
//// the sum of n values, always added in the same order (eight running sums, then the rest)
inline double sum_in_a_fixed_order(const double* x,
                                   const long n) {

      //// (stays: the eight running sums of the fixed order, a fixed count; never data of the model)
      double a[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      long i = 0;
      for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; k++) a[k] += x[i + k];
      }
      double s = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
      for (; i < n; i++) s += x[i];
      return s;

}

////
//// ---- The operands of an operation --------------------------------------------------------------------------------
////
enum kind_of_an_operand : int {

      held_operation,
      cut_vars,
      cut_numbers_with_adjoints,
      cut_numbers,
      cut_integers,
      small_vars,
      small_numbers,
      small_integers,
      one_var,
      one_number,
      one_integer,
      //// (an operation's copy, on rows of its own, in the closing that runs: the copies' number)
      held_clone,
      held_columns,
      cut_soa_vars,
      small_soa_vars

};

//// (what every chunk reads of an operand first, side by side in one cache line of its own)
struct alignas(64) operand {

      int kind = one_number;
      long operation = -1;
      //// (a held operation read at rows of its own in the chunk: where each of them is in its workspace)
      const long* positions = nullptr;
      long stride = 1;
      const double* numbers = nullptr;
      const stan::math::var* vars = nullptr;
      //// (in a closing with a plan, an operand that holds an operation run at the same rows as its reader in every
      ////  chunk: that operation and where its values are, set when the plan is made and none when it is forgotten)
      const double* column_in_the_plan = nullptr;
      struct operation* held_in_the_plan = nullptr;
      double* adjoints = nullptr;
      long rows = 1;
      const int* integers = nullptr;
      stan::math::vari* node = nullptr;
      double number = 0;
      long cols = 1;
      long leading = 1;
      const void* object = nullptr;

};

inline bool is_cut(const operand& o) {

      return o.kind == held_operation || o.kind == held_clone || o.kind == cut_vars || o.kind == cut_numbers_with_adjoints
             || o.kind == cut_soa_vars || o.kind == cut_numbers || o.kind == cut_integers;

}
inline bool is_one(const operand& o) {

      return o.kind == one_var || o.kind == one_number || o.kind == one_integer;

}
inline bool has_adjoints(const operand& o) {

      return o.kind == held_operation || o.kind == held_clone || o.kind == cut_vars || o.kind == cut_numbers_with_adjoints
             || o.kind == cut_soa_vars || o.kind == small_vars || o.kind == small_soa_vars || o.kind == one_var;

}
inline double number_of(const operand& o) {

      return o.kind == one_var ? o.node->val_ : o.number;

}

////
//// ---- The scalar backbone: a row of an operation, or a value of a scalar call, held in a var --------------------
////
//// A var whose vari pointer has its lowest bit set holds a handle: a row of an operation (its number in bits 2
//// to 23, the row from bit 24) or, with bit 1 set too, a value of a scalar call (its sequence from bit 2), one
//// node of the ring
constexpr std::uintptr_t bit_of_a_handle = 1;
constexpr std::uintptr_t bit_of_a_node = 2;
constexpr long most_operations_of_a_handle = (1L << 22) - 1;
constexpr long most_rows_of_a_handle = 1L << 39;
inline std::uintptr_t handle_of_a_row(const long operation,
                                      const long row) {

      return (static_cast<std::uintptr_t>(row) << 24) | (static_cast<std::uintptr_t>(operation + 1) << 2)
             | bit_of_a_handle;

}
inline long operation_of_a_handle(const std::uintptr_t handle) {

      return static_cast<long>((handle >> 2) & static_cast<std::uintptr_t>(most_operations_of_a_handle)) - 1;

}
inline long row_of_a_handle(const std::uintptr_t handle) {

      return static_cast<long>(handle >> 24);

}
inline std::uintptr_t handle_of_a_node(const long sequence) {

      return (static_cast<std::uintptr_t>(sequence) << 2) | bit_of_a_node | bit_of_a_handle;

}
inline long sequence_of_a_handle(const std::uintptr_t handle) {

      return static_cast<long>(handle >> 2);

}

//// a scalar call recorded: its call, its two operands (the bits of a var, a handle or its vari, or a number),
//// the var made of it once something read it, or the row of the recurrence it was written into
struct operand_of_a_node {

      bool is_a_number = false;
      std::uintptr_t bits = 0;
      double number = 0.0;

};
struct node_of_the_ring {

      int name = -1;
      long sequence = -1;
      //// (stays: the two operand slots of a node, a fixed count; never data of the model)
      operand_of_a_node operands[2];
      stan::math::vari* made = nullptr;
      long recurrence = -1;
      long row = -1;
      int node = -1;

};
constexpr long nodes_of_the_ring = 256;
//// (the place of a node of the evaluation in the ring: the low bits of its sequence, never a division)
inline long place_in_the_ring(const long sequence) {

      static_assert((nodes_of_the_ring & (nodes_of_the_ring - 1)) == 0, "the ring's size is a power of two");
      constexpr unsigned long low_bits = static_cast<unsigned long>(nodes_of_the_ring - 1);
      return static_cast<long>(static_cast<unsigned long>(sequence) & low_bits);

}
struct ring_of_the_thread {

      //// (made once, at the first node: off the thread's static storage, of which R leaves a library little)
      std::vector<node_of_the_ring> nodes;
      long next = 0;
      long first_of_the_evaluation = 0;
      //// (a node of the evaluation neither read nor written when the ring came round to its place: made then)
      std::vector<std::pair<long, stan::math::vari*>> made_when_the_ring_came_round;
      bool overflow_sorted = true;
      //// (the nodes made when the ring came round, by their place after the first of the evaluation: pages of
      ////  nodes_of_a_page_off_the_ring each and the list of the pages, all taken from the storage made once)
      stan::math::vari*** pages_of_nodes_made_off_the_ring = nullptr;
      long pages_in_the_list = 0;
      long evaluation_of_the_pages = -1;

};
inline ring_of_the_thread& ring_of_this_thread();

//// A recurrence: segments of rows written one after the other, each row the same few scalar calls of the row
//// before it, rows of operands at the same row, values of one var and numbers; the rows outside every segment
//// its first operand's
enum : int {
      the_row_before = 0,
      an_operand = 1,
      a_node_before = 2,
      a_number = 3
};
struct argument_of_a_row {

      int kind = a_number;
      int index = 0;
      double number = 0.0;

};
struct node_of_a_row {

      int name = -1;
      //// (stays: the two argument slots of a row's node, a fixed count; never data of the model)
      argument_of_a_row arguments[2];

};
constexpr int most_nodes_of_a_row = 8;
constexpr int most_segments = 8;
struct segment_of_a_recurrence {

      long first_row = 0;
      long last_row = -1;
      //// (the sequence of the first node of its first row, and of each row on from it)
      long first_sequence = -1;
      long stride = 0;
      int n_nodes = 0;
      //// (stays: the node slots of a row's code, most_nodes_of_a_row a fixed count of the code's shape; never data
      ////  of the model)
      node_of_a_row nodes[most_nodes_of_a_row];
      argument_of_a_row value;

};
struct recurrence_of_an_operation {

      long operation = -1;
      //// (false once anything but its own rows' reads and writes holds it: it takes no more rows)
      bool open = true;
      int n_segments = 0;
      //// (stays: the segment slots of a recurrence, most_segments a fixed count of the code's shape; never data of
      ////  the model)
      segment_of_a_recurrence segments[most_segments];
      //// (s7i: operand j a column of the vars Stan made in the rows, one a row; max_operands is made below, 16)
      //// (stays: one flag for each operand slot, 16 = max_operands; never data of the model)
      bool vars_made_in_the_rows[16] = {};
      //// Operand j a column of doubles recorded across rows
      //// (stays: one flag for each operand slot, 16 = max_operands; never data of the model)
      bool numbers_made_in_the_rows[16] = {};
      //// (multi-pattern mode: per-row template selector [0..n_segments-1, or -1 unwritten] on evaluation arena,
      ////  allocated only when alternating/resetting if-branches reuse templates instead of stacking nested ops)
      std::int8_t* pattern_of_row = nullptr;
      long* first_seq_of_row = nullptr;
      //// (the rows that hold nodes, in row order, and their first sequences: a node's row by one binary search)
      long* rows_with_nodes = nullptr;
      long* first_seq_of_rows_with_nodes = nullptr;
      long n_rows_with_nodes = 0;
      long patterned_first = 0;
      long patterned_last = -1;
      long patterned_rows = 0;
      bool patterned_contiguous = true;
      //// (cut FIX-3c-a: bit j set when operand j reads lagged index (i - 1) of a source op; fits trailing padding)
      std::uint16_t lagged_operand_mask = 0U;
      std::uint16_t lagged_sliced_mask = 0U;

};

////
//// ---- The operations and the pool, made once -------------------------------------------------------------------
////
constexpr int max_operands = 16;
static_assert(max_operands <= 16, "s7i: recurrence_of_an_operation::vars_made_in_the_rows holds 16");
//// (the operands of an operation whose place in a plan is kept in the operation's own first lines too)
constexpr int operands_in_the_first_lines = 2;

//// (a chain of arithmetic: its steps in order, each of a kind and of three inputs, an input an operand of the
////  operation below first_step_of_a_chain, else the step first_step_of_a_chain before it; a step of one input
////  or two has its other inputs the first)
constexpr int most_steps_of_a_chain = 28;
constexpr int first_step_of_a_chain = max_operands;
constexpr int chain_add = 0;
constexpr int chain_subtract = 1;
constexpr int chain_multiply = 2;
constexpr int chain_divide = 3;
constexpr int chain_minus = 4;
constexpr int chain_square = 5;
constexpr int chain_fma = 6;
//// (a function of one operand: the last step only)
constexpr int chain_function = 7;
//// (a small vector read at an index of the rows: its inputs the vector, all its values, and the index)
constexpr int chain_gather = 8;
struct step_of_a_chain {

      int kind = chain_add;
      //// (stays: the three input slots of a step, a fixed count; never data of the model)
      int in[3] = {0, 0, 0};

};
struct chain_of_arithmetic {

      int steps = 0;
      //// (stays: the step slots of a chain of arithmetic, most_steps_of_a_chain a fixed count of the code's shape;
      ////  never data of the model)
      step_of_a_chain step[most_steps_of_a_chain];
      //// (a chain whose last step is a function of one operand: its values of a column, its adjoints into a
      ////  column, and Stan's own function of one var for its replay; none for a chain of arithmetic only)
      void (*values_of_the_function)(const double*, double*, long) = nullptr;
      void (*adjoint_of_the_function)(const double*, const double*, const double*, double*, long) = nullptr;
      stan::math::var (*function_of_a_var)(const stan::math::var&) = nullptr;
      //// (the function of every step that is one, at any place of the chain)
      void (*values_of_step[most_steps_of_a_chain])(const double*, double*, long) = {};
      void (*adjoint_of_step[most_steps_of_a_chain])(const double*, const double*, const double*, double*,
                                                       long) = {};
      stan::math::var (*var_of_step[most_steps_of_a_chain])(const stan::math::var&) = {};
      //// (the column of the operation's scratch a middle function step keeps its values in for the reverse; -1)
      signed char column_of_step[most_steps_of_a_chain] = {
          -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
          -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
      std::uint32_t adjoint_skips_output_mask = 0;
      std::uint32_t adjoint_skips_input_mask = 0;
      std::uint16_t gather_index_mask = 0;
      std::uint16_t gather_table_mask = 0;
      std::uint16_t rev_reads_operand_mask = 0;
      //// (stay, this one and the cached_table_* below: one slot for each operand, max_operands = 16 the engine's
      ////  fixed count; a table's pointer, stride and rows, the table itself in the blocks; never data here)
      unsigned char uses[max_operands] = {};
      mutable long cached_table_eval = -1;
      mutable const void* cached_table_src[max_operands] = {};
      mutable long cached_table_stride[max_operands] = {};
      mutable long cached_table_rows[max_operands] = {};
      mutable const double* cached_tables[max_operands] = {};
      chain_of_arithmetic() = default;
      struct lightweight_tag {};
      explicit chain_of_arithmetic(lightweight_tag) noexcept
          : steps(0),
            values_of_the_function(nullptr),
            adjoint_of_the_function(nullptr),
            function_of_a_var(nullptr),
            adjoint_skips_output_mask(0),
            adjoint_skips_input_mask(0),
            gather_index_mask(0),
            gather_table_mask(0),
            rev_reads_operand_mask(0),
            uses{},
            cached_table_eval(-1) {}

};
struct operation {

      //// (what each pass of a chunk reads of an operation, one cache line for each pass. Its forward: the
      ////  kernel, where its values are, and where the plan bound the values of its first two operands. Its
      ////  reverse: the kernel, where its adjoints are, the operations of the plan its first two operands hold,
      ////  and the mark that its own adjoints were written in this chunk. Its rows: those of this chunk and how
      ////  many, the chunk that gave them, the most it is bound at, what it is. After them its other columns and
      ////  lists of rows, the rows it has kept, and its operands)
      void (*forward)(operation&, long, long) = nullptr;
      //// the workspace, chunk_size rows, views into the one block of the thread: values, adjoints, the values of the
      //// vars of each operand, scratch; the values and adjoints of a small operand (the vector of a matrix times a
      //// vector)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> values{nullptr, 0, 0};
      //// (in a closing with a plan, each of its first two operands that holds an operation run at the same rows
      ////  as this one in every chunk: where that operation's values are and, in the line of the reverse, that
      ////  operation; set when the plan is made, none when it is forgotten; the operand holds the same two)
      //// (stays: one pointer for each of the plan's first two operands, a fixed count; the columns are in the
      ////  blocks)
      const double* columns_in_the_plan[operands_in_the_first_lines] = {nullptr, nullptr};
      bool skips_its_dead_forward = false;
      bool forward_reads_its_kept_values = false;
      bool has_partial_restore = false;
      bool keeps_its_values = false;
      bool forward_is_pointwise_of_one = false;
      bool bypassed_in_chunk = false;
      std::uint16_t rev_op_mask = 0;
      alignas(64) void (*reverse)(operation&, long, long) = nullptr;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> adjoints{nullptr, 0, 0};
      //// (stays: one pointer for each of the plan's first two operands, a fixed count; never data of the model)
      operation* helds_in_the_plan[operands_in_the_first_lines] = {nullptr, nullptr};
      //// (its adjoints written in this chunk: the first operand's adjoints to arrive set them, the others add;
      ////  taken back by its own reverse, which comes after those of all its readers)
      bool written = false;
      bool scans = false;
      bool once = false;
      bool gathers = false;
      bool concatenates = false;
      bool keeps_every_row = false;
      bool folds = false;
      bool selects_one_row = false;
      //// the rows of this chunk when they are not [b, b + n): those of an index read above it (given once per
      //// closing)
      alignas(64) const long* rows = nullptr;
      long requested_rows = 0;
      long first_of_its_rows = 0;
      long chunk_of_its_rows = -1;
      const chain_of_arithmetic* chain = nullptr;
      double (*connected_closing)(operation&, double) = nullptr;
      long original = -1;
      int name = -1;
      int n_operands = 0;
      const long* count_of_the_rows = nullptr;
      long bound_rows = -1;
      int source = 0;
      bool reads_a_cut_one_once = false;
      bool reads_its_kept_values = false;
      bool forward_only_reads_its_operands = false;
      bool rows_given = false;
      bool one_piece = false;
      bool writes_onto_one_value = false;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> gathered{nullptr, 0, 0};
      Eigen::Map<Eigen::Matrix<double, -1, -1>> scratch{nullptr, 0, 0};
      //// (none in a chunk that follows a plan when the rows of the source follow one another: they are then
      ////  the first of the source on; the lists themselves, carved where the workspace is bound)
      long* rows_of_the_source = nullptr;
      long* rows_of_the_second_source = nullptr;
      long first_of_the_source = 0;
      long first_of_the_second_source = 0;
      long* list_of_the_source = nullptr;
      long* list_of_the_second_source = nullptr;
      //// (stays: one count for each of the two sources, a fixed count; never data of the model)
      long counts_of_the_sources[2] = {};
      //// (an index read: in this chunk it asks its source each row once, the distinct rows of its index, and
      ////  reads its own rows at their places among them, its places in the second column of its scratch;
      ////  and whether it ever did, which keeps it from being an index read in place)
      bool source_rows_given_once = false;
      bool gave_its_source_rows_once = false;
      //// (the places of its rows among those it asks of its source in this chunk, when it asks each once;
      ////  and the key of the rows it last worked out: the index, the rows it was given, the first of them,
      ////  how many, the chunk, whether slices were allowed, whether its source could be asked each row once)
      const long* places_in_the_source = nullptr;
      const long* source_run_lengths = nullptr;
      const int* index_of_its_source_rows = nullptr;
      const long* rows_its_source_rows_are_for = nullptr;
      long first_its_source_rows_are_for = -1;
      long count_its_source_rows_are_for = -1;
      long chunk_its_source_rows_are_for = -1;
      bool slices_when_its_source_rows_were_worked_out = false;
      bool its_source_rows_could_be_given_once = false;
      bool shared = false;
      int multi_sources = 0;
      int bound_multi_sources = 0;
      //// (stay, this one and the multi_* below: one slot for each source operand, max_operands = 16 the engine's
      ////  fixed count; pointers, a first place and a count, the rows themselves in the blocks)
      long* multi_rows[max_operands] = {};
      long* multi_lists[max_operands] = {};
      long multi_first[max_operands] = {};
      long multi_counts[max_operands] = {};
      void (*source_rows_of)(operation&, long, long) = nullptr;
      long R = 0;
      long evaluation_of_the_kept_rows = -1;
      long rows_kept = 0;
      double* kept_values = nullptr;
      unsigned char* row_is_kept = nullptr;
      //// (its place in the plan of the closing that runs; the most rows a chunk has asked of it, kept over the
      ////  evaluations of one N and number of chunks: its workspace is bound at that many, so a plan made once holds)
      long step_of_the_plan = -1;
      int most_rows_name = -1;
      long most_rows_R = -1;
      const long* partial_saved_rows = nullptr;
      long partial_saved_first = 0;
      long partial_saved_count = 0;
      //// (a recurrence: its rows, one of the evaluation's)
      long recurrence = -1;
      long pad_keep_operands_at_1088_a = 0;
      long pad_keep_operands_at_1088_b = 0;
      //// (an indexed write: the row after the last chunk it gave its rows to and the place of the index reached there,
      ////  in which evaluation; the chunk that starts at that row starts at that place, with no search)
      long row_after_the_last_write = -1;
      long place_after_the_last_write = 0;
      long evaluation_of_the_last_write = -1;
      //// (stays: the operand slots, max_operands = 16 the engine's fixed count; each names its data, never holds it)
      operand operands[max_operands];
      bool propto = false;
      //// (a read of the nuisance block: its values and gradient where NicoStan keeps them, from position)
      bool reads_the_nuisance_block = false;
      std::size_t position = 0;
      long nuisance_stride = 1;
      const double* nuisance_values = nullptr;
      double* nuisance_gradient = nullptr;
      long most_rows = 0;
      //// (the bytes of one chunk most_rows was counted at: never the model's N)
      double bytes_of_most_rows = 0.0;
      long N_chunks_of_most_rows = 0;
      //// (read by a scan of the closing that runs, or a scan: in its first pass; its values read there by another)
      bool upstream = false;
      bool read_in_the_first_pass = false;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> scan_checkpoints{nullptr, 0, 0};
      double scan_adjoint = 0.0;
      //// (the copies of the chunk that runs: the last made of an operation of the pool, and for a copy the one
      ////  made before it of the same operation; -1 for none)
      long last_copy = -1;
      long copy_before = -1;
      //// (read at more than one list of rows in the chunk: run once at their union, sorted, each reader at the
      ////  positions of its rows in it; the lists, in the segments of the thread)
      bool segmented = false;
      long first_segment = -1;
      long last_segment = -1;
      double running = 0;
      //// (a closing: the adjoint given to its operands at its forward, the one its node had at the last gradient)
      double seed_of_the_closing = 1.0;
      //// (an element written: how many elements were written in a row under it, this one counted)
      int writes_in_a_row = 0;
      //// (the closing that left that seed in this place: its name and rows; another one starts from 1)
      int name_of_the_seed = -2;
      long rows_of_the_seed = -1;
      long winning_row = -1;
      long count = 0;
      //// (a sort of the indices: the value of every row of its operand, numbers on the arena)
      double* values_of_every_row = nullptr;
      //// (the closing that last ran it, of which evaluation; read by an operation a later closing of the same
      ////  evaluation runs first, where the two closings meet: it keeps its values from then on)
      long run_by_closing = -1;
      long run_in_evaluation = -1;
      long run_all_rows_in_evaluation = -1;
      bool kept_for_later_closings = false;
      //// (a later closing of the evaluation read the values it kept: its mark goes on to the next evaluation)
      bool kept_values_were_read = false;
      //// (its marks in the evaluation before: 0 none, 1 marked and not read, 3 marked and read, 6 marked and not
      ////  read twice in turn, 4 kept no more since)
      int marks_before = 0;
      //// (the column vectors of vars that hold it now)
      int holders = 0;
      bool was_held_at_seed0 = false;
      //// (the slice its workspace bound for its adjoints; in a plan of a closing with adjoints it is lent one of
      ////  the plan's instead, from its first reader's reverse to its own: by which plan, which alone gives it
      ////  its own back)
      double* own_adjoints = nullptr;
      const void* adjoints_lent_by = nullptr;
      //// (the slice its workspace bound for its values; an indexed write that keeps every row, in a plan where
      ////  it alone reads its first operand, holds that operand's values instead: by which plan)
      double* own_values = nullptr;
      const void* values_lent_by = nullptr;
      //// (with the report on, in a closing that reads values only: an earlier closing of the evaluation ran
      ////  it, and the rows it had kept when this closing started)
      bool ran_before_this_closing = false;
      long rows_kept_before_this_closing = 0;
      //// (with the report on: the rows the closings that read values only have run it at in this evaluation,
      ////  a mark each, on the arena of the evaluation)
      unsigned char* rows_run_for_values = nullptr;
      long evaluation_of_the_rows_run = -1;
      //// (an element read of a held operation: that operation; for the operation read, the first element read of the
      ////  evaluation, how many there were and how many are reversed, and their adjoints, given to its rows at once
      ////  by the reverse of the first one when they are many; numbers on the arena of the evaluation)
      long element_of = -1;
      long first_element_read = -1;
      long evaluation_of_the_element_reads = -1;
      long element_reads = 0;
      long element_reads_reversed = 0;
      bool element_reads_at_once = false;
      bool element_reads_have_adjoints = false;
      double* adjoints_of_the_element_reads = nullptr;
      double* c09_deferred_element_adjoints = nullptr;
      long c09_deferred_element_adjoints_eval = -1;
      //// (the columns of the scratch: 3; a row sum of NicoSIMD's its derivatives, its one-value operands and its work)
      int scratch_columns = 3;
      //// (the chunk a chain's forward last ran in: its middle function steps' values in its scratch are of it)
      long chain_steps_of_chunk = -1;
      long chain_steps_first = -1;
      long chain_steps_count = -1;
      bool carry_only_in_scan_pass = false;
      bool lse_packet_ready = false;
      int lse_segment = -1;
      long lse_begin = 0;
      long lse_end = 0;
      double lse_p_before = 0.0;
      //// (the last row of it read as a var, and how many rows before it were read one after the other)
      long last_row_read_as_a_var = -2;
      long rows_read_as_vars_one_after_the_other = 0;
      long workspace_rows = 0;
      //// (its last binding into the connected blocks: the place it started at and ended at, and what it bound; the
      ////  same binding from the same place gives the same views, so it is not made again)
      int bound_block = -1;
      long bound_used = -1;
      int bound_end_block = -1;
      long bound_end_used = -1;
      long bound_cols = -1;
      int bound_scratch_columns = -1;
      bool bound_gathers = false;
      bool bound_with_adjoints = false;
      //// (its last binding was pure: the adjoints skipped in a closing of values only, scratch and gathered
      ////  columns in the closing's shared temps; a binding that is not pure binds it again)
      bool bound_pure = false;
      std::uint64_t bound_temp_gen = 0;
      bool bound_concatenates = false;
      unsigned char chain_fusions = 0;
      Eigen::Map<Eigen::Matrix<double, -1, 1>> small_values{nullptr, 0};
      Eigen::Map<Eigen::Matrix<double, -1, 1>> small_adjoints{nullptr, 0};
      double* small_values_storage = nullptr;
      double* small_adjoints_storage = nullptr;
      long small_capacity = 0;
      double (*forward_of_the_closing)(operation&, long, long) = nullptr;
      void (*reverse_of_the_closing)(operation&, long, long, double) = nullptr;
      const stan::math::var* (*replay)(operation&) = nullptr;
      //// (a call replayed at some of its rows only, valid while its replay is the one it was set with)
      const stan::math::var* (*replay_at_rows)(operation&, const long*, long) = nullptr;
      const stan::math::var* (*replay_at_rows_of)(operation&) = nullptr;
      //// (a call that reads an index read's source at its rows itself: the index, the index read it read, and
      ////  the call's own replays, run with that index read put back as its operand)
      const int* index_of_the_gathered_operand = nullptr;
      operand index_read_it_reads;
      const stan::math::var* (*replay_of_the_reader)(operation&) = nullptr;
      const stan::math::var* (*replay_at_rows_of_the_reader)(operation&, const long*, long) = nullptr;
      const stan::math::var* whole = nullptr;
      //// (the elements of an array that holds it, read one at a time (a[n]): the vars of those read in this
      ////  evaluation, in a room of the numbers of the evaluation, none until its first read; how many rows the room
      ////  has, the evaluation it was taken in and the operation it was taken for, so a copy of this record takes its own)
      stan::math::var* room_of_its_held_reads = nullptr;
      long rows_of_its_room = 0;
      long evaluation_of_its_room = -1;
      long operation_of_its_room = -1;
      //// (its last part made at rows in this evaluation, with a copy of those rows: a second reader of the same rows
      ////  takes it instead of making it again)
      const stan::math::var* part = nullptr;
      const long* rows_of_the_part = nullptr;
      long n_of_the_part = 0;
      //// (stays: 16 bytes holding the pointer of the call's own object, a fixed size; never data of the model)
      alignas(16) unsigned char call_object[16];
      long evaluation_its_operands_were_marked = -1;
      long rev_mask_closing = -1;
      //// (the evaluation in which a closing of one row that reads values only last kept all its rows for it, and
      ////  the last evaluation in which its kept values were read: by a closing, a read of one row or a gather; kept
      ////  from one evaluation to the next, as its marks are; in the room left at the end of the operation)
      long evaluation_all_its_rows_were_kept_for_one_row = -1;
      long evaluation_its_kept_values_were_last_read = -1;
      std::size_t created_var_stack_size = 0;
      bool multiplies_chunks = false;
      //// (cut GLM1: a closing whose stock value has terms made once over all N (its size terms, a one number's term),
      ////  given the chunks' sum after the last chunk, in stock's order; and its one-number partials finished from their
      ////  seed-free sums there, before their seed)
      double (*value_made_once_of_the_closing)(const operation&, const double) = nullptr;
      // void (*finish_of_the_one_numbers)(operation&) = nullptr;
      //// (cut AOV2: given the seed too, so a closing whose small partials go to its own adjoint pointers adds seed
      ////  times their sums there once; and the place of those sums in the record's small room)
      void (*finish_of_the_one_numbers)(operation&, const double) = nullptr;
      //// (cut PL2: a closing with stock's plain LOG_ZERO return: whether its deciding operands meet it, read before the
      ////  chunks, 1 met, 0 not, -1 when one is held; and the call's state, 0 none, 1 the whole call met it (one stock
      ////  call), 2 rows of this loop chunk met it (a loop's consumer, stock's call a row))
      int (*meets_a_whole_call_return_of_the_closing)(const operation&) = nullptr;
      int log_zero_of_stocks_call = 0;
      long place_of_the_closings_own_partials = 0;
      //// (cut SZ1: the place of a closing's value sums carried across the chunks of a pass, stock's S of a vector
      ////  operand's (S N) / size(x), in the record's small room, under bit 30 of the small mask)
      long place_of_the_closings_carried_sums = 0;
      //// (cut GLM1 b: true only while a driver that applies value_made_once_of_the_closing after the last chunk runs
      ////  this closing (run_the_closing, the together run); a loop's consumer, whose rows are stock's calls one by one,
      ////  runs it without, so its chunks keep their own terms)
      bool its_value_is_made_once = false;
      //// (the whole value of a closing whose chunks are joined by log_sum_exp, for a closing whose adjoints read it
      ////  (log_mix: exp(lambda - the whole value)))
      double whole_value_of_the_closing = 0.0;
      //// (cut MF1: a closing's chunk's first row, set by its driver before forward_of_the_closing, 0 where rows are
      ////  given, so a check's message names stock's row)
      long first_row_of_the_chunk = 0;
      //// (cut MF1 (ii): stock checks each argument over all its rows, in its order, before anything else; a closing's
      ////  checks run chunk by chunk, each numbered by its call order inside the closing's value (the ordinal, set 0
      ////  with first_row_of_the_chunk). The failure kept is the one of the lowest ordinal seen, replaced only by a lower
      ////  one, so it is the first check in stock's order at its first failing row; it is thrown after the pass over all
      ////  the chunks. Filled only once a check has failed, on the exception path)
      mutable int check_ordinal_of_the_chunk = 0;
      mutable int ordinal_of_the_kept_failure = -1;
      mutable std::exception_ptr kept_failure_of_a_check;
      //// (cut MF1 (iv): set only while one of the six drivers runs this closing's forward and catches the chunk's tag,
      ////  so the tag never leaves them; and whether this chunk's checks failed, so its reverse is skipped)
      mutable bool its_driver_catches_a_failed_check = false;
      mutable bool its_chunk_failed_a_check = false;
      //// (cut MF1 (iii): a fused loop's consumer runs stock's per-row calls, so its failure is keyed by (row, ordinal),
      ////  its text the scalar form, and a failure does not end the chunk; the kept failure's row)
      mutable bool its_checks_are_a_loops_rows = false;
      mutable long kept_row_of_the_failure = -1;
      //// (cut VR1: a closing that needs its whole column for its value and its reverse (variance, sd): W, R numbers of
      ////  the evaluation's workspace filled in the first pass, then its diff in place; and sd's sum of squares)
      double* whole_column_of_the_closing = nullptr;
      double sum_of_squares_of_the_closing = 0.0;
      //// (cut SD1: stock's edge to a one-number operand takes adj times S, S its own sum of the partials, once. While
      ////  its driver runs one seed over every chunk of a pass, a closing's one-number operand j keeps its partials
      ////  seed-free, summed chunk by chunk into slot j, bit j of the mask set, and the seed times each sum is added
      ////  into operand j's node once after the last chunk; max_operands numbers carved once for the record)
      bool its_one_numbers_wait_for_the_seed = false;
      unsigned int one_numbers_waiting_for_the_seed = 0u;
      double* seed_free_sums_of_the_one_numbers = nullptr;
      //// (cut SD1 b: the same for a small vector operand (a GLM's weights, its cut-points): its chunk's partials summed
      ////  seed-free in the record's room, each operand's entry its length, its stride, then its sums; slot j of the
      ////  one numbers holds the entry's place; the room carved by carve_in_place_of at the size its entries need.
      ////  Slot j holds a one-number sum or a small operand's place, never both: an operand is only one of the two)
      unsigned int small_operands_waiting_for_the_seed = 0u;
      double* seed_free_sums_of_the_small_operands = nullptr;
      long room_of_the_small_operands = 0;
      long used_of_the_small_operands = 0;
      //// (cut G12p: the record's own place in its own list (the pool's taken count, or the clones'), set where it is
      ////  taken; so a loop chunk's seeded pass tests the op it WRITES, which a plan's bind can point at another record
      ////  than the operand's own)
      long index_in_its_list = -1;
      bool in_the_clones = false;
      //// (cut XR1-P: in the probe, an operation a loop chunk's flush would have given back; it is kept taken, and a
      ////  read of one of its rows is the read sampling would make of a given-back operation)
      bool given_back_in_the_probe = false;

};
//// (cut XR1-P: the probe of r3, one gradient in a fresh child before sampling: its flushes give nothing back, write
////  the POISON word into the first word of every vari they would give back and mark every operation they would, so a
////  later read of one is seen; set from R by .C before the probe's gradient, never in sampling)
inline std::atomic<bool> c09_the_probe_of_the_process{false};
constexpr std::uintptr_t c09_poison_word = 0xC09D0BADC09D0BADULL;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
static_assert(offsetof(operation, forward) == 0, "operation forward at 0");
static_assert(offsetof(operation, reverse) == 64, "operation reverse at 64");
static_assert(offsetof(operation, rows) == 128, "operation rows at 128");
static_assert(offsetof(operation, gathered) == 224, "operation gathered at 224");
static_assert(offsetof(operation, operands) == 1088, "operation operands at 1088");
static_assert(sizeof(operation) % 64 == 0, "sizeof(operation) cache-line aligned");
#pragma GCC diagnostic pop
//// (cut MF1 (ii): a closing's kept check failure, cleared before its passes and thrown after each pass over all the
////  chunks, before its value is used: the first check in stock's order, at its first failing row)
inline void clear_the_kept_failure_of_a_check(const operation& c) {

      c.ordinal_of_the_kept_failure = -1;
      c.kept_failure_of_a_check = nullptr;
      c.kept_row_of_the_failure = -1;
      //// (cut MF1 (iii): no loop flag left from a run a real exception ended)
      c.its_checks_are_a_loops_rows = false;

}
struct the_chunk_has_a_failed_check;
//// (cut MF1 (iii), the checker's condition: under the loop flag a failure does not end the chunk, so every argument's
////  earliest row competes; a closing whose checks guard memory (an outcome used as an index, a size) calls this after
////  its last check and before any line that reads a checked number as an index, and the chunk ends here)
inline void the_checks_of_this_chunk_are_done(const operation& op);
inline void throw_the_kept_failure_of_a_check(const operation& c) {

      if (c.ordinal_of_the_kept_failure < 0) return;
      const std::exception_ptr kept = c.kept_failure_of_a_check;
      clear_the_kept_failure_of_a_check(c);
      std::rethrow_exception(kept);

}
//// (cut MF1 (iv): the tag a closing's failed check throws, once its failure is kept, to end its chunk: every later
////  check of the chunk has a higher ordinal, so it could never be the one thrown, and the rest of the chunk's body
////  never runs on a row that failed. It is not a std::exception and is caught only by
////  forward_of_the_closing_in_stocks_order, the one place that sets the flag)
struct the_chunk_has_a_failed_check {};
inline void the_checks_of_this_chunk_are_done(const operation& op) {

      if (op.its_checks_are_a_loops_rows && op.its_driver_catches_a_failed_check && op.ordinal_of_the_kept_failure >= 0) {
            throw the_chunk_has_a_failed_check{};
      }

}
struct the_driver_catches_a_failed_check {

      const operation& c;
      explicit the_driver_catches_a_failed_check(const operation& c_of_the_driver)
          : c(c_of_the_driver) {
            c.its_driver_catches_a_failed_check = true;
      }
      ~the_driver_catches_a_failed_check() {
            c.its_driver_catches_a_failed_check = false;
      }

};
//// (the chunk's forward of a closing, run by one of the six drivers: false when its checks failed, the failure kept
////  for the throw after the pass, so the driver skips this chunk's reverse and reads nothing of its outputs)
inline bool forward_of_the_closing_in_stocks_order(operation& c,
                                                   const long b,
                                                   const long n,
                                                   double& value_of_the_chunk) {

      const the_driver_catches_a_failed_check guard(c);
      c.its_chunk_failed_a_check = false;
      try {
            value_of_the_chunk = c.forward_of_the_closing(c, b, n);
      } catch (const the_chunk_has_a_failed_check&) {
            c.its_chunk_failed_a_check = true;
            value_of_the_chunk = 0.0;
      }
      return !c.its_chunk_failed_a_check;

}

//// (the payloads of a node and their steps are kept in the prediction, one array for each operand, every node at
////  its place: one row on is then one add at each of the most_nodes_of_a_row places, with no walk of the nodes;
////  they were here before: std::uintptr_t payloads[2]; std::uintptr_t steps[2])
struct pattern_of_a_recorded_node {

      int name = -1;
      //// (stay, this one and kinds / indices below: one slot for each of the two arguments, a fixed count)
      bool numbers[2] = {};
      //// (an argument's kind, 0 to 3: a byte each, so the prediction with its arrays below stays in the thread's
      ////  state; int before)
      signed char kinds[2] = {};
      long indices[2] = {};

};
//// (the key of a scalar call in the lean path: its name and which of its operands are numbers, in one word)
__attribute__((always_inline)) inline int key_of_a_call(const int name,
                                                        const bool first_is_a_number,
                                                        const bool second_is_a_number) {

      return static_cast<int>(static_cast<unsigned>(name) << 2) | (first_is_a_number ? 1 : 0)
             | (second_is_a_number ? 2 : 0);

}
//// (a number written into its place by a store of its own, never joined with the stores of its neighbours into one
////  wide store: the next scalar call of the row reads it at once, one number at a time, and a narrow read of a
////  wide store just made waits until that store is done)
template <typename T>
__attribute__((always_inline)) inline void written_on_its_own(T& place,
                                                             const T value) {

      *static_cast<volatile T*>(&place) = value;

}
struct prediction_of_a_recurrence {

      //// (hot confirmed-row fields packed together at the front of the struct)
      bool fast = false;
      std::uint16_t cols_written_in_row = 0;
      //// (the nodes of the row held so far, on the general path; on the lean path the ring's next sequence less
      ////  the row's first gives them, and this stays 0)
      int matched = 0;
      int n_nodes = 0;
      int value_index = 0;
      int n_sources_with_no_recurrence = 0;
      int lean_nodes = 0;
      int lean_nodes_of_the_rows = 0;
      long held = -1;
      std::uintptr_t held_plus_one = 0;
      std::uintptr_t source0_plus_one = 0;
      long row = 0;
      long sequence = 0;
      long expected_next_sequence = 0;
      std::uintptr_t expected_value_handle = 0;
      long stride = 0;
      long* next_of_the_ring = nullptr;
      segment_of_a_recurrence* segment = nullptr;
      //// (the lean path of the scalar calls: a row whose every node takes its operands as payloads, none from a
      ////  column of vars made in the rows. Each call of the row confirmed is matched by its key and its two
      ////  payloads at the place the ring's next sequence gives, row's first sequence on; nothing counted but the
      ////  ring's next. lean_nodes: the nodes it matches, n_nodes while the row is confirmed and none of its calls
      ////  went into the ring, else 0; lean_nodes_of_the_rows: n_nodes for a prediction it can take, else 0)
      //// (stay, this one and payloads below: one key for each node slot of a row's code, most_nodes_of_a_row a
      ////  fixed count of the code's shape; never data of the model)
      int keys[most_nodes_of_a_row] = {-1, -1, -1, -1, -1, -1, -1, -1};
      //// (what each node's first and second operand is at the row predicted: the bits of its var or handle, or
      ////  its number; and the compact list of slots whose payload changes from one row to the next, skipping
      ////  constant/scalar slots with zero step)
      std::uintptr_t payloads[2][most_nodes_of_a_row] = {};
      std::uintptr_t moving_steps[2 * most_nodes_of_a_row] = {};
      unsigned char moving_indices[2 * most_nodes_of_a_row] = {};
      int n_moving_payloads = 0;
      //// (stays: one slot for each operand, max_operands = 16 the engine's fixed count; never data of the model)
      long sources_with_no_recurrence[max_operands] = {};
      //// (cold setup and general-path fields)
      int n_segments = 0;
      int n_operands = 0;
      long recurrence = -1;
      ring_of_the_thread* ring = nullptr;
      operation* op = nullptr;
      recurrence_of_an_operation* rec = nullptr;
      //// (stay, this one and used / sources below: the node slots of a row's code and one slot for each operand,
      ////  fixed counts of the code's shape; never data of the model)
      pattern_of_a_recorded_node nodes[most_nodes_of_a_row];
      bool used[max_operands] = {};
      const operation* sources[max_operands] = {};
      //// (stays: the operand slots, max_operands = 16 the engine's fixed count; each names its data, never holds it)
      operand operands[max_operands];

};
static_assert(most_nodes_of_a_row == 8, "prediction_of_a_recurrence::keys holds 8");
//// (the nodes of the row the prediction holds: on the lean path the ring's next sequence less the row's first,
//// none before the row's first call; else those counted)
__attribute__((always_inline)) inline int nodes_held_by_the_prediction(const prediction_of_a_recurrence& prediction) {

      if (prediction.lean_nodes > 0) {
            const long taken = *prediction.next_of_the_ring - prediction.sequence;
            return taken > 0 ? static_cast<int>(taken) : 0;
      }
      return prediction.matched;

}
//// (s7j: the column of vars made in the rows argument j of node reads, held as index -2 - m; none for any other)
__attribute__((always_inline)) inline stan::math::var* column_of_an_argument_of(
    const prediction_of_a_recurrence& prediction,
    const pattern_of_a_recorded_node& node,
    const int j) {

      if (node.kinds[j] != an_operand || node.indices[j] >= -1 || node.numbers[j]) {
            return nullptr;
      }
      return const_cast<stan::math::var*>(prediction.operands[-2 - node.indices[j]].vars);

}
__attribute__((always_inline)) inline double* number_column_of_an_argument_of(
    const prediction_of_a_recurrence& prediction,
    const pattern_of_a_recorded_node& node,
    const int j) {

      if (node.kinds[j] != an_operand || node.indices[j] >= -1 || !node.numbers[j]) {
            return nullptr;
      }
      return const_cast<double*>(prediction.operands[-2 - node.indices[j]].numbers);

}
//// (the nodes of the predicted row its scalar calls gave, held in the prediction: written into the ring at
//// their own sequences, as each call would have written them; evict: a node of the evaluation the ring comes
//// round to is kept, as a call keeps it)
inline void write_the_held_nodes_into_the_ring(prediction_of_a_recurrence& prediction,
                                               const bool evict);

//// one list of rows a reader asks of an operation in the chunk: the reader's operand, the rows ([b, b + count)
//// for none), the next list of the same operation
struct segment_of_the_rows {

      operand* reader = nullptr;
      const long* rows = nullptr;
      long count = 0;
      long next = -1;

};
//// the plan of a closing, made once at its first chunk and followed by every later one: its operations in the order
//// they take their rows (the closing, then the last first), each with the lists of rows its readers give it (the
//// operand i of a reader; its rows and their count in the chunk that runs)
//// (with the report on: the rows an operation ran at in a closing that reads values only although an earlier
//// closing of the evaluation had run it: where it had kept some of its rows, where it is marked to keep its
//// values and had kept none, where it is not marked)
//// (with the report on: more counts, on the heap, made at the first report: the thread's own variables have
//// room for a few thousand bytes only; the rows run twice by the name of the operation, and the name and rows
//// of the operation made at each place of the pool by the evaluation before)
struct lists_of_a_kind {

      //// (stay, this one and rows below: one count for each of the six kinds of list, a fixed count of the report)
      long times[6] = {};
      long rows[6] = {};

};
struct more_counts_of_the_report {

      std::map<int, long> rows_run_twice_by_name;
      std::vector<std::pair<int, long>> operations_before;
      //// (the lists of rows that are no slice, by what reads them and why; one mark for each row of a list)
      std::map<std::string, lists_of_a_kind> lists_by_kind;
      std::vector<unsigned char> marks;

};
struct rows_run_again {

      long kept_in_part = 0;
      long marked_none_kept = 0;
      long not_marked = 0;

};
struct step_of_the_plan {

      operation* x = nullptr;
      long first_list = 0;
      long lists = 0;
      //// (every reader gives it the same list of rows: where that list and its count are, read by each chunk with no
      ////  walk of its readers; a count at nullptr is the chunk's own)
      const long* const* rows_from = nullptr;
      const long* count_from = nullptr;
      //// (and where the first of those rows is, when the list is none)
      const long* first_from = nullptr;
      //// (the steps of the operations it reads, in the thread's read steps)
      int first_read_step = 0;
      int read_steps = 0;
      //// (read at lists of rows that differ, which held no row twice at the chunk before: the lists are put end
      ////  to end, each reader at its own stretch of them, with no search for a row two of them hold)
      bool lists_end_to_end = false;
      bool one_source = false;
      //// (the branch it took in the last walk of the plan kept for the chunks after it: 0 not reached, 1 its
      ////  operands waited, 2 no row in the chunk, 3 its kept values read)
      signed char walked = 0;
      //// (an indexed write that keeps every row and alone reads its first operand, which is bound at the same
      ////  rows: the two hold the same values, and the same adjoints in a closing that has any)
      bool in_place = false;
      bool has_in_place_reader = false;

};
//// (an operation with rows in a chunk that follows the plan, how many and the first of them when they follow one
////  another: read side by side by the chunk's forward and reverse, with nothing read of the operation's line of
////  the rows; less than none: it reads its kept values in this chunk, at that many rows taken from minus one)
struct operation_with_rows {

      operation* x = nullptr;
      long count = 0;
      long first = 0;

};
//// (how far on a pass of a chunk asks for the line it reads of an operation's record, and for its values)
constexpr long records_asked_ahead = 6;
constexpr long values_asked_ahead = 3;
struct list_of_the_plan {

      operation* reader = nullptr;
      operand* o = nullptr;
      int i = 0;
      const long* rows = nullptr;
      long count = 0;
      long first = 0;

};
struct bypass_candidate_step {

      int step_w = 0;
      int src0_step = -1;
      int src1_step = -1;
      signed char kind = 0;

};
struct bypass_cache_undo {

      const double** col_slot = nullptr;
      const double* old_col = nullptr;
      operation** held_slot = nullptr;
      operation* old_held = nullptr;

};
struct bypass_recipe_bind {

      const double** col_slot = nullptr;
      const double* new_col = nullptr;
      operation** held_slot = nullptr;
      operation* new_held = nullptr;

};
struct active_bypass_entry {

      int cand_idx = 0;
      int target_step = -1;
      signed char subkind = 0;

};
//// (records made once and kept, each where it was made, so what points to one stays good: side by side in
////  blocks of whole large pages of 2 MiB, which the system is asked to back with its large pages; it only grows)
template <typename T>
class records_on_large_pages {

      static constexpr std::size_t large_page = 64;
      static constexpr std::size_t shift = 5;
      static constexpr std::size_t records_of_a_block = std::size_t{1} << shift;
      std::vector<T*> blocks_;
      T* first_block_ = nullptr;
      std::size_t size_ = 0;

 public:
      records_on_large_pages() = default;
      records_on_large_pages(const records_on_large_pages&) = delete;
      records_on_large_pages& operator=(const records_on_large_pages&) = delete;
      ~records_on_large_pages() {

            for (std::size_t k = 0; k < size_; k++) (*this)[k].~T();
            for (T* block : blocks_) ::nico::made_once_per_chain::release(block);

      }
      std::size_t size() const {

            return size_;

      }
      //// (the records the blocks already taken can hold: what is sized to the pool takes this, so it grows only when
      ////  the pool takes a block, never on a later evaluation that reaches further into blocks the pool already has)
      std::size_t capacity() const {

            return blocks_.size() * records_of_a_block;

      }
      __attribute__((always_inline)) T& operator[](const std::size_t k) {

            if (__builtin_expect(k < records_of_a_block, 1)) return first_block_[k];
            return blocks_[k >> shift][k & (records_of_a_block - 1)];

      }
      __attribute__((always_inline)) const T& operator[](const std::size_t k) const {

            if (__builtin_expect(k < records_of_a_block, 1)) return first_block_[k];
            return blocks_[k >> shift][k & (records_of_a_block - 1)];

      }
      T& emplace_back() {

            if (size_ == blocks_.size() * records_of_a_block) {
                  const std::size_t bytes
                      = (records_of_a_block * sizeof(T) + large_page - 1) / large_page * large_page;
                  T* block = static_cast<T*>(::nico::made_once_per_chain::take(large_page,
                                                                                bytes,
                                                                                "a block of the engine's kept records"));
                  //// (no madvise(MADV_HUGEPAGE): a fault that must first make a large page out of small pieces
                  ////  can hold the thread for many seconds on a machine whose memory is in small pieces)
                  blocks_.push_back(block);
                  if (blocks_.size() == 1) first_block_ = block;
            }
            T* made = new (&(*this)[size_]) T();
            ++size_;
            return *made;

      }
      void resize(const std::size_t n) {

            while (size_ < n) emplace_back();

      }

};
inline std::atomic<std::uint64_t>& phase2_model_epoch() noexcept {

      static std::atomic<std::uint64_t> epoch{1ULL};
      return epoch;

}
struct shared_closing_temps_of_the_thread {

      struct written_matrix_element {

            const void* matrix = nullptr;
            long evaluation = -1;
            long row = -2;
            int distinct_rows = 0;
            int writes = 0;

      };
      written_matrix_element matrix_write_last[32] = {};
      int matrix_write_next = 0;
      static constexpr int max_depths = 16;
      bool with_adjoints[max_depths] = {};
      bool has_retired[max_depths] = {};
      double* temp[max_depths] = {};
      long cap[max_depths] = {};
      std::uint64_t gen[max_depths] = {};
      std::vector<double*> retired[max_depths];
      std::uint64_t ws_reserved_epoch = 0ULL;
      //// (the bytes of one chunk the headroom was reserved at, and after the first reverse: never the model's N)
      double ws_reserved_bytes = -1.0;
      long ws_reserved_N_chunks = -1;
      std::uint64_t ws_after_epoch = 0ULL;
      double ws_after_bytes = -1.0;
      long ws_after_N_chunks = -1;
      struct compact_patch {
            operation* op;
            double* dst;
            long len;
            bool is_flag;
      };
      void* kept_value_arena = nullptr;
      void (*free_kept_value_arena)(void*) = nullptr;
      long kept_value_eval = -1;
      int kept_cur_peak_blk = 0;
      int kept_prev_peak_blk = 0;
      std::vector<long> kept_op_ids;
      std::vector<compact_patch> compact_patches;
      ~shared_closing_temps_of_the_thread() {

            if (kept_value_arena != nullptr && free_kept_value_arena != nullptr) {
                  free_kept_value_arena(kept_value_arena);
                  kept_value_arena = nullptr;
            }

            for (int d = 0; d < max_depths; d++) {
                  for (double* p : retired[d]) ::nico::made_once_per_chain::release(p);
                  retired[d].clear();
                  has_retired[d] = false;
                  ::nico::made_once_per_chain::release(temp[d]);
                  temp[d] = nullptr;
                  cap[d] = 0;
            }

      }

};
struct state_of_the_thread {

      int inside = 0;
      long local_completed = 0;
      std::uint64_t local_model_epoch = 0ULL;
      //// (the bytes of one chunk the kept set-ups were made for: a change of them, which bumps no model epoch, is a
      ////  change of the chunks; never the model's N, whose every change comes through a setter that bumps the epoch)
      double local_bytes_of_one_chunk = -1.0;
      long local_N_chunks = -1L;
      std::uint64_t zero_adjoints_epoch = 0ULL;
      long zero_epoch_node_eval = -1L;
      prediction_of_a_recurrence recording;
      //// (the one place of the nuisance reads of a chunk: held in off_tls_aux_tables, as the state of the thread
      ////  stays within 4096 bytes (the static_assert after it))
      // struct place_of_the_reads_at_a_chunks_rows {
      //       long evaluation = -1L;
      //       std::size_t depth = 0;
      //       std::size_t start_of_the_scope = 0;
      //       std::size_t stack_after = 0;
      //       double* numbers = nullptr;
      //       long room = 0;
      //       long used = 0;
      // } place_of_the_nuisance_reads;
      ~state_of_the_thread() {

            delete shared_temps;
            shared_temps = nullptr;

      }

      //// (an operation never moves once made, so what points into it (its index, its rows) stays valid)
      records_on_large_pages<operation> pool;
      //// (the plans of the closings that run, the innermost last; made once and kept; the closings entered so far: a
      ////  plan holds only while no other closing has run, as one can give the same operations other rows)
      std::vector<step_of_the_plan> steps;
      std::vector<list_of_the_plan> lists;
      std::vector<int> read_steps;
      //// (a chunk that follows the plan: the operations with rows in it, readers first; the steps a reader gave rows
      ////  to and that wait their turn, one bit each; the chunks that followed a plan so far)
      std::vector<operation_with_rows> active;
      long active_used = 0;
      std::vector<std::uint64_t> waiting_steps;
      long chunks_prepared = 0;
      long closings_entered = 0;
      //// (with NICO_AUTO_CHUNKING_REPORT set, in the evaluation that runs: the closings that read values only, the
      ////  times an operation ran in a chunk of theirs and the rows it ran, the times one read its kept values; the
      ////  same for the closings with adjoints)
      long reported_closings_of_values = 0;
      long reported_numbers_kept = 0;
      long reported_operations_that_kept = 0;
      long reported_runs_of_values = 0;
      long reported_rows_of_values = 0;
      long reported_kept_reads = 0;
      long reported_runs_with_adjoints = 0;
      long reported_rows_with_adjoints = 0;
      long reported_runs_again = 0;
      long reported_rows_again = 0;
      std::map<int, rows_run_again> reported_rows_again_by_name;
      long reported_rows_run_twice = 0;
      long reported_stan_calls_not_by_own_body = 0;
      long reported_stan_calls_by_own_body = 0;
      long reported_stan_elem_or_scalar_glm = 0;
      long reported_nico_calls = 0;
      more_counts_of_the_report* more_reported = nullptr;
      //// (the lists of rows of the chunk being prepared, made once and kept; the operands given positions, given
      ////  back none at the chunk's end)
      std::vector<segment_of_the_rows> segments;
      std::vector<operand*> given_positions;
      std::vector<long> connected;
      std::vector<char> marked;
      std::vector<int> rel_id;
      //// (the closing that runs: its operations in order, copies included; the copies of the evaluation, made once
      //// and kept; the operands given a copy, given back at its end)
      std::vector<operation*> order;
      //// (the order of a chunk with its copies, each right after the operation it copies)
      std::vector<operation*> order_with_the_copies;
      std::deque<operation> clones;
      long clones_taken = 0;
      std::vector<std::pair<operand*, operand>> given_a_copy;
      //// (a closing that reads values only: the operands given the kept values of their operation, given back at
      ////  its end; the operations that keep the values they make in it)
      std::vector<std::pair<operand*, operand>> given_kept_values;
      std::vector<long> keepers;
      void* row_requests = nullptr;
      void (*prepare_rows)(void*, operation&, long, long, bool) = nullptr;
      //// (the recurrences of the evaluation, made once and kept)
      std::deque<recurrence_of_an_operation> recurrences;
      long recurrences_taken = 0;
      //// (a closing with a scan: its pass, 1 the chunks in order, 2 from the last)
      int pass_of_the_scans = 0;
      bool in_scan_checkpoint_prepass = false;
      const void* tape = nullptr;
      std::size_t depth = 0;
      std::size_t stack_at_the_start = 0;
      bool open = false;
      bool chunking_storage_prepared = false;
      long taken = 0;
      std::size_t whole_rotate_shift = 0;
      long evaluations = 0;
      long closings_run = 0;
      //// (the evaluation whose kept values lie in the thread's blocks of kept values)
      long evaluation_of_the_kept_numbers = -1;
      //// (the evaluations whose reverse pass ran: one the model stopped before it, at a point the model
      ////  rejected, made only part of the workspaces, and the first after it makes the rest)
      bool reverse_ran = false;
      long completed = 0;
      //// (the operation whose row a value read read last, every row of which this evaluation keeps: a read of
      ////  another of its rows in the same evaluation reads there at once; forgotten when its place is made
      ////  again)
      //// (the last four operations whose kept values were read, indexed by (k + 1) & 3)
      //// (stays: four slots of kept reads, a fixed count; each names its read, never holds the model's data)
      fast_kept_read_slot fast_kept_slots[4] = {};
      int stan_bodies = 0;
      const char* evaluation_frame = nullptr;
      const char* stan_body_frame = nullptr;
      int reader = -1;
      double workspace_bytes = 0;
      double indexed_write_bytes = 0;
      double made_after_the_first = 0;
      double rows_made_whole = 0;
      shared_closing_temps_of_the_thread* shared_temps = nullptr;

};
//// (the thread's own variables of a library opened at run time have room for a few thousand bytes: the state
////  holds no array of its own; a workspace is made once on the heap and held here by its pointer)
static_assert(sizeof(state_of_the_thread) <= 4096, "the state of the thread holds an array of its own");
struct kept_places_of_the_thread;
struct kept_set_ups_of_the_thread;
struct marks_of_the_operations_made;
struct tail_row_fold_state;
struct pool_of_buffers_of_vars;
struct blocks_of_the_thread;
struct block_of_the_parameters;
struct walk_of_written_elements;
struct gp_chol_thread_state;
struct part_memo_table_of_thread;
struct off_tls_kept_index {

      unsigned long hash = 0;
      const int* integers = nullptr;
      long count = 0;
      std::pair<int, int>* rows_written = nullptr;
      long rows_written_size = 0;
      const int* taken_from = nullptr;

};
struct off_tls_index_checked_once {

      const int* integers = nullptr;
      long count = 0;
      long size = 0;
      unsigned long probe = 0;

};
struct off_tls_deserializer_vars {

      long evaluation = -1;
      int count = 0;
      //// (the first and one-past-last var of each range: two blocks of the storage made once, min(48, chunk_size)
      ////  places each, taken at the first range of each evaluation)
      long places = 0;
      const stan::math::var** lo = nullptr;
      const stan::math::var** hi = nullptr;

};
struct off_tls_nuisance_array_read {

      const void* vars = nullptr;
      std::size_t position = 0;
      Eigen::Index m = 0;
      long evaluation = 0;

};
struct off_tls_held_closing_item {

      long k = -1;
      double seed = 0.0;
      stan::math::vari* made = nullptr;

};
struct off_tls_held_closings {

      long evaluation = -1;
      int count = 0;
      off_tls_held_closing_item held[32];

};
struct off_tls_fast_row_budget {

      long evaluation = -1;
      int used = 0;
      long ops[8] = {};
      long rows[8] = {};
      stan::math::vari* vps[8] = {};

};
struct off_tls_matrix_row_cursor {

      const void* matrix = nullptr;
      long evaluation = -1;
      long row = -2;

};
struct off_tls_compact_patch {

      operation* op = nullptr;
      double* dst = nullptr;
      long len = 0;
      bool is_flag = false;

};
struct off_tls_aux_tables {

      //// (cut RG2 b: above 0 while one of Stan's throw functions or check_in_stocks_order's catch makes a check's
      ////  message; the container rule's gate lets those requests through, a rejected proposal's text, never a container)
      int check_messages_being_made = 0;
      const void* own_vec_last = nullptr;
      long own_vec_row_last = -2;
      const void* own_vec_clean_buf = nullptr;
      bool rows_slices = false;
      long chunks_begun = 0;
      const operation* last_idx_op = nullptr;
      bool skip_closing_val = false;
      bool closing_has_gather = false;
      long eval_of_num_blocks = -1;
      //// (cut C2a part B: the evaluation of the engine storages' own blocks, as eval_of_num_blocks is the numbers')
      long eval_of_engine_blocks = -1;
      //// (the one place of a chunk's reads of the nuisance block at its rows inside the chunk's nested scope
      ////  (replay_of_arena_column_with_adjoints_at_rows, operations_piece_07.hpp): carved once an evaluation from the
      ////  storage made once, given again to the next chunk's read once that scope is recovered (his BayesMVP pattern,
      ////  MVOP_lp_grad_MD_AD_fns.hpp 527-562: one place made once, reused by every chunk); the scope that holds it is
      ////  known by its depth, the size of Stan's stack at its start, and the stack's size after its last read (a
      ////  scope's stack only grows until it is recovered))
      struct place_of_the_reads_at_a_chunks_rows {
            long evaluation = -1L;
            std::size_t depth = 0;
            std::size_t start_of_the_scope = 0;
            std::size_t stack_after = 0;
            double* numbers = nullptr;
            long room = 0;
            long used = 0;
      } place_of_the_nuisance_reads;
      std::uintptr_t nan_vari_raw = 0;
      long nan_vari_eval = -1;
      const void* nan_vari_tape = nullptr;
      std::size_t nan_vari_nochain_idx = 0;
      ::nicostan::auto_chunking::chunk_workspace_struct* chunk_ws = nullptr;
      kept_places_of_the_thread* kept_places = nullptr;
      kept_set_ups_of_the_thread* kept_set_ups = nullptr;
      marks_of_the_operations_made* marks_made = nullptr;
      tail_row_fold_state* tail_fold = nullptr;
      pool_of_buffers_of_vars* var_pool = nullptr;
      blocks_of_the_thread* blocks_main = nullptr;
      blocks_of_the_thread* blocks_conn = nullptr;
      blocks_of_the_thread* blocks_kept_idx = nullptr;
      blocks_of_the_thread* blocks_eval_num = nullptr;
      //// (cut C2a part B: the engine storages' own blocks (numbers_in_storage_made_once: the *_on_the_arena and
      ////  *_kept_for_a_read buffers, the ring's pages, integers_in_storage_made_once), apart from the numbers of the
      ////  evaluation, which a loop chunk's flush can then give back alone)
      blocks_of_the_thread* blocks_engine_num = nullptr;
      blocks_of_the_thread* blocks_kept_setup = nullptr;
      blocks_of_the_thread* blocks_kept_vals = nullptr;
      block_of_the_parameters* param_block = nullptr;
      walk_of_written_elements* walk_written = nullptr;
      gp_chol_thread_state* gp_chol = nullptr;
      part_memo_table_of_thread* part_memo = nullptr;
      stack_of_the_thread thread_stack{};
      blocks_of_a_thread_without_a_tape no_tape_blocks{};
      std::vector<long> places_turn;
      std::vector<int> places_rows;
      std::vector<std::uint64_t> keys_rows;
      std::vector<long> meet_vis;
      std::vector<unsigned char> reclaim_live;
      std::vector<long> reclaim_work;
      std::vector<std::pair<long, long>> once_few;
      std::vector<std::pair<long, std::pair<long, long>>> once_few_r;
      std::vector<char> walk_seen;
      std::vector<long> walk_found;
      std::vector<unsigned> held_under;
      std::vector<long> held_touched;
      std::vector<std::pair<const void*, int>> held_read_vecs;
      std::vector<double> chain_numbers;
      std::vector<double> rec_workspace;
      std::vector<off_tls_kept_index> kept_indices_vec;
      std::vector<off_tls_compact_patch> compact_patches;
      std::vector<bypass_candidate_step> bypass_candidates;
      std::vector<bypass_cache_undo> bypass_undos;
      std::vector<active_bypass_entry> active_bypasses;
      std::vector<int> bypass_target_of_step;
      std::vector<signed char> bypass_recipe_subkinds;
      std::vector<bypass_recipe_bind> bypass_recipe_binds;
      std::vector<int> bypass_kept_active;
      off_tls_index_checked_once indices_checked[16] = {};
      int next_index_checked = 0;
      off_tls_deserializer_vars deserializer_vars{};
      off_tls_nuisance_array_read array_reads_nuisance[8] = {};
      int next_array_read_nuisance = 0;
      off_tls_held_closings held_closings{};
      off_tls_fast_row_budget fast_row_budget{};
      off_tls_matrix_row_cursor read_rows[32] = {};
      int next_read_row = 0;
      off_tls_matrix_row_cursor written_elts[32] = {};
      int next_written_elt = 0;
      off_tls_matrix_row_cursor written_rows[32] = {};
      int next_written_row = 0;
      //// (cut R0I e: the chunk_int_buffers of integers_of_a_chunk deleted with it; no reader is left)
      std::uint64_t glm_tl_epoch = 0ULL;
      long glm_tl_first_eval = -1L;
      const void* glm_tl_refs[8] = {};
      int glm_tl_count = 0;
      struct range_cse_entry {
            long evaluation = -1;
            long src_op = -1;
            long first = 0;
            long count = 0;
            long stride = 0;
            long out_op = -1;
      };
      std::array<range_cse_entry, 32> range_cse{};
      struct chunk_window_entry {
            long evaluation = -1;
            long op_k = -1;
            long b = 0;
            long n = 0;
            stan::math::var* vars = nullptr;
      };
      std::vector<chunk_window_entry> chunk_windows;
      std::vector<double> chunk_win_val_buf;
      std::vector<double> chunk_win_adj_buf;
      struct gathered_scan_entry { long scan_op; double* scan_adj; };
      struct gathered_scan_restore { operand* slot; operand saved; bool is_concat; };
      std::vector<gathered_scan_entry> gs_entries;
      std::vector<gathered_scan_restore> gs_restores;
      const void* c09_owner = nullptr;
      long c09_eval_id = -1;
      std::size_t c09_mark_vs = 0;
      std::size_t c09_mark_vn = 0;
      std::size_t c09_mark_va = 0;
      stan::math::stack_alloc::c09_checkpoint c09_mem_cp{0, nullptr, nullptr};
      //// (cut SR1c: the window a flush gave back and holds for one more chunk, its bytes left as they were, from the end
      ////  of the slot nodes made at its bottom to its old top; the pool's operations made in it, held the same way; and
      ////  the old top of the last flush, where the first row window of the chunk after it starts, so a read of the bytes
      ////  given back reaches the read note)
      stan::math::stack_alloc::c09_checkpoint c09_held_lo{0, nullptr, nullptr};
      stan::math::stack_alloc::c09_checkpoint c09_held_hi{0, nullptr, nullptr};
      stan::math::stack_alloc::c09_checkpoint c09_old_top{0, nullptr, nullptr};
      bool c09_held = false;
      long c09_held_pool_lo = 0;
      long c09_held_pool_hi = 0;
      //// (cut BC1: a function run by chunks read a column of the nuisance block while a loop chunk is open: such a column
      ////  has no node, its record adds straight into the block's gradient, so a reverse of the chunk seeded at a slot
      ////  would add there again; set where the record is bound, cleared at the chunk's open)
      bool c09_block_column_in_the_open_chunk = false;
      //// (cut G11s: the pool's place at the open of the loop chunk, so the flush knows whether the window made pool
      ////  operations, whose adjoints the seeded passes of c09_partials_of_the_slots do not zero)
      long c09_pool_at_open = 0;
      //// (cut C2a part A, R1: the place of the numbers of the evaluation at the open of the loop chunk
      ////  (place_of_the_store's four fields, kept apart, as that struct is defined after these tables), and the open
      ////  place of the window a flush holds, so a later both_back gives the two windows back together)
      long c09_store_at_open_evaluation = -1;
      int c09_store_at_open_current = 0;
      long c09_store_at_open_used = 0;
      int c09_store_at_open_given_back = 0;
      long c09_store_of_the_held_evaluation = -1;
      int c09_store_of_the_held_current = 0;
      long c09_store_of_the_held_used = 0;
      int c09_store_of_the_held_given_back = 0;
      //// (cut BS2 b: and the big requests' cursor of each)
      int c09_store_at_open_big_current = 0;
      int c09_store_of_the_held_big_current = 0;
      //// (cut F1: the last flush was refused only because its window holds a pool operation that is not a chunk
      ////  window's (a vector call made after a chunk opened), with nothing given back: a clean give-up, so the
      ////  accumulator reopens at its next cycle end with no seal mark; set false at each flush's entry)
      bool c09_flush_refused_clean = false;
      //// (cut XR1: a read of a node of an earlier cycle of the open loop chunk by a holder no flush repoints (r3: a
      ////  temporary of an expression around an _lp function's adds) was seen; and one by an element of a live heap
      ////  buffer of the chunk, which N1b's deferred flush keeps safe, seen apart)
      bool c09_xr1_seen = false;
      bool c09_xr1_seen_in_a_buffer = false;
      //// (cut VM1: the read being noted is of a node that is not a scalar vari (a var_value of a matrix), so
      ////  c09_note_outer_read runs its stop tests only and records nothing; set by the cold note around its call,
      ////  cleared there)
      bool c09_note_reads_without_record = false;
      //// (cut TS1: the adjoint a probe's operand points at, one per thread, so no two chains' threads write one shared
      ////  static)
      double probe_sentinel_adjoint_of_the_thread = 0.0;
      //// (cut G12c: the clones taken at the open (clones_taken), their own records with their own adjoints, indexed
      ////  apart from the pool)
      long c09_clones_at_open = 0;
      //// (cut G11s v2: a replay record bound while a loop chunk is open, whose replay adjoints the seeded passes do not
      ////  zero, even when its replayed operation was made before the chunk; cleared at the open)
      bool c09_replay_record_in_the_open_chunk = false;
      //// (cut G12s: the evaluation whose seeded slot pass is running, -1 between passes; an evaluation number, not a
      ////  bool, so a stop thrown inside a pass leaves nothing that a later evaluation reads)
      long c09_seeded_pass_of_the_evaluation = -1;
      std::size_t c09_chunks_flushed = 0;
      //// (the saved nodes and their adjoints: saved_nodes_of_the_flushed_chunks, made once per chain, piece_07)
      bool c09_use_saved_adjs = false;
      std::size_t c09_saved_outer_total = 0;
      long c09_window_rows = 0;
      long c09_window_adds_seen = 0;
      std::size_t c09_prev_cycle_vs = 0;
      std::size_t c09_prev_cycle_vn = 0;
      std::size_t c09_prev_cycle_buf = 0;
      std::size_t c09_min_cycle_dvs = static_cast<std::size_t>(-1);
      int c09_defer_count = 0;
      bool c09_last_flush_cross_iter = false;
      //// (the arena checkpoint at the start of the current row of the open chunk, and whether this row read a node
      ////  of an earlier row of the chunk not held by a recorded slot: then, and only then, the flush runs its probe)
      stan::math::stack_alloc::c09_checkpoint c09_row_cp{0, nullptr, nullptr};
      bool c09_earlier_row_read = false;
      //// (cut L2: the last operation whose rows lean_read_of_a_confirmed_row found to be plain reads of the nuisance
      ////  block, with its position, stride and rows; set to none wherever the thread's taken goes down, so an
      ////  operation number names one operation for as long as it is kept here)
      //// (cuts K2 and K3: the key holds eight operations, so a loop that reads up to eight columns of the nuisance
      ////  block in a cycle keeps each one's key. Its 72 numbers are the chain's vector of the workspace made once
      ////  (vector_of_the_chain<std::uintptr_t, 2611240113>(72), taken at the first read and kept here), nine rows of
      ////  eight, [k * 8 + e]: [0..7] the operation plus one, [8..15] position, [16..23] stride, [24..31] rows,
      ////  [32..39] whether it is an arena column with adjoints read through its replay (cut L1R), [40..47] its
      ////  values, [48..55] its adjoints (cut K1), and (cut Z2c) [56..63] and [64..71], the span [lo, hi) of the chunk
      ////  whose gradient places the entry's last hit zeroed. Every operation entry set to none wherever the thread's
      ////  taken goes down and at each evaluation's start, as the one key was; l2_next is the entry a miss sets next,
      ////  in turn)
      std::uintptr_t* l2_keys = nullptr;
      int l2_next = 0;
      //// (cut K3: the entry of the last hit or set, where the next read's search starts)
      int l2_last = 0;
      //// (cut B1: the bytes of one chunk, worked out once as the chunk opens, for the flush test at every cycle end)
      std::size_t c09_open_chunk_budget = static_cast<std::size_t>(-1);
      //// (cut SR1h: after a flush that gave both windows back, the bytes from the held window's low place to the start
      ////  of the given-back window's last cycle; the next cycle end tests the cycle against the smaller of this and the
      ////  budget, so a cycle that re-made nodes over a temporary of that last cycle stops by name; none otherwise)
      std::size_t c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
      //// (cut LP1: the frame of the last add that took the accumulator's cold path, a callee's add included; a frame at
      ////  or above it was live at that add, so the read test after a flush exempts only holders below it; 0 = none)
      std::uintptr_t c09_place_of_the_last_cold_add = 0;
      //// (cut F1 d: the holders, by vectors, of the operations taken in the open loop chunk (numbers at or above the
      ////  pool's place at its open); a flush of a window that took operations waits until this is 0, so no live vector
      ////  names a number the give-back would hand out again)
      long c09_window_op_holders = 0;
      //// (cut PU1: the evaluation whose cross-iteration probe is undoing its +1 pass now, else -1; a closing then adds
      ////  the exact negative of what that pass added)
      long c09_undo_of_the_probe_of_the_evaluation = -1;
      //// (cut NL2: a seeded pass met a node that adds into an array of adjoints made before the chunk (the nuisance
      ////  gradient, the adjoints of a structure of arrays) with an adjoint not 0; its add was not made, and the slot
      ////  the pass seeds is marked from this; set back by the slot pass before each seed)
      bool c09_seeded_pass_reached_an_array = false;
      //// (cut PR1: the evaluation whose cross-iteration probe is running its +1 pass now, else -1; and whether that pass
      ////  ran a closing of an operation taken before the chunk or a node with state outside the tape (SA1's sites), which
      ////  the probe's undo cannot mirror: a carried read found then stops by name in place of the undo)
      long c09_probe_pass_of_the_evaluation = -1;
      bool c09_probe_reached_an_unmirrored_site = false;
      //// (cut G2S-1 (2): the flush of the open loop chunk, as its opener would defer it (the accumulator's trampoline,
      ////  the accumulator itself, its one ra); written at every open, so while a chunk is open it names its opener, and
      ////  set back by that opener's destructor, so a gone accumulator is never called)
      void (*c09_open_chunk_flush_fn)(void*, std::uintptr_t, std::uintptr_t) = nullptr;
      void* c09_open_chunk_flush_ctx = nullptr;
      std::uintptr_t c09_open_chunk_flush_ra = 0;
      //// (cut D1: the frame of the hook, sum() or trampoline that called the flush now running: a frame slot at or
      ////  below it is in a frame that has returned, so the flush never reads or writes it; 0 = not set)
      std::uintptr_t c09_frame_of_the_flush = 0;
      //// (cut IA1: an open chunk whose adds find no cycle end: armed by the add's cold path, cleared where the cold path
      ////  sees a cycle end; the stack sizes, the arena's bytes since the chunk's open and the buf's size at the last
      ////  such add, and the notes made since it (outer reads, slot writes, copies and holders of slot nodes); the
      ////  entry of the K3 key whose index steps by one, 8 = none, set again at each open; a point of an iteration
      ////  noted at a read of it with nothing made or noted since the last add)
      bool c09_ia_armed = false;
      int c09_ia_entry = 8;
      std::size_t c09_vs_at_last_add = 0;
      std::size_t c09_vn_at_last_add = 0;
      std::size_t c09_bytes_at_last_add = 0;
      std::size_t c09_buf_at_last_add = 0;
      std::size_t c09_events_since_add = 0;
      //// (cut RC1 b: with the report on, the scalar calls past the lean path and the assigns noted under an open chunk)
      long reported_general_scalar_calls = 0;
      long reported_notes_of_assigns = 0;
      bool c09_iteration_point_noted = false;
      //// (the start of the current cycle of the open chunk: the count of the chunk's noted outer reads, taken at the
      ////  cycle's first read; the flag says it is still to be taken. The cycle's two stack sizes are in the slots log,
      ////  slots_written_by_the_flushed_chunks::cycle_vs / cycle_vn)
      Eigen::Index c09_cycle_reads = 0;
      bool c09_cycle_reads_set = false;
      //// (cut NS1: at the first cycle end whose chunk open was refused for a nested depth, the size of var_stack_, the
      ////  nested depth and the start of that nested scope; set says they are taken. Forgotten at each evaluation's start
      ////  and at each chunk that opens)
      std::size_t c09_refused_vs = 0;
      std::size_t c09_refused_depth = 0;
      std::size_t c09_refused_scope = 0;
      bool c09_refused_set = false;
      //// (the lowest and highest address of an element slot the open chunk recorded: a buffer given back during the
      ////  chunk over them gives the chunk up, so no node is ever written into a buffer that is another's now)
      std::uintptr_t c09_element_lo = ~static_cast<std::uintptr_t>(0);
      std::uintptr_t c09_element_hi = 0;
      bool c09_has_non_pool_element_slot = false;
      const void* scalar_vec_loop_target = nullptr;
      long scalar_vec_loop_last_row = -2;
      long scalar_vec_loop_rows = 0;
      int scalar_vec_loop_nodes_since_write = 0;

};
//// (the chain's flag of the scalar loop, kept in the chain's workspace made once)
inline std::uint8_t& scalar_vec_loop_armed_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().scalar_vec_loop_armed;

}
inline void destroy_off_tls_heap_ptrs(off_tls_aux_tables& a) noexcept;
struct alignas(64) heap_state_of_the_thread : state_of_the_thread {

      ring_of_the_thread ring;
      kept_heap_blocks_of_the_thread kept_heap{};
      off_tls_aux_tables aux;
      //// (817sh: the place k of the row the lean path took at each place of the model's code, by the address
      ////  of the label in each inlined copy of node_recorded; only the place tried first, always checked)
      unsigned char place_taken_at_each_place_of_the_code[1024] = {};

};
struct alignas(64) engine_tls_slab {

      engine_tls_prefix prefix;
      heap_state_of_the_thread body;

};
static_assert(offsetof(engine_tls_slab, body) == sizeof(engine_tls_prefix),
              "engine_tls_prefix immediately precedes state_of_the_thread");
__attribute__((visibility("hidden"))) inline void destroy_engine_tls_slab(void* const raw) noexcept {

      auto* const slab = static_cast<engine_tls_slab*>(raw);
      slab->body.kept_heap.armed = false;
      slab->body.kept_heap.give_back_every_block();
      delete slab->body.more_reported;
      slab->body.more_reported = nullptr;
      destroy_off_tls_heap_ptrs(slab->body.aux);
      slab->~engine_tls_slab();
      pointer_to_the_state_of_this_chain() = nullptr;
      fast_kept_reads_of_this_chain() = nullptr;
      ::nico::made_once_per_chain::release(slab);

}
inline state_of_the_thread*& pointer_to_the_state_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().state_of_the_engine;

}
//// (none on a thread with no chain, e.g. while the model's library is being loaded)
inline engine_tls_prefix* engine_prefix_if_any() noexcept {

      if (__builtin_expect(!::nico::made_once_per_chain::this_thread_has_a_chain(), 0)) {
            return nullptr;
      }
      state_of_the_thread* const s = pointer_to_the_state_of_this_chain();
      return s != nullptr ? reinterpret_cast<engine_tls_prefix*>(s) - 1 : nullptr;

}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((noinline, visibility("hidden"))) inline state_of_the_thread& make_the_state_of_this_thread() {
#pragma GCC diagnostic pop

      //// (made once for the chain, the first time it is asked for; kept in the chain's workspace, which frees it)
      ::nico::made_once_per_chain::state_of_a_chain& state_of_the_chain
          = ::nico::made_once_per_chain::state_of_this_chain();
      void* const raw = ::nico::made_once_per_chain::take(64,
                                                          sizeof(engine_tls_slab),
                                                          "the state of the engine of the chain");
      std::memset(raw, 0, sizeof(engine_tls_slab));
      auto* const slab = ::new (raw) engine_tls_slab();
      slab->prefix.kept_heap = &slab->body.kept_heap;
      slab->body.aux.compact_patches.reserve(256);
      state_of_the_chain.block_of_the_state_of_the_engine = static_cast<void*>(slab);
      state_of_the_chain.free_the_state_of_the_engine = &destroy_engine_tls_slab;
      pointer_to_the_state_of_this_chain() = &slab->body;
      return slab->body;

}
__attribute__((always_inline)) inline state_of_the_thread& state_of_this_thread() {

      state_of_the_thread* const state = pointer_to_the_state_of_this_chain();
      if (__builtin_expect(state == nullptr, 0)) {
            return make_the_state_of_this_thread();
      }
      return *state;

}
inline heap_state_of_the_thread& heap_state_of_this_thread() {

      return static_cast<heap_state_of_the_thread&>(state_of_this_thread());

}
inline ring_of_the_thread& ring_of_this_thread() {

      return heap_state_of_this_thread().ring;

}
inline off_tls_aux_tables& off_tls_aux() {

      return heap_state_of_this_thread().aux;

}
//// (cut RG2 b: the count of check messages being made on this thread, declared in storage_of_a_vector_of_var.hpp)
inline int& count_of_the_check_messages_being_made() {

      return off_tls_aux().check_messages_being_made;

}
inline ::nicostan::auto_chunking::chunk_workspace_struct*& chunk_ws_ptr_of_this_thread() {

      return off_tls_aux().chunk_ws;

}
inline bool is_on_the_stack(const void* const p) {

      const stack_of_the_thread& stack = off_tls_aux().thread_stack;
      const char* const c = static_cast<const char*>(p);
      return stack.low == nullptr || (c >= stack.low && c < stack.high);

}
inline void* bytes_of_a_thread_without_a_tape(const std::size_t bytes) {

      blocks_of_a_thread_without_a_tape& storage = off_tls_aux().no_tape_blocks;
      const std::size_t n = (bytes + 63) & ~static_cast<std::size_t>(63);
      if (storage.blocks.empty() || storage.used + n > storage.size) {
            const std::size_t size = n > (std::size_t{1} << 16) ? n : (std::size_t{1} << 16);
            char* const block = static_cast<char*>(::nico::made_once_per_chain::take(64,
                                                                                    size,
                                                                                    "a block of a thread without a tape"));
            storage.blocks.push_back(block);
            storage.used = 0;
            storage.size = size;
      }
      void* const p = storage.blocks.back() + storage.used;
      storage.used += n;
      return p;

}
template <typename T, T* off_tls_aux_tables::* M>
struct off_tls_ptr_proxy {

      operator T*() const { return off_tls_aux().*M; }
      T*& operator=(T* const v) const { return off_tls_aux().*M = v; }
      T* operator->() const { return off_tls_aux().*M; }
      bool operator==(std::nullptr_t) const { return (off_tls_aux().*M) == nullptr; }
      bool operator!=(std::nullptr_t) const { return (off_tls_aux().*M) != nullptr; }
      bool operator==(const T* const rhs) const { return (off_tls_aux().*M) == rhs; }
      bool operator!=(const T* const rhs) const { return (off_tls_aux().*M) != rhs; }
      friend bool operator==(const T* const lhs, const off_tls_ptr_proxy&) {
            return lhs == (off_tls_aux().*M);
      }
      friend bool operator!=(const T* const lhs, const off_tls_ptr_proxy&) {
            return lhs != (off_tls_aux().*M);
      }
      template <typename U = T, std::enable_if_t<!std::is_void<U>::value, int> = 0>
      U& operator*() const { return *(off_tls_aux().*M); }

};
template <typename V, V off_tls_aux_tables::* M>
struct off_tls_val_proxy {

      operator V&() const { return off_tls_aux().*M; }
      V& operator=(const V v) const { return off_tls_aux().*M = v; }
      V& operator++() const { return ++(off_tls_aux().*M); }

};
inline constexpr off_tls_ptr_proxy<const void, &off_tls_aux_tables::own_vec_last>
    own_vector_written_last{};
inline constexpr off_tls_val_proxy<long, &off_tls_aux_tables::own_vec_row_last>
    own_vector_row_written_last{};
inline constexpr off_tls_val_proxy<bool, &off_tls_aux_tables::rows_slices>
    rows_as_slices{};
inline constexpr off_tls_val_proxy<long, &off_tls_aux_tables::chunks_begun>
    chunks_begun_in_the_thread{};
inline constexpr off_tls_ptr_proxy<const operation, &off_tls_aux_tables::last_idx_op>
    last_index_read_that_worked_out_its_rows{};
struct rows_as_slices_while_a_chunk_follows_a_plan {

      rows_as_slices_while_a_chunk_follows_a_plan() { rows_as_slices = true; }
      ~rows_as_slices_while_a_chunk_follows_a_plan() { rows_as_slices = false; }

};
//// (the place in the index of an indexed write of a chunk's first row, found at an evaluation before: kept by
////  the write and that row, in a table made at the first evaluation and held by its pointer; a place is taken
////  from it only when the index of this evaluation holds it there, else it is searched and kept again)
struct kept_place_of_a_write {

      const void* of_the_write = nullptr;
      int row = -1;
      int place = -1;

};
struct alignas(64) bucket_of_kept_places {

      //// (stays: four places of a bucket, a fixed count; never data of the model)
      kept_place_of_a_write places[4];

};
struct kept_places_of_the_thread {

      static constexpr std::size_t size = 1024;
      bucket_of_kept_places buckets[size];
      long taken = 0;
      long searched = 0;
      //// (the place kept for the write and the row in its bucket, else an empty one, else the one it replaces)
      kept_place_of_a_write& place_of(const void* write,
                                      const long row) {

            std::uintptr_t h = (reinterpret_cast<std::uintptr_t>(write) >> 4) * 0x9E3779B97F4A7C15UL;
            h ^= static_cast<std::uintptr_t>(row) * 0xC2B2AE3D27D4EB4FUL;
            h ^= h >> 29;
            bucket_of_kept_places& bucket = buckets[h & (size - 1)];
            for (kept_place_of_a_write& at : bucket.places) {
                  if (at.of_the_write == write && at.row == row) return at;
            }
            for (kept_place_of_a_write& at : bucket.places) {
                  if (at.of_the_write == nullptr) return at;
            }
            return bucket.places[(h >> 40) & 3];

      }

};
inline constexpr off_tls_ptr_proxy<
    kept_places_of_the_thread, &off_tls_aux_tables::kept_places>
    kept_places_of_this_thread{};
//// (what a closing's set-up reads: two sums side by side over its integers, 128 bits in all)
struct signature_of_a_closing {

      //// (stays: the two words of a signature, a fixed count; never data of the model)
      unsigned long value[2] = {1469598103934665603UL, 0x9E3779B97F4A7C15UL};
      void add(const unsigned long v) {

            value[0] = (value[0] ^ v) * 1099511628211UL;
            value[1] = (value[1] + v + 0x632BE59BD9B4E019UL) * 0xD6E8FEB86659FD93UL;
            value[1] ^= value[1] >> 31;

      }
      bool same_as(const unsigned long* other) const {

            return other[0] == value[0] && other[1] == value[1];

      }

};
struct sig_regime_bounds {

      long once_cap = 0L;
      long chunk_thresh = 0L;
      long closing_R = 0L;
      long chunk_cache = 0L;
      bool enabled = false;

};
inline long bucket_rows_for_sig(const long r,
                                const sig_regime_bounds& b) noexcept {

      if (!b.enabled || r <= 1L) return r;
      long tok = -64L;
      if (r <= 64L) tok -= 64L;
      if (b.chunk_thresh > 0L && r < b.chunk_thresh) tok -= 1L;
      if (b.closing_R > 0L && 4L * r <= b.closing_R) tok -= 2L;
      if (b.once_cap >= 65L && r <= b.once_cap) tok -= 4L;
      if (b.closing_R > 0L && r == b.closing_R) tok -= 8L;
      if (b.chunk_cache > 0L && r <= b.chunk_cache) tok -= 16L;
      if (b.chunk_cache > 0L && 4L * r <= b.chunk_cache) tok -= 32L;
      return tok;

}
inline void add_the_operation(signature_of_a_closing& signature,
                              const operation& x,
                              const long rel_place,
                              const sig_regime_bounds& reg) {

      const unsigned long flags = static_cast<unsigned long>(x.one_piece)
          | static_cast<unsigned long>(x.scans) << 1 | static_cast<unsigned long>(x.folds) << 2
          | static_cast<unsigned long>(x.selects_one_row) << 3
          | static_cast<unsigned long>(x.recurrence >= 0) << 4
          | static_cast<unsigned long>(x.connected_closing != nullptr) << 5
          | static_cast<unsigned long>(x.gathers) << 6
          | static_cast<unsigned long>(x.concatenates) << 7
          | static_cast<unsigned long>(x.keeps_every_row) << 8
          | static_cast<unsigned long>(x.reads_the_nuisance_block) << 9
          | static_cast<unsigned long>(x.multi_sources) << 10
          | static_cast<unsigned long>(x.writes_onto_one_value) << 16;
      const bool bucketable = rel_place > 1L && !x.scans && !x.folds && !x.selects_one_row
          && !(x.recurrence >= 0 && x.scans) && x.connected_closing == nullptr;
      const long sig_R = bucketable ? bucket_rows_for_sig(x.R, reg) : x.R;
      signature.add(static_cast<unsigned long>(rel_place));
      signature.add(static_cast<unsigned long>(static_cast<long>(x.name)));
      signature.add(static_cast<unsigned long>(sig_R));
      signature.add(static_cast<unsigned long>(x.n_operands)
                    | static_cast<unsigned long>(x.source) << 8 | flags << 16);
      signature.add(static_cast<unsigned long>(x.original >= 0 ? 1 : 0));
      signature.add(
          static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x.source_rows_of)));
      signature.add(static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x.forward)));
      signature.add(static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x.reverse)));
      signature.add(static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x.forward_of_the_closing)));
      signature.add(static_cast<unsigned long>(reinterpret_cast<std::uintptr_t>(x.reverse_of_the_closing)));
      signature.add(static_cast<unsigned long>(x.winning_row));

}
inline void add_an_operand(signature_of_a_closing& signature,
                           const operand& o,
                           const int rel_op_id,
                           const sig_regime_bounds& reg) {

      const bool bucketable = o.kind == held_operation || o.kind == held_clone
          || o.kind == cut_integers || o.kind == small_integers
          || (o.cols <= 1 && (o.kind == cut_numbers || o.kind == small_numbers));
      const long sig_rows = bucketable ? bucket_rows_for_sig(o.rows, reg) : o.rows;
      const long sig_lead = (o.leading == o.rows) ? sig_rows : o.leading;
      signature.add(static_cast<unsigned long>(static_cast<long>(o.kind))
                    | (static_cast<unsigned long>(static_cast<std::uint32_t>(rel_op_id)) << 8)
                    | (static_cast<unsigned long>(o.positions != nullptr ? 1 : 0) << 40));
      signature.add(static_cast<unsigned long>(sig_rows));
      signature.add(static_cast<unsigned long>(static_cast<std::uint32_t>(o.cols))
                    | (static_cast<unsigned long>(static_cast<std::uint32_t>(o.stride)) << 32));
      signature.add(static_cast<unsigned long>(sig_lead));
      if (o.kind == one_number || o.kind == one_integer) {
            unsigned long bits = 0;
            std::memcpy(&bits, &o.number, sizeof(bits));
            signature.add(bits);
      }

}
struct kept_step_rel_source {

      int rows_step = -1;
      int rows_off = 0;
      int count_step = -1;
      int count_off = 0;
      int first_step_owner = -1;
      int first_off = 0;
      long bound_rows = 0;

};
//// (what the set-up of a closing found at its run before, keyed by its structural DAG signature and seed)
struct kept_set_up_of_a_closing {

      long k = -1;
      //// (stay, this one and the three signatures below: the two words of a signature each, a fixed count)
      unsigned long key_sig[2] = {0, 0};
      bool signed_before = false;
      unsigned long signature[2] = {0, 0};
      //// (its operations in order: relative BFS index times 4 with its two marks of the operations run once, and the
      ////  signature they were found at)
      int* order = nullptr;
      long order_room = 0;
      long order_count = -1;
      unsigned long order_signature[2] = {0, 0};
      unsigned long order_r_sig = 0;
      //// (the steps of its plan, the reader's step and operand of each list, the steps each step reads, where
      ////  the plan started in the thread's steps, lists and read steps, and the signature it was made at)
      step_of_the_plan* steps = nullptr;
      kept_step_rel_source* rel_sources = nullptr;
      long rel_sources_room = 0;
      long steps_room = 0;
      long steps_count = -1;
      int* lists = nullptr;
      long lists_room = 0;
      long lists_count = 0;
      int* read_steps = nullptr;
      long read_steps_room = 0;
      long read_steps_count = 0;
      long first_step = -1;
      long first_list = -1;
      long first_read_step = -1;
      unsigned long plan_signature[2] = {0, 0};

};
//// (the kept set-ups of the closings, in a table made at the first evaluation and held by its pointer)
struct kept_set_ups_of_the_thread {

      static constexpr std::size_t size = 128;
      kept_set_up_of_a_closing closings[size];
      std::size_t taken = 0;
      long like_before = 0;
      long unlike_before = 0;
      long orders_taken = 0;
      long orders_sorted = 0;
      long once_taken = 0;
      long once_found = 0;
      long plans_taken = 0;
      long plans_made = 0;
      long bytes = 0;
      long took_everything = 0;
      long never_asked = 0;
      long not_signed = 0;
      long no_plan_kept = 0;
      long other_reads = 0;
      long plan_unfit = 0;
      long plan_left = 0;
      kept_set_up_of_a_closing* at_signature(const unsigned long s0,
                                            const unsigned long s1) {

            const std::size_t h0 = ((s0 ^ (s1 * 0x9E3779B97F4A7C15UL)) >> 32) ^ s0;
            std::size_t h = h0;
            for (std::size_t tries = 0; tries < 64 && tries < size; tries++, h++) {
                  kept_set_up_of_a_closing& slot = closings[h & (size - 1)];
                  if (slot.k >= 0 && slot.key_sig[0] == s0 && slot.key_sig[1] == s1) return &slot;
                  if (slot.k >= 0) continue;
                  if (4 * taken >= 3 * size) break;
                  ++taken;
                  slot.k = 1;
                  slot.key_sig[0] = s0;
                  slot.key_sig[1] = s1;
                  return &slot;
            }
            kept_set_up_of_a_closing& vic = closings[h0 & (size - 1)];
            if (vic.k < 0) ++taken;
            vic.k = 1;
            vic.key_sig[0] = s0;
            vic.key_sig[1] = s1;
            vic.signed_before = false;
            vic.order_count = -1;
            vic.steps_count = -1;
            return &vic;

      }

};
inline constexpr off_tls_ptr_proxy<
    kept_set_ups_of_the_thread, &off_tls_aux_tables::kept_set_ups>
    kept_set_ups_of_this_thread{};
//// (the operations of the evaluation before, as they were made: the name and the rows of each, and whether it
////  was marked to keep its values and had them read. An operation made now is found among them by its name and
////  rows, from the one after the last found, so its mark follows it when the operations made before it are
////  more or fewer than they were; an evaluation that placed fewer than half as many is another call of the
////  model, and the ones kept stay)
struct marks_of_the_operations_made {

      struct made_operation {

            int name = 0;
            int marks = 0;
            long R = 0;
            unsigned long op_sig = 0;

      };
      std::vector<made_operation> before;
      std::vector<made_operation> now;
      std::vector<int> marked;
      std::vector<int> skipped;
      long expected = 0;
      long found = 0;
      long not_found = 0;
      long marks_taken = 0;

};
inline constexpr off_tls_ptr_proxy<
    marks_of_the_operations_made, &off_tls_aux_tables::marks_made>
    marks_of_this_thread{};
inline void start_the_marks_of_an_evaluation();
inline void grow_the_walks_with_the_pool();

//// (nothing is taken inside a closing's loop or a replay; restored when a check throws)
struct inside_the_engine {

      inside_the_engine() {

            ++state_of_this_thread().inside;
            //// (cut NT1 b: the same depth on the chain's state, which a nested scope reads)
            if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
                  ::nico::made_once_per_chain::state_of_this_chain().nt1_inside += 1;
            }
            fast_kept_reads_of_this_chain() = nullptr;
            scalar_vec_loop_armed_of_this_chain() =0;

      }
      ~inside_the_engine() {

            if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
                  ::nico::made_once_per_chain::state_of_this_chain().nt1_inside -= 1;
            }
            state_of_the_thread& s = state_of_this_thread();
            if (--s.inside == 0 && !s.reverse_ran && s.open) {
                  fast_kept_reads_of_this_chain() = s.fast_kept_slots;
            }

      }

};

////
//// ---- The evaluation: started by the deserializer of a var model, at its own level of the tape ---------------------
////
inline void prepare_the_workspaces();
inline void reset_the_kept_indices();
inline void reset_kept_set_ups_for_sweep(bool model_or_N_changed);
inline double* numbers_of_the_chains(long n);
inline void gp_chol_reset_for_evaluation();
inline void vec_collapse_reset_for_evaluation() noexcept;
inline void vec_collapse_note_nuisance(stan::math::vari_value<double>* vi, int pos) noexcept;
inline bool vec_collapse_is_pending_target(const void* vec_addr, long i) noexcept;
inline bool vec_collapse_is_held_target(const Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x) noexcept;
inline bool vec_collapse_arm_at_row(Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x,
                                    const stan::math::var_value<double>& y,
                                    long start_row);
//// (cut TP1c: a template on its first argument, which it never reads, so a matrix fill drives it with its k)
template <typename X>
inline bool vec_collapse_write_row(X& x,
                                   const stan::math::var_value<double>& y,
                                   long i);
inline bool reports();
inline more_counts_of_the_report& more_reported() {

      state_of_the_thread& s = state_of_this_thread();
      if (s.more_reported == nullptr) s.more_reported = new more_counts_of_the_report;
      return *s.more_reported;

}
struct tail_row_fold_state {
      struct matrix_row_slice_entry {
            long evaluation = -1;
            long rows = 0;
            long col_start = 0;
            long cols = 0;
            std::uintptr_t* col_ops = nullptr;
            long view_op = -1;
            long current_row = -1;
            bool view_unshared = false;
            bool view_reusable = false;
            long reduced_max_op = -1;
            long reduced_min_op = -1;
            long reduced_sum_op = -1;
            long reduced_mean_op = -1;
            long reduced_lse_op = -1;
            long win_eval = -1;
            long win_b = 0;
            long win_n = 0;
            const stan::math::var** win_vars = nullptr;
            std::uint64_t stamp = 0;
      };
      std::array<matrix_row_slice_entry, 8> row_slices{};
      std::uint64_t row_slice_clock = 0;
      int active_row_slice_slot = -1;

      struct direct_row_write_entry {
            long evaluation = -1;
            std::uintptr_t op_plus_1 = 0;
            long src_op = -1;
            long next_row = 0;
            long rows = 0;
      };
      std::array<direct_row_write_entry, 4> direct_row_writes{};

      struct nuisance_array_hint {
            int kind = 0;
            const void* data_ptr = nullptr;
            const void* end_ptr = nullptr;
            std::size_t position = 0;
            Eigen::Index rows = 0;
            Eigen::Index cols = 0;
            long evaluation = -1;
      };
      std::vector<nuisance_array_hint> nuisance_hints;

      struct column_array_hint {
            int kind = 0;
            bool mutated = false;
            const void* data_ptr = nullptr;
            const void* end_ptr = nullptr;
            Eigen::Index rows = 0;
            Eigen::Index cols = 0;
            long evaluation = -1;
            const std::uintptr_t* col_ops = nullptr;
      };
      std::vector<column_array_hint> column_array_hints;

      struct gather_cse_entry {
            long evaluation = -1;
            long src_op = -1;
            const double* numbers = nullptr;
            const int* integers = nullptr;
            long rows = 0;
            long gather_op = -1;
      };
      std::array<gather_cse_entry, 32> gather_cse{};
      bool dirty = false;

      void reset() {
            for (auto& rs : row_slices) rs = matrix_row_slice_entry{};
            row_slice_clock = 0;
            active_row_slice_slot = -1;
            for (auto& dw : direct_row_writes) dw = direct_row_write_entry{};
            nuisance_hints.clear();
            column_array_hints.clear();
            for (auto& gc : gather_cse) gc.evaluation = -1;
            nuisance_row_array_lo = 0;
            nuisance_row_array_hi = 0;
            dirty = false;
      }
};
inline constexpr off_tls_ptr_proxy<tail_row_fold_state, &off_tls_aux_tables::tail_fold>
    tail_row_fold_of_this_thread{};
//// (v2: v[i] = y of a plain var into Stan's own vector, a plain pointer, with no row slice read: the vector and
////  row
////  written last kept for t1, and Stan's own store)
inline void disarm_scalar_vec_loop() noexcept {

      scalar_vec_loop_armed_of_this_chain() =0;
      if (pointer_to_the_state_of_this_chain() != nullptr) {
            off_tls_aux_tables& aux = off_tls_aux();
            aux.scalar_vec_loop_target = nullptr;
            aux.scalar_vec_loop_last_row = -2;
            aux.scalar_vec_loop_rows = 0;
            aux.scalar_vec_loop_nodes_since_write = 0;
      }

}
inline void arm_scalar_vec_loop(
    const void* const target,
    const long row,
    const long rows) noexcept {

      //// (cut SV2: only a vec_collapse fill (flag & 2) stops the arm; an open add chunk (flag & 1) records the
      ////  vector loop as with none open, its operations held by the vector deferring the flush (cut F1 d))
      if (!chunking_is_on()
          || pointer_to_the_state_of_this_chain() == nullptr
          || (c09_chunk_active_of_this_chain() & 2) != 0
          || row < 0
          || row + 1 >= rows
          || !rows_are_cut(rows)) {
            if (scalar_vec_loop_armed_of_this_chain() != 0) {
                  disarm_scalar_vec_loop();
            }
            return;
      }
      const state_of_the_thread& st = *pointer_to_the_state_of_this_chain();
      if (st.inside != 0
          || st.reverse_ran
          || !st.open
          || st.tape == nullptr
          || st.tape != stan::math::ChainableStack::instance_) {
            if (scalar_vec_loop_armed_of_this_chain() != 0) {
                  disarm_scalar_vec_loop();
            }
            return;
      }
      off_tls_aux_tables& aux = off_tls_aux();
      aux.scalar_vec_loop_target = target;
      aux.scalar_vec_loop_last_row = row;
      aux.scalar_vec_loop_rows = rows;
      aux.scalar_vec_loop_nodes_since_write = 0;
      scalar_vec_loop_armed_of_this_chain() =1;

}
inline void advance_scalar_vec_loop(
    const void* const target,
    const long row,
    const long rows) noexcept {

      if (scalar_vec_loop_armed_of_this_chain() == 0) {
            return;
      }
      //// (cut SV2: as at the arm, a fill only)
      if (pointer_to_the_state_of_this_chain() == nullptr || (c09_chunk_active_of_this_chain() & 2) != 0) {
            disarm_scalar_vec_loop();
            return;
      }
      off_tls_aux_tables& aux = off_tls_aux();
      if (target == aux.scalar_vec_loop_target
          && row == aux.scalar_vec_loop_last_row + 1
          && row + 1 < rows) {
            aux.scalar_vec_loop_last_row = row;
            aux.scalar_vec_loop_nodes_since_write = 0;
      } else {
            disarm_scalar_vec_loop();
      }

}
template <typename V>
__attribute__((always_inline)) inline bool plain_write_into_stans_own_vector(
    V& x,
    const stan::math::var_value<double>& y,
    const long i) {

      const std::uintptr_t bits = *reinterpret_cast<const std::uintptr_t*>(&x);
      constexpr bool is_row_vec
          = std::is_same<std::decay_t<V>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      if constexpr (is_row_vec) {
            const std::uintptr_t ptr_bits = bits & ~static_cast<std::uintptr_t>(2);
            if ((bits & static_cast<std::uintptr_t>(5)) != 0 || ptr_bits == 0 || (y.vi_.raw() & 1) != 0) {
                  return false;
            }
      } else {
            if ((bits & 7) != 0 || bits == 0 || (y.vi_.raw() & 1) != 0) {
                  return false;
            }
      }
      if (tail_row_fold_of_this_thread != nullptr && tail_row_fold_of_this_thread->active_row_slice_slot >= 0) {
            return false;
      }
      //// (cut RV2 e: row 0 of a cut row vector is declined as a column's is, so the fill can arm on it)
      if (__builtin_expect((i == 0 && rows_are_cut(static_cast<long>(x.size()))
                            && chunking_is_on()
                            && c09_chunk_active_of_this_chain() == 0)
                           || (::nico::made_once_per_chain::this_thread_has_a_chain()
                               && (c09_chunk_active_of_this_chain() & 2) != 0), 0)) {
            return false;
      }
      own_vector_written_last = static_cast<const void*>(&x);
      own_vector_row_written_last = i;
      if constexpr (is_row_vec) {
            x.data()[i] = y;
      } else {
            reinterpret_cast<stan::math::var_value<double>*>(bits)[i] = y;
      }
      if (__builtin_expect(i == 0 && chunking_is_on(), 0)) {
            arm_scalar_vec_loop(
                static_cast<const void*>(&x),
                0,
                static_cast<long>(x.size()));
      } else if (__builtin_expect(scalar_vec_loop_armed_of_this_chain() != 0, 0)) {
            disarm_scalar_vec_loop();
      }
      return true;

}
inline tail_row_fold_state& tail_row_fold() {
      if (tail_row_fold_of_this_thread == nullptr) {
            tail_row_fold_of_this_thread = new tail_row_fold_state;
      }
      tail_row_fold_of_this_thread->dirty = true;
      return *tail_row_fold_of_this_thread;
}
inline void take_the_pool_of_buffers_from_its_start();
inline void maybe_push_after_first_reverse_node(std::size_t depth);
//// (cut RG1: a std::vector of the engine's own state grows only before the seal, in the sizing gradients; after the
////  seal, a growth past the capacity they reached would be a heap request during sampling: it is the error naming the
////  vector, its new size and its capacity, as the kept indices' own (below), never an allocation. Called just before
////  the growth, whose line is unchanged; a growth within the capacity allocates nothing and goes on)
inline void stop_if_engine_container_grows_after_seal(const std::size_t cap,
                                                      const std::size_t n,
                                                      const char* name_of_the_vector) {

      if (__builtin_expect(n <= cap, 1)) return;
      if (!the_workspace_is_sealed()) return;
      const std::string message = std::string("auto-chunking: ") + name_of_the_vector + " of the engine asked for room for "
                                  + std::to_string(n) + " during sampling (its capacity at the seal "
                                  + std::to_string(cap)
                                  + "), outside the workspace of the chain made once before sampling";
      std::fprintf(stderr,
                   "%s\n",
                   message.c_str());
      throw std::runtime_error(message);

}
template <typename V>
inline void the_vector_of_the_engine_may_grow(const V& v,
                                              const std::size_t n,
                                              const char* name_of_the_vector) {

      stop_if_engine_container_grows_after_seal(v.capacity(), n, name_of_the_vector);

}
template <typename T, typename A>
inline void the_vector_of_the_engine_may_grow(const std::deque<T, A>& d,
                                              const std::size_t n,
                                              const char* name_of_the_vector) {

      stop_if_engine_container_grows_after_seal(d.size(), n, name_of_the_vector);

}
inline void start_of_an_evaluation_at(const void* const frame) {

      //// (t1: no vector written into from an evaluation before)
      own_vector_written_last = nullptr;
      own_vector_row_written_last = -2;
      off_tls_aux().own_vec_clean_buf = nullptr;
      //// (cut NS1: no refused open of an earlier evaluation is ever measured against)
      off_tls_aux().c09_refused_set = false;
      //// (cut NT1: no calculator slot is open at the start of an evaluation)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            ::nico::made_once_per_chain::state_of_this_chain().nt1_open_call = -1;
            ::nico::made_once_per_chain::state_of_this_chain().nt1_open_length = 0;
            //// (cut NT2: no site of runs_by_chunks waits from an earlier evaluation)
            ::nico::made_once_per_chain::state_of_this_chain().nt2_open_site = 0;
      }
      disarm_scalar_vec_loop();
      stan::math::ChainableStack::AutodiffStackStorage* tape = stan::math::ChainableStack::instance_;
      state_of_the_thread& s = state_of_this_thread();
      s.evaluation_frame = static_cast<const char*>(frame);
      s.stan_body_frame = nullptr;
      if (reports() && s.evaluations > 0) {
            std::fprintf(stderr, "EVALUATION %ld: %ld closings that read values only, in their chunks %ld runs of an "
                         "operation on %ld rows, %ld reads of kept values; in the chunks of the closings with adjoints "
                         "%ld runs on %ld rows\n", s.evaluations, s.reported_closings_of_values,
                         s.reported_runs_of_values, s.reported_rows_of_values, s.reported_kept_reads,
                         s.reported_runs_with_adjoints, s.reported_rows_with_adjoints);
            if (pointer_to_the_state_of_this_chain() != nullptr) {
                  std::fprintf(stderr, "EVALUATION %ld: %ld scalar calls past the lean path, %ld assigns noted under an "
                               "open chunk\n", s.evaluations, off_tls_aux().reported_general_scalar_calls,
                               off_tls_aux().reported_notes_of_assigns);
            }
            std::fprintf(stderr, "EVALUATION %ld: %ld numbers kept for later closings, by %ld operations\n",
                         s.evaluations, s.reported_numbers_kept, s.reported_operations_that_kept);
            rows_run_again all;
            for (const auto& e : s.reported_rows_again_by_name) {
                  all.kept_in_part += e.second.kept_in_part;
                  all.marked_none_kept += e.second.marked_none_kept;
                  all.not_marked += e.second.not_marked;
            }
            std::fprintf(stderr, "EVALUATION %ld, the closings that read values only: %ld runs on %ld rows "
                         "were of operations an earlier closing of the evaluation ran: %ld rows of operations "
                         "that had kept some of their rows, %ld of operations marked to keep theirs that had "
                         "kept none, %ld of operations not marked\n", s.evaluations, s.reported_runs_again,
                         s.reported_rows_again, all.kept_in_part, all.marked_none_kept, all.not_marked);
            for (const auto& e : s.reported_rows_again_by_name) {
                  std::fprintf(stderr, "   AGAIN %s: %ld / %ld / %ld rows\n",
                               e.first >= 0 ? ::nico::chunked_var::names_of_the_calls[e.first]
                                            : "a read of the nuisance block",
                               e.second.kept_in_part, e.second.marked_none_kept, e.second.not_marked);
            }
            std::fprintf(stderr, "EVALUATION %ld, the closings that read values only: %ld rows were rows an "
                         "earlier closing of the evaluation had run of the same operation\n", s.evaluations,
                         s.reported_rows_run_twice);
            for (const auto& e : more_reported().rows_run_twice_by_name) {
                  std::fprintf(stderr, "   TWICE %s: %ld rows\n",
                               e.first >= 0 ? ::nico::chunked_var::names_of_the_calls[e.first]
                                            : "a read of the nuisance block", e.second);
            }
            for (const auto& e : more_reported().lists_by_kind) {
                  const lists_of_a_kind& k = e.second;
                  std::fprintf(stderr, "LISTS NOT A SLICE in evaluation %ld, %s: a slice given as a list %ld "
                               "times (%ld rows), the rows of a slice in another order %ld (%ld), going up in at "
                               "most 4 runs %ld (%ld), going up in more runs %ld (%ld), at most 4 runs not all "
                               "going up %ld (%ld), scattered %ld (%ld)\n", s.evaluations, e.first.c_str(),
                               k.times[0], k.rows[0], k.times[1], k.rows[1], k.times[2], k.rows[2], k.times[3],
                               k.rows[3], k.times[4], k.rows[4], k.times[5], k.rows[5]);
            }
            more_reported().lists_by_kind.clear();
            if (kept_set_ups_of_this_thread != nullptr) {
                  kept_set_ups_of_the_thread& kept = *kept_set_ups_of_this_thread;
                  std::fprintf(stderr, "SET-UPS in evaluation %ld: %ld closings read what they read at their "
                               "run before, %ld did not or ran first; %zu closings kept, %zu bytes of the "
                               "table\n",
                               s.evaluations, kept.like_before, kept.unlike_before, kept.taken,
                               sizeof(kept_set_ups_of_the_thread));
                  std::fprintf(stderr, "SET-UPS in evaluation %ld: %ld orders of the operations taken from the "
                               "run before, %ld sorted; %ld marks of those run once taken, %ld found; %ld plans "
                               "taken, %ld made; %ld bytes of kept set-ups carved\n", s.evaluations,
                               kept.orders_taken, kept.orders_sorted, kept.once_taken, kept.once_found,
                               kept.plans_taken, kept.plans_made, kept.bytes);
                  kept.like_before = 0;
                  kept.unlike_before = 0;
                  kept.orders_taken = 0;
                  kept.orders_sorted = 0;
                  kept.once_taken = 0;
                  kept.once_found = 0;
                  kept.plans_taken = 0;
                  kept.plans_made = 0;
                  std::fprintf(stderr, "SET-UPS in evaluation %ld: %ld closings took all of their set-up from "
                               "their run before; not: %ld made no plan (scans or a closing of their own), %ld "
                               "inside another closing or with no room in the table, %ld with no plan kept (a "
                               "first run), %ld read something else than when their plan was kept, %ld whose "
                               "kept plan did not fit, %ld whose first chunk left the plan\n", s.evaluations,
                               kept.took_everything, kept.never_asked, kept.not_signed, kept.no_plan_kept,
                               kept.other_reads, kept.plan_unfit, kept.plan_left);
                  kept.took_everything = 0;
                  kept.never_asked = 0;
                  kept.not_signed = 0;
                  kept.no_plan_kept = 0;
                  kept.other_reads = 0;
                  kept.plan_unfit = 0;
                  kept.plan_left = 0;
            }
            if (kept_places_of_this_thread != nullptr) {
                  kept_places_of_the_thread& kept = *kept_places_of_this_thread;
                  std::fprintf(stderr, "PLACES of the indexed writes in evaluation %ld: %ld first places of a "
                               "chunk taken from an evaluation before, %ld searched; %zu bytes kept\n",
                               s.evaluations, kept.taken, kept.searched, sizeof(kept_places_of_the_thread));
                  kept.taken = 0;
                  kept.searched = 0;
            }
            std::vector<std::pair<int, long>>& operations_before = more_reported().operations_before;
            const long made = s.taken;
            const long before = static_cast<long>(operations_before.size());
            long differ = 0;
            long first_that_differs = -1;
            long marked = 0;
            for (long k = 0; k < made; k++) {
                  const operation& x = s.pool[k];
                  marked += x.kept_for_later_closings;
                  if (k >= before) continue;
                  if (x.name != operations_before[k].first || x.R != operations_before[k].second) {
                        if (first_that_differs < 0) first_that_differs = k;
                        ++differ;
                  }
            }
            std::fprintf(stderr, "EVALUATION %ld: %ld operations made (%ld at the evaluation before), %ld of "
                         "them marked to keep their values; %ld differ in name or rows from the operation "
                         "made at the same place by the evaluation before (the first at place %ld)\n",
                         s.evaluations, made, before, marked, differ, first_that_differs);
            //// (cut RP3: the list of the evaluation before is kept only before the seal, so a report after it makes nothing)
            if (!(::nico::made_once_per_chain::this_thread_has_a_chain()
                  && ::nico::made_once_per_chain::state_of_this_chain().is_sealed)) {
            operations_before.resize(made);
            for (long k = 0; k < made; k++) operations_before[k] = {s.pool[k].name, s.pool[k].R};
            }
            {
                  //// (by name: operations, those of one row, the rows of the largest; cut RP3: counted straight from the
                  ////  pool, the first 12 names in the pool's order, no store made)
                  std::fprintf(stderr, "OPERATIONS MADE BY NAME in evaluation %ld (operations, of one row, "
                               "rows of the largest):", s.evaluations);
                  int names_printed = 0;
                  for (long k = 0; k < made && names_printed < 12; k++) {
                        const int name = s.pool[k].name;
                        bool seen_before = false;
                        for (long q = 0; q < k && !seen_before; q++) seen_before = s.pool[q].name == name;
                        if (seen_before) continue;
                        long count = 0;
                        long of_one_row = 0;
                        long largest = 0;
                        for (long q = k; q < made; q++) {
                              if (s.pool[q].name != name) continue;
                              ++count;
                              of_one_row += s.pool[q].R == 1;
                              if (s.pool[q].R > largest) largest = s.pool[q].R;
                        }
                        std::fprintf(stderr, " %s %ld %ld %ld;",
                                     name >= 0 ? ::nico::chunked_var::names_of_the_calls[name] : "nuisance",
                                     count, of_one_row, largest);
                        ++names_printed;
                  }
                  std::fprintf(stderr, "\n");
                  std::fprintf(stderr,
                               "STAN_CALLS_REPORT in evaluation %ld: stan_calls_not_by_own_body %ld; "
                               "stan_calls_by_own_body %ld; scalar_glm_or_elem %ld; nico_calls %ld\n",
                               s.evaluations, s.reported_stan_calls_not_by_own_body,
                               s.reported_stan_calls_by_own_body, s.reported_stan_elem_or_scalar_glm,
                               s.reported_nico_calls);
            }
      }
      //// (the report's counters, read only by the report above (reports(), fixed for the process): zeroed only when
      ////  it is on, never at every gradient of a run with it off)
      if (__builtin_expect(reports(), 0)) {
            s.reported_closings_of_values = 0;
            s.reported_numbers_kept = 0;
            s.reported_operations_that_kept = 0;
            s.reported_runs_of_values = 0;
            s.reported_rows_of_values = 0;
            s.reported_kept_reads = 0;
            s.reported_runs_with_adjoints = 0;
            s.reported_rows_with_adjoints = 0;
            s.reported_runs_again = 0;
            s.reported_rows_again = 0;
            if (pointer_to_the_state_of_this_chain() != nullptr) {
                  off_tls_aux().reported_general_scalar_calls = 0;
                  off_tls_aux().reported_notes_of_assigns = 0;
            }
            s.reported_rows_again_by_name.clear();
            s.reported_rows_run_twice = 0;
            s.reported_stan_calls_not_by_own_body = 0;
            s.reported_stan_calls_by_own_body = 0;
            s.reported_stan_elem_or_scalar_glm = 0;
            s.reported_nico_calls = 0;
            if (s.more_reported != nullptr) s.more_reported->rows_run_twice_by_name.clear();
      }
      if (s.reverse_ran) {
            ++s.completed;
            ++s.local_completed;
      }
      s.reverse_ran = false;
      const std::uint64_t pe = phase2_model_epoch().load(std::memory_order_acquire);
      if (pe != s.local_model_epoch || chunks.bytes_of_one_chunk != s.local_bytes_of_one_chunk
          || count_and_list_of_the_chunks() != s.local_N_chunks) {
            const bool model_or_N_changed
                = (pe != s.local_model_epoch || chunks.bytes_of_one_chunk != s.local_bytes_of_one_chunk);
            s.local_model_epoch = pe;
            s.local_bytes_of_one_chunk = chunks.bytes_of_one_chunk;
            s.local_N_chunks = count_and_list_of_the_chunks();
            s.local_completed = 0;
            reset_kept_set_ups_for_sweep(model_or_N_changed);
      }
      //// (heap blocks kept from the first evaluation on, none from the making of the model)
      if (kept_heap_blocks() != nullptr) kept_heap_blocks()->armed = true;
      const auto ensure_chunking = [&]() {

            if (s.chunking_storage_prepared) return;
            s.chunking_storage_prepared = true;
            const inside_the_engine growing_init;
            prepare_the_workspaces();
            if (kept_set_ups_of_this_thread == nullptr) {
                  kept_set_ups_of_this_thread = new kept_set_ups_of_the_thread;
            }
            if (marks_of_this_thread == nullptr) {
                  marks_of_this_thread = new marks_of_the_operations_made;
                  marks_of_this_thread->before.reserve(64);
                  marks_of_this_thread->now.reserve(64);
                  marks_of_this_thread->marked.reserve(64);
                  marks_of_this_thread->skipped.reserve(64);
            }
            //// (m1: no operation made here: the first evaluation makes each when it asks for it, and
            ////  room_after_the_first_evaluation then makes room for half as many again)
            s.marked.resize(64, 0);
            s.connected.reserve(64);
            off_tls_aux().reclaim_live.reserve(64);
            off_tls_aux().reclaim_work.reserve(64);
            s.order.reserve(64);
            s.order_with_the_copies.reserve(64);
            s.given_a_copy.reserve(64);
            s.given_kept_values.reserve(64);
            s.keepers.reserve(64);
            s.segments.reserve(128);
            s.given_positions.reserve(128);
            s.steps.reserve(64);
            s.lists.reserve(128);
            s.read_steps.reserve(128);
            if (s.shared_temps == nullptr) {
                  s.shared_temps = new shared_closing_temps_of_the_thread;
            }
            s.active.resize(64);
            s.waiting_steps.assign(16, 0);
            ring_of_this_thread().made_when_the_ring_came_round.reserve(32);

      };
      if (s.evaluations == 0) {
            if (chunking_is_on()) {
                  ensure_chunking();
            }
            if (kept_heap_blocks() != nullptr) {
                  kept_heap_blocks()->give_spares_to_the_small_classes();
            }
      } else if (chunking_is_on() && !s.chunking_storage_prepared) {
            ensure_chunking();
      }
      s.tape = tape;
      s.depth = tape->nested_var_stack_sizes_.size();
      s.stack_at_the_start = tape->var_stack_.size();
      s.open = true;
      s.taken = 0;
      //// (cut K2: the key's pointer is let go at each evaluation start, so the first read fetches the CURRENT chain's workspace vector and zeroes it; a thread may run another chain, or the chain's workspace may be made again)
      off_tls_aux().l2_keys = nullptr;
      off_tls_aux().l2_next = 0;
      off_tls_aux().l2_last = 0;
      s.whole_rotate_shift = 0;
      s.clones_taken = 0;
      s.recurrences_taken = 0;
      s.evaluations++;
      for (int e = 0; e < 4; e++) {
            s.fast_kept_slots[e].op_tag = 0u;
      }
      fast_kept_reads_of_this_chain() = (s.inside == 0 && chunking_is_on()) ? s.fast_kept_slots : nullptr;
      disarm_scalar_vec_loop();
      c09_chunk_active_of_this_chain() = 0;
      c09_chunk_escaped_of_this_chain() = 0;
      c09_stack_anchor_of_this_chain() = 0;
      //// (cut SN1: no slot node of an earlier evaluation is live in this one, so the flag that sends each copy and
      ////  assignment to the cold copy note is cleared here, with the other chunk flags, not at that note's first call)
      c09_slot_nodes_live_of_this_chain() = 0;
      off_tls_aux().c09_owner = nullptr;
      off_tls_aux().c09_eval_id = s.evaluations;
      off_tls_aux().c09_chunks_flushed = 0;
      //// (cut VM1 b: a named stop thrown inside a no-record note leaves no flag behind for the next evaluation)
      off_tls_aux().c09_note_reads_without_record = false;
      //// (cut SR1c: no window of an earlier evaluation is held; its arena was given back by Stan's own recovery)
      off_tls_aux().c09_held = false;
      //// (cut SR1h: no limit of an earlier evaluation's flush carries over)
      off_tls_aux().c09_ce1_limit_after_both_back = static_cast<std::size_t>(-1);
      //// (cut LP1, F1 d, PU1: no place of an earlier evaluation's add, no holder counted from it, no undo running)
      off_tls_aux().c09_place_of_the_last_cold_add = 0;
      off_tls_aux().c09_window_op_holders = 0;
      //// (cut SV3 b: nor a kept slot)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            ::nico::made_once_per_chain::state_of_this_chain().c09_n_kept_row_slots = 0;
      }
      off_tls_aux().c09_undo_of_the_probe_of_the_evaluation = -1;
      off_tls_aux().c09_seeded_pass_reached_an_array = false;
      off_tls_aux().c09_probe_pass_of_the_evaluation = -1;
      off_tls_aux().c09_probe_reached_an_unmirrored_site = false;
      off_tls_aux().c09_open_chunk_flush_fn = nullptr;
      off_tls_aux().c09_open_chunk_flush_ctx = nullptr;
      off_tls_aux().c09_open_chunk_flush_ra = 0;
      off_tls_aux().c09_old_top.next_loc = nullptr;
      off_tls_aux().c09_use_saved_adjs = false;
      off_tls_aux().c09_saved_outer_total = 0;
      off_tls_aux().c09_window_rows = 0;
      off_tls_aux().c09_window_adds_seen = 0;
      gp_chol_reset_for_evaluation();
      vec_collapse_reset_for_evaluation();
      if (!chunking_is_on() && !s.chunking_storage_prepared) {
            take_the_pool_of_buffers_from_its_start();
            return;
      }
      grow_the_walks_with_the_pool();
      if (marks_of_this_thread != nullptr
          && (!marks_of_this_thread->now.empty() || !marks_of_this_thread->before.empty())) {
            start_the_marks_of_an_evaluation();
      }
      reset_the_kept_indices();
      //// (the last evaluation's held nodes in the ring, as its calls left them; nothing of it is kept)
      if (s.recording.op != nullptr || s.recording.fast || s.recording.held >= 0 || s.recording.n_nodes > 0
          || s.recording.lean_nodes > 0 || s.recording.matched > 0) {
            write_the_held_nodes_into_the_ring(
                s.recording,
                false);
            s.recording = prediction_of_a_recurrence{};
      }
      ring_of_the_thread& ring_ref = ring_of_this_thread();
      if (ring_ref.first_of_the_evaluation != ring_ref.next
          || !ring_ref.made_when_the_ring_came_round.empty() || ring_ref.pages_in_the_list > 0) {
            ring_ref.first_of_the_evaluation = ring_ref.next;
            ring_ref.made_when_the_ring_came_round.clear();
            ring_ref.overflow_sorted = true;
            ring_ref.pages_of_nodes_made_off_the_ring = nullptr;
            ring_ref.pages_in_the_list = 0;
      }
      //// (the blocks of numbers the last evaluation's operations read, freed by their vectors)
      give_back_the_lent_blocks();
      //// (s1: the pool of the buffers of vars from its start)
      take_the_pool_of_buffers_from_its_start();
      if (tail_row_fold_of_this_thread != nullptr && tail_row_fold_of_this_thread->dirty) {
            tail_row_fold_of_this_thread->reset();
      }

}
__attribute__((always_inline)) inline bool evaluation_runs() {

      stan::math::ChainableStack::AutodiffStackStorage* tape = stan::math::ChainableStack::instance_;
      const state_of_the_thread& state = state_of_this_thread();
      return state.open && state.tape == tape
            && tape->nested_var_stack_sizes_.size() == state.depth
             && tape->var_stack_.size() >= state.stack_at_the_start;

}

inline bool buffers_go_on_the_arena() {

      return evaluation_runs();

}
inline bool inside_a_chunk() {

      return state_of_this_thread().inside > 0;

}
//// (every place 8 bytes aligned, the low 3 bits of a storage's pointer being its marks: Stan's arena starts a
//// new block at the end of a request it does not round, so its next place can be 4 bytes off 8 for the whole
//// block; then 8 more bytes are taken and the place rounded up)
inline double* numbers_in_storage_made_once(const long n);
inline void* bytes_on_the_arena(const std::size_t n) {

      if (evaluation_runs()) {
            const long doubles_needed = static_cast<long>((n + sizeof(double) - 1) / sizeof(double));
            if (bigger_than_min_of_50_and_chunk_size(doubles_needed)) {
                  return static_cast<void*>(numbers_in_storage_made_once(doubles_needed));
            }
            //// (cut R0A: every dynamic-sized container in the workspace made once, whatever its size. Outside a
            ////  function's chunk and outside an engine window, a request of fewer elements comes from the numbers of the
            ////  evaluation, which live as long as the arena's and are made once; inside a chunk or a window it is that
            ////  chunk's own arena, given back with it, where the window's tests find it by its address)
            //// (cut R0A b: only with chunking on, and never inside a nested gradient (a solver's Jacobian,
            ////  integrate_1d), whose arena bytes recover_memory_nested gives back after each nested call while the
            ////  store is never given back by it)
            if (chunking_is_on() && !inside_a_chunk() && ::nico::made_once_per_chain::this_thread_has_a_chain()
                && c09_chunk_active_of_this_chain() == 0 && stan::math::ChainableStack::instance_ != nullptr
                && stan::math::ChainableStack::instance_->nested_var_stack_sizes_.empty()) {
                  return static_cast<void*>(numbers_of_the_evaluation(doubles_needed > 0 ? doubles_needed : 1));
            }
      }
      //// (a thread with no tape yet: a model made on a worker thread, in its constructor)
      if (stan::math::ChainableStack::instance_ == nullptr) return bytes_of_a_thread_without_a_tape(n);
      stan::math::stack_alloc& arena = stan::math::ChainableStack::instance_->memalloc_;
      const std::size_t bytes = (n + 7) & ~static_cast<std::size_t>(7);
      if ((reinterpret_cast<std::uintptr_t>(arena.alloc(0)) & 7) == 0) return arena.alloc(bytes);
      const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(arena.alloc(bytes + 8));
      return reinterpret_cast<void*>((at + 7) & ~static_cast<std::uintptr_t>(7));

}
inline double* numbers_in_storage_made_once(const long n);
inline stan::math::var* vars_on_the_arena(const Eigen::Index n) {

      if (evaluation_runs() && bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))) {
            return reinterpret_cast<stan::math::var*>(numbers_in_storage_made_once(static_cast<long>(n)));
      }
      return static_cast<stan::math::var*>(bytes_on_the_arena(n * sizeof(stan::math::var)));

}
//// (s1: the pool of the buffers of the model's vectors and matrices of vars; see the edit's header)
//// (no container of its own: each block, taken by take() (the seal's named error after the seal), keeps its link to
////  the next block and its own slots in its first two slots; each buffer given back keeps its link to the next one of
////  its size in its own header slot, buffer[-2], so a free list is one pointer per bucketed size, as BayesMVP keeps
////  everything it needs in what was made once)
inline constexpr long slots_of_the_header_of_a_block_of_vars = 2;
inline constexpr int bucketed_sizes_of_the_pool_of_vars = 128;
struct one_pool_of_buffers_of_vars {
      std::uintptr_t* first_block = nullptr;
      std::uintptr_t* current = nullptr;
      long used = slots_of_the_header_of_a_block_of_vars;
      std::uintptr_t* free_of_size[bucketed_sizes_of_the_pool_of_vars] = {};
      //// (the free-list heads a give-back wrote since the pool was last taken from its start, one bit a bucket: the
      ////  heads 0-63 and 64-127; only these are zeroed at the next start)
      std::uint64_t heads_written_lo = 0;
      std::uint64_t heads_written_hi = 0;
};
//// (a block's next block, and its slots, header included)
inline std::uintptr_t* next_block_of_vars(const std::uintptr_t* const block) noexcept {

      return reinterpret_cast<std::uintptr_t*>(block[0]);

}
inline long slots_of_a_block_of_vars(const std::uintptr_t* const block) noexcept {

      return static_cast<long>(block[1]);

}
struct pool_of_buffers_of_vars {
      static constexpr long vars_of_a_block = 8L << 10;
      static constexpr int recent = 16;
      //// (s3: two pools taken in turn, the one of the evaluation's parity)
      one_pool_of_buffers_of_vars pools[2];
      std::uintptr_t evaluation = 1;
      std::uintptr_t binds = 0;
      std::uintptr_t bound[recent] = {};
      long given_back = 0;
      long taken_again = 0;
      one_pool_of_buffers_of_vars& now() { return pools[evaluation & 1]; }
};
inline constexpr off_tls_ptr_proxy<
    pool_of_buffers_of_vars, &off_tls_aux_tables::var_pool>
    pool_of_buffers_of_this_thread{};
inline pool_of_buffers_of_vars& pool_of_buffers() {

      if (pool_of_buffers_of_this_thread == nullptr) pool_of_buffers_of_this_thread = new pool_of_buffers_of_vars;
      return *pool_of_buffers_of_this_thread;

}
//// (an operand of the engine took a pointer into the model's vars: the last ones of the thread kept)
inline void a_pointer_is_bound(const void* p) noexcept {

      if (pool_of_buffers_of_this_thread == nullptr) return;
      pool_of_buffers_of_vars& pool = *pool_of_buffers_of_this_thread;
      pool.bound[pool.binds % pool_of_buffers_of_vars::recent] = reinterpret_cast<std::uintptr_t>(p);
      ++pool.binds;

}
//// (at an evaluation's start: the pool taken from its start, every free list empty)
inline void ensure_both_pools_of_buffers(pool_of_buffers_of_vars& pool,
                                         const long min_blocks) {

      for (int k = 0; k < 2; k++) {
            one_pool_of_buffers_of_vars& dst = pool.pools[k];
            const one_pool_of_buffers_of_vars& src = pool.pools[k ^ 1];
            //// (the two lists walked side by side: the block of dst at each place, made the size of src's there)
            std::uintptr_t* last = nullptr;
            const std::uintptr_t* mirror = src.first_block;
            long blocks = 0;
            for (std::uintptr_t* b = dst.first_block; b != nullptr; b = next_block_of_vars(b)) {
                  last = b;
                  mirror = mirror != nullptr ? next_block_of_vars(mirror) : nullptr;
                  blocks++;
            }
            while (blocks < min_blocks) {
                  const long cap = mirror != nullptr
                      ? slots_of_a_block_of_vars(mirror)
                      : pool_of_buffers_of_vars::vars_of_a_block;
                  std::uintptr_t* const made = static_cast<std::uintptr_t*>(::nico::made_once_per_chain::take(
                      64,
                      static_cast<std::size_t>(cap) * sizeof(std::uintptr_t),
                      "a block of the pool of vars (ensure_both_pools_of_buffers)"));
                  made[0] = 0;
                  made[1] = static_cast<std::uintptr_t>(cap);
                  if (last == nullptr) {
                        dst.first_block = made;
                  } else {
                        last[0] = reinterpret_cast<std::uintptr_t>(made);
                  }
                  last = made;
                  mirror = mirror != nullptr ? next_block_of_vars(mirror) : nullptr;
                  blocks++;
            }
      }

}
inline void take_the_pool_of_buffers_from_its_start() {

      if (pool_of_buffers_of_this_thread == nullptr) {
            return;
      }
      pool_of_buffers_of_vars& pool = *pool_of_buffers_of_this_thread;
      pool.evaluation++;
      //// (at least one block in each pool: ensure_both_pools_of_buffers adds one only to a pool that has none, so it is
      ////  called only then, never a walk of both block lists at every gradient)
      if (chunking_is_on() && (pool.pools[0].first_block == nullptr || pool.pools[1].first_block == nullptr)) {
            ensure_both_pools_of_buffers(
                pool,
                1L);
      }
      one_pool_of_buffers_of_vars& one = pool.now();
      one.current = one.first_block;
      one.used = slots_of_the_header_of_a_block_of_vars;
      //// (only the heads a give-back wrote: every other one is already nullptr)
      for (std::uint64_t m = one.heads_written_lo; m != 0; m &= m - 1) {
            one.free_of_size[__builtin_ctzll(m)] = nullptr;
      }
      for (std::uint64_t m = one.heads_written_hi; m != 0; m &= m - 1) {
            one.free_of_size[64 + __builtin_ctzll(m)] = nullptr;
      }
      one.heads_written_lo = 0;
      one.heads_written_hi = 0;

}
//// (the header of a buffer, two slots before it: its evaluation; its binds stamp shifted up one, its live mark
////  the lowest bit)
inline long bucketed_var_pool_cap(const long n) noexcept {

      //// (a size of at most 48: five fixed buckets of 4, 8, 16, 32 and 48 slots, given back as the others are;
      ////  decided by the size alone, so a larger size never lands in one whatever the chunking state)
      if (n <= 48L) return n <= 4L ? 4L : n <= 8L ? 8L : n <= 16L ? 16L : n <= 32L ? 32L : 48L;
      long b = 64L;
      while (b < n) {
            if (b + b / 2 >= n) return b + b / 2;
            b *= 2;
      }
      return b;

}
//// (the place of a bucketed size among the free lists: 64 x 2^j at 2j, 96 x 2^j at 2j + 1)
inline int free_list_of_a_bucketed_cap(const long cap) noexcept {

      //// (the five small buckets: lists 123 to 127, which no cap of 64 x 2^j or 96 x 2^j reaches)
      if (cap <= 48L) return cap == 4L ? 123 : cap == 8L ? 124 : cap == 16L ? 125 : cap == 32L ? 126 : 127;
      const unsigned long c = static_cast<unsigned long>(cap);
      const int low = __builtin_ctzl(c);
      return __builtin_popcountl(c) == 1 ? 2 * (low - 6) : 2 * (low - 5) + 1;

}
inline stan::math::var_value<double>* vars_of_a_storage(const Eigen::Index n) {

      c09_maybe_fire_deferred_flush();
      if (n <= 0) {
            return vars_on_the_arena(n);
      }
      //// (every size from the pool made once: a size of at most 48 in its fixed bucket of 48, given back for the next)
      pool_of_buffers_of_vars& pool = pool_of_buffers();
      one_pool_of_buffers_of_vars& one = pool.now();
      const long cap = bucketed_var_pool_cap(static_cast<long>(n));
      const int list = free_list_of_a_bucketed_cap(cap);
      std::uintptr_t* buffer = one.free_of_size[list];
      if (buffer != nullptr) {
            one.free_of_size[list] = reinterpret_cast<std::uintptr_t*>(buffer[-2]);
            pool.taken_again++;
      } else {
            const long need = cap + 4;
            std::uintptr_t* last = nullptr;
            while (one.current != nullptr && one.used + need > slots_of_a_block_of_vars(one.current)) {
                  last = one.current;
                  one.current = next_block_of_vars(one.current);
                  one.used = slots_of_the_header_of_a_block_of_vars;
            }
            if (one.current == nullptr) {
                  const long capacity = std::max(pool_of_buffers_of_vars::vars_of_a_block,
                                                 need + slots_of_the_header_of_a_block_of_vars);
                  std::uintptr_t* const made = static_cast<std::uintptr_t*>(::nico::made_once_per_chain::take(
                      64,
                      static_cast<std::size_t>(capacity) * sizeof(std::uintptr_t),
                      "a block of the pool of vars (vars_of_a_storage)"));
                  made[0] = 0;
                  made[1] = static_cast<std::uintptr_t>(capacity);
                  long blocks = 1;
                  if (one.first_block == nullptr) {
                        one.first_block = made;
                  } else {
                        if (last == nullptr) {
                              for (last = one.first_block; next_block_of_vars(last) != nullptr; last = next_block_of_vars(last)) {
                              }
                        }
                        last[0] = reinterpret_cast<std::uintptr_t>(made);
                  }
                  for (const std::uintptr_t* b = one.first_block; b != made; b = next_block_of_vars(b)) {
                        blocks++;
                  }
                  ensure_both_pools_of_buffers(
                      pool,
                      blocks);
                  one.current = made;
                  one.used = slots_of_the_header_of_a_block_of_vars;
            }
            buffer = one.current + one.used + 4;
            one.used += need;
      }
      buffer[-2] = pool.evaluation;
      buffer[-1] = (pool.binds << 1) | 1;
      //// (zero the n var slots so recycled pool memory never leaks stale handles or dangling vari* across evals)
      std::memset(
          static_cast<void*>(buffer),
          0,
          static_cast<std::size_t>(n) * sizeof(stan::math::var_value<double>));
      stan::math::var_value<double>* const out = reinterpret_cast<stan::math::var_value<double>*>(buffer);
      c09_note_heap_alloc(
          static_cast<const void*>(out),
          static_cast<std::size_t>(n) * sizeof(stan::math::var_value<double>),
          reinterpret_cast<std::uint64_t*>(buffer - 4),
          reinterpret_cast<std::uint64_t*>(buffer - 3));
      return out;

}
inline bool c09_note_pool_free_during_open_chunk(const void* base,
                                                 const std::size_t bytes,
                                                 const std::uint64_t epoch,
                                                 const std::uint64_t idx) noexcept;
inline void a_storage_lets_go_of_its_vars(
    stan::math::var_value<double>* p,
    const Eigen::Index n) noexcept {

      if (pointer_to_the_state_of_this_chain() != nullptr && off_tls_aux().own_vec_clean_buf == static_cast<const void*>(p)) {
            off_tls_aux().own_vec_clean_buf = nullptr;
      }
      if (p == nullptr || n <= 0) {
            return;
      }
      const std::uint64_t* const pool_hdr = reinterpret_cast<const std::uint64_t*>(p) - 4;
      const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(stan::math::var_value<double>);
      bool withhold_pool_recycle = false;
      //// (cut FIX-7g: when a loop chunk is open and a freed pool buffer overlaps [c09_element_lo, c09_element_hi],
      ////  classify it before c09_note_heap_free mutates h.entries/h.pre_entries: in-chunk h.entries buffers and
      ////  unrelated pre-chunk buffers with zero recorded slots in [lo, hi) never escape; genuine pre-chunk h.pre_entries
      ////  buffers with recorded slots withhold free-list recycle while XE1 retires their dead slots at flush)
      if (::nico::made_once_per_chain::this_thread_has_a_chain()
          && pointer_to_the_state_of_this_chain() != nullptr
          && (c09_chunk_active_of_this_chain() & 1) != 0) {
            const off_tls_aux_tables& range = off_tls_aux();
            const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
            const std::uintptr_t hi = lo + static_cast<std::uintptr_t>(bytes);
            if (range.c09_element_lo <= range.c09_element_hi && lo <= range.c09_element_hi && hi > range.c09_element_lo) {
                  withhold_pool_recycle = c09_note_pool_free_during_open_chunk(static_cast<const void*>(p),
                                                                               bytes,
                                                                               pool_hdr[0],
                                                                               pool_hdr[1]);
            }
      }
      c09_note_heap_free(static_cast<const void*>(p), pool_hdr[0], pool_hdr[1]);
      if (pool_of_buffers_of_this_thread == nullptr) {
            return;
      }
      pool_of_buffers_of_vars& pool = *pool_of_buffers_of_this_thread;
      std::uintptr_t* const buffer = reinterpret_cast<std::uintptr_t*>(p);
      bool in_the_pool = false;
      one_pool_of_buffers_of_vars& one = pool.now();
      const long cap = bucketed_var_pool_cap(static_cast<long>(n));
      for (const std::uintptr_t* block = one.first_block; block != nullptr; block = next_block_of_vars(block)) {
            if (buffer >= block + slots_of_the_header_of_a_block_of_vars + 4
                && buffer + cap <= block + slots_of_a_block_of_vars(block)) {
                  in_the_pool = true;
                  break;
            }
      }
      if (in_the_pool == false || buffer[-2] != pool.evaluation || (buffer[-1] & 1) == 0) return;
      if (withhold_pool_recycle) {
            buffer[-1] &= ~static_cast<std::uintptr_t>(1);
            return;
      }
      const std::uintptr_t made = buffer[-1] >> 1;
      if (pool.binds - made > static_cast<std::uintptr_t>(pool_of_buffers_of_vars::recent)) return;
      const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(buffer);
      const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(buffer + cap);
      for (std::uintptr_t b = made; b < pool.binds; b++) {
            const std::uintptr_t q = pool.bound[b % pool_of_buffers_of_vars::recent];
            if (q >= first && q < end) return;
      }
      buffer[-1] &= ~static_cast<std::uintptr_t>(1);
      //// (onto the free list of its size: the link in its evaluation slot, which no longer matches the evaluation, so
      ////  the buffer is never given back twice)
      const int list = free_list_of_a_bucketed_cap(cap);
      buffer[-2] = reinterpret_cast<std::uintptr_t>(one.free_of_size[list]);
      one.free_of_size[list] = buffer;
      if (list < 64) {
            one.heads_written_lo |= std::uint64_t{1} << list;
      } else {
            one.heads_written_hi |= std::uint64_t{1} << (list - 64);
      }
      ++pool.given_back;

}
//// (v1: vars in a block of the pool of buffers of the evaluation: they live through the evaluation, as Stan's
////  arena does, once bound)
inline bool vars_are_in_the_pool_of_the_evaluation(const void* p) noexcept {

      if (pool_of_buffers_of_this_thread == nullptr || p == nullptr) return false;
      const std::uintptr_t* const q = static_cast<const std::uintptr_t*>(p);
      for (const std::uintptr_t* block = pool_of_buffers_of_this_thread->now().first_block; block != nullptr;
           block = next_block_of_vars(block)) {
            if (q >= block + slots_of_the_header_of_a_block_of_vars + 4 && q < block + slots_of_a_block_of_vars(block)) {
                  return true;
            }
      }
      return false;

}
inline long* rows_on_the_arena(const long n) {

      if (evaluation_runs() && bigger_than_min_of_50_and_chunk_size(n)) {
            return reinterpret_cast<long*>(numbers_in_storage_made_once(n));
      }
      return static_cast<long*>(bytes_on_the_arena(n * sizeof(long)));

}
//// (the rows an indexed write puts in, sorted and each once, with the row each takes its value from: on the
//// arena of the evaluation, like every index the evaluation keeps; rows as ints, as the model's index has them)
using row_and_source = std::pair<int, int>;
struct rows_of_a_write {

      row_and_source* first = nullptr;
      long size = 0;
      //// (an index that only increases is its own map: row increasing[j] - 1 takes position j)
      const int* increasing = nullptr;
      //// (made the first time the write is asked at rows that do not go up: the source of every row of its
      ////  vector, -1 where it writes none)
      int* source_of_row = nullptr;
      bool find_among_all(const long row,
                          long& source) const {

            const int at = source_of_row[row];
            if (at < 0) return false;
            source = at;
            return true;

      }
      row_and_source* begin() const { return first; }
      row_and_source* end() const { return first + size; }
      bool find(const long row,
                long& source) const {

            if (increasing != nullptr) {
                  const int* at = std::lower_bound(increasing, increasing + size, static_cast<int>(row + 1));
                  if (at == increasing + size || *at != row + 1) return false;
                  source = at - increasing;
                  return true;
            }
            const auto at = std::lower_bound(begin(), end(), static_cast<int>(row),
                                             [](const auto& entry, const int value) {

                  return entry.first < value;

            });
            if (at == end() || at->first != row) return false;
            source = at->second;
            return true;

      }
      long row_at(const long place) const {

            return increasing != nullptr ? static_cast<long>(increasing[place]) - 1 : static_cast<long>(first[place].first);

      }
      //// (the same for a row after the last one asked: from the place reached then, the first place whose row is not
      ////  before this one, a few places walked and the rest searched; the place is left there for the next row)
      __attribute__((always_inline)) inline bool find_from(const long row,
                                                           long& place,
                                                           long& source) const {

            if (increasing != nullptr) {
                  const int wanted = static_cast<int>(row + 1);
                  const int* at = increasing + place;
                  const int* const last = increasing + size;
                  if (at == last) return false;
                  const int first_v = *at;
                  if (first_v >= wanted) {
                        if (first_v == wanted) {
                              source = place;
                              ++place;
                              return true;
                        }
                        return false;
                  }
                  ++at;
                  for (int walked = 0; walked < 3 && at != last && *at < wanted; walked++) ++at;
                  if (at != last && *at < wanted) {
                        long step = 16;
                        while (last - at > step && at[step] < wanted) {
                              at += step;
                              step *= 2;
                        }
                        const int* const high = last - at > step ? at + step + 1 : last;
                        at = std::lower_bound(at + 1, high, wanted);
                  }
                  place = at - increasing;
                  if (at == last || *at != wanted) return false;
                  source = place;
                  ++place;
                  return true;
            }
            const row_and_source* at = first + place;
            const row_and_source* const last = first + size;
            for (int walked = 0; walked < 8 && at != last && at->first < row; walked++) ++at;
            if (at != last && at->first < row) {
                  //// (the same: steps that double, then the search inside the last step only)
                  long step = 8;
                  while (last - at > step && at[step].first < row) {
                        at += step;
                        step *= 2;
                  }
                  const row_and_source* const high = last - at > step ? at + step + 1 : last;
                  at = std::lower_bound(at + 1, high, static_cast<int>(row),
                                        [](const auto& entry, const int value) {

                        return entry.first < value;

                  });
            }
            place = at - first;
            if (at == last || at->first != row) return false;
            source = at->second;
            return true;

      }

};
//// (the source of every row of the vector a write writes into, rows of them: -1 where it writes none; on the
////  arena of the evaluation, as the write's own rows are)
inline int* integers_kept_for_a_read(const long n);
inline void make_the_source_of_every_row(rows_of_a_write& mapping,
                                         const long rows) {

      int* const all = integers_kept_for_a_read(rows);
      std::fill(all, all + rows, -1);
      if (mapping.increasing != nullptr) {
            for (long j = 0; j < mapping.size; j++) all[mapping.increasing[j] - 1] = static_cast<int>(j);
      } else {
            for (long j = 0; j < mapping.size; j++) all[mapping.first[j].first] = mapping.first[j].second;
      }
      mapping.source_of_row = all;

}
//// (the three row-mapping buffers of the closings, carved once per chain from the workspace)
struct closing_row_temps_of_the_chain {

      ::nico::made_once_per_chain::matrix_of_the_workspace<long, -1, 1> places_in_turn;
      ::nico::made_once_per_chain::matrix_of_the_workspace<int, -1, 1> places_of_the_rows;
      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uint64_t, -1, 1> keys_of_the_rows;
      closing_row_temps_of_the_chain() {
            places_in_turn.name_of_the_store = "the places in turn of the closings";
            places_of_the_rows.name_of_the_store = "the places of the rows of the closings";
            keys_of_the_rows.name_of_the_store = "the keys of the rows of the closings";
      }

};
struct the_closing_row_temps_of_the_chain {};
//// (the places 0, 1, 2, ... to n - 1, the chain's own: the positions of rows that are in turn)
inline const long* places_in_turn_of_this_thread(const long n) {

      ::nico::made_once_per_chain::matrix_of_the_workspace<long, -1, 1>& places
          = ::nico::made_once_per_chain::object_made_once<closing_row_temps_of_the_chain,
                                                          the_closing_row_temps_of_the_chain>().places_in_turn;
      if (static_cast<long>(places.size()) < n) {
            const long cap = std::max(2 * n, 256L);
            places.setZero(cap);
            long* const p = places.data();
            for (long i = 0; i < cap; i++) {
                  p[i] = i;
            }
      }
      return places.data();

}
//// (n places for the marks of the rows asked, the chain's own, grown before the seal)
inline int* places_of_the_rows_of_this_thread(const long n) {

      ::nico::made_once_per_chain::matrix_of_the_workspace<int, -1, 1>& places
          = ::nico::made_once_per_chain::object_made_once<closing_row_temps_of_the_chain,
                                                          the_closing_row_temps_of_the_chain>().places_of_the_rows;
      if (static_cast<long>(places.size()) < n) {
            places.setZero(std::max(2 * n, 256L));
      }
      return places.data();

}
//// (the keys of the rows an operation is read at in a chunk, n of them and as many beside them for the sort:
////  the chain's own, grown before the seal)
inline std::uint64_t* keys_of_the_rows_of_this_thread(const long n) {

      ::nico::made_once_per_chain::matrix_of_the_workspace<std::uint64_t, -1, 1>& keys
          = ::nico::made_once_per_chain::object_made_once<closing_row_temps_of_the_chain,
                                                          the_closing_row_temps_of_the_chain>().keys_of_the_rows;
      if (static_cast<long>(keys.size()) < 2 * n) {
            keys.setZero(2 * std::max(n, 256L));
      }
      return keys.data();

}
//// (n keys sorted by their rows, the 32 bits above (rows to highest): 64 or more in passes of 11 bits, each
////  pass into the keys beside them; fewer by std::sort; where the sorted keys are)
inline const std::uint64_t* keys_sorted_by_their_rows(std::uint64_t* keys,
                                                      const long n,
                                                      const long highest) {

      if (!bigger_than_min_of_50_and_chunk_size(n)) {
            std::sort(keys, keys + n);
            return keys;
      }
      std::uint64_t* from = keys;
      std::uint64_t* to = keys + n;
      const std::uint64_t top = static_cast<std::uint64_t>(highest);
      //// (the counts of each of the 2048 values of 11 bits: the chain's vector of this place, made once and the same
      ////  at every call, set to zero at each pass; no array on the stack)
      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      long* const counts = reinterpret_cast<long*>(
          ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2611240002L>>(2048)
              .data());
      for (int shift = 32; shift < 64 && (top >> (shift - 32)) != 0; shift += 11) {
            std::fill(counts, counts + 2048, 0L);
            for (long i = 0; i < n; i++) ++counts[(from[i] >> shift) & 2047];
            long place = 0;
            for (int d = 0; d < 2048; d++) {
                  const long c = counts[d];
                  counts[d] = place;
                  place += c;
            }
            for (long i = 0; i < n; i++) to[counts[(from[i] >> shift) & 2047]++] = from[i];
            std::swap(from, to);
      }
      return from;

}
//// (the first place of a write's index whose row is not before row: the one kept for the write and the row when
////  the index holds a row not before it there and a row before it at the place before, else searched and kept)
inline long first_place_not_before(const operation& op,
                                   const rows_of_a_write& mapping,
                                   const long row) {

      if (kept_places_of_this_thread == nullptr) {
            kept_places_of_this_thread = new kept_places_of_the_thread;
      }
      kept_places_of_the_thread* const kept = kept_places_of_this_thread;
      kept_place_of_a_write* const at = kept == nullptr ? nullptr : &kept->place_of(&op, row);
      if (at != nullptr && at->of_the_write == &op && at->row == row && at->place >= 0
          && at->place <= mapping.size
          && (at->place == 0 || mapping.row_at(at->place - 1) < row)
          && (at->place == mapping.size || mapping.row_at(at->place) >= row)) {
            ++kept->taken;
            return at->place;
      }
      long place = 0;
      if (mapping.increasing != nullptr) {
            const int* const end = mapping.increasing + mapping.size;
            place = std::lower_bound(mapping.increasing, end, static_cast<int>(row + 1)) - mapping.increasing;
      } else {
            place = std::lower_bound(mapping.begin(), mapping.end(), static_cast<int>(row),
                                     [](const row_and_source& entry, const int value) {

                  return entry.first < value;

            }) - mapping.begin();
      }
      if (at != nullptr) {
            ++kept->searched;
            at->of_the_write = &op;
            at->row = static_cast<int>(row);
            at->place = static_cast<int>(place);
      }
      return place;

}
//// (an index type that can say it views the model's own integers)
template <typename I, typename = void>
struct views_the_model_s_index : std::false_type {};
template <typename I>
struct views_the_model_s_index<I, std::void_t<decltype(std::declval<const I&>().views())>>
    : std::true_type {};
//// (the indices an evaluation takes: each distinct one copied once per evaluation to the kept indices' own blocks,
//// made at the first evaluation and carved again from their start at every evaluation, so that the same index taken
//// again by another statement in the evaluation is read where it was placed, never copied again; the rows an index
//// writes, sorted, kept beside it once)
using kept_index = off_tls_kept_index;
//// (an index type whose integers lie side by side at data())
template <typename I, typename = void>
struct index_gives_its_integers : std::false_type {};
template <typename I>
struct index_gives_its_integers<
    I, std::enable_if_t<std::is_same<decltype(std::declval<const I&>().data()), const int*>::value>>
    : std::true_type {};
inline std::vector<kept_index>& kept_indices_vec_of_this_thread() {

      return off_tls_aux().kept_indices_vec;

}
inline void carve_the_kept_index_blocks_from_their_start();
inline void reset_the_kept_indices() {

      std::vector<kept_index>& kv = kept_indices_vec_of_this_thread();
      if (!kv.empty()) {
            kv.clear();
            carve_the_kept_index_blocks_from_their_start();
      }

}
inline void* carve_for_the_kept_indices(const std::size_t bytes);
template <typename I>
inline kept_index* index_kept_once(const I& index,
                                   const long R) {

      //// (the integers of index and of a kept one, the same over all their pieces)
      const auto same_as = [&](const kept_index& k) {

            bool same = true;
            const auto compare = [&](const long b, const long n) {

                  if (!same) return;
                  if constexpr (index_gives_its_integers<I>::value) {
                        same = std::memcmp(k.integers + b, index.data() + b, n * sizeof(int)) == 0;
                  } else {
                        for (long i = b; same && i < b + n; i++) {
                              same = k.integers[i] == static_cast<int>(index[i]);
                        }
                  }

            };
            for_each_chunk(R, compare);
            return same;

      };
      const int* from = nullptr;
      auto& kv = kept_indices_vec_of_this_thread();
      if constexpr (index_gives_its_integers<I>::value) {
            from = index.data();
            for (kept_index& k : kv) {
                  if (k.taken_from == from && k.count == R && same_as(k)) return &k;
            }
      }
      //// (four sums side by side over each piece, so that no integer waits for the one before it; joined at the
      ////  piece's end)
      unsigned long h = 1469598103934665603UL;
      const auto hash = [&](const long b, const long n) {

            constexpr unsigned long prime = 1099511628211UL;
            //// (stays: the four lanes of the hash, a fixed count; never data of the model)
            unsigned long lane[4] = {h, h ^ 0x9E3779B97F4A7C15UL, h + 0x632BE59BD9B4E019UL, ~h};
            const auto bits = [&](const long i) {

                  return static_cast<unsigned long>(static_cast<unsigned int>(index[i]));

            };
            long i = b;
            for (; i + 3 < b + n; i += 4) {
                  lane[0] = (lane[0] ^ bits(i)) * prime;
                  lane[1] = (lane[1] ^ bits(i + 1)) * prime;
                  lane[2] = (lane[2] ^ bits(i + 2)) * prime;
                  lane[3] = (lane[3] ^ bits(i + 3)) * prime;
            }
            for (; i < b + n; i++) lane[0] = (lane[0] ^ bits(i)) * prime;
            h = ((lane[0] * 31UL + lane[1]) * 31UL + lane[2]) * 31UL + lane[3];

      };
      for_each_chunk(R, hash);
      for (kept_index& k : kv) {
            if (k.hash != h || k.count != R || !same_as(k)) continue;
            k.taken_from = from;
            return &k;
      }
      //// (no cap on their count: the kept indices are made by the sizing evaluations, before the seal; after it, one
      ////  more than they made room for is the error naming it, never an allocation during sampling)
      the_vector_of_the_engine_may_grow(kv, kv.size() + 1, "the kept indices of the chain");
      int* copy = static_cast<int*>(carve_for_the_kept_indices(R * sizeof(int)));
      const auto keep = [&](const long b, const long n) {

            for (long i = b; i < b + n; i++) copy[i] = static_cast<int>(index[i]);

      };
      for_each_chunk(R, keep);
      kv.push_back(kept_index{h, copy, R, nullptr, 0, from});
      return &kv.back();

}
//// (Stan's check of each integer of a multi-index against the size it indexes: true when the least and the
////  greatest of them, found chunk by chunk, are within 1, ..., size; false when one is outside, and the
////  caller then runs Stan's own loop, which gives Stan's own error)
//// (an index that says whether it views the model's own integers)
template <typename I, typename = void>
struct index_tells_whether_it_views : std::false_type {};
template <typename I>
struct index_tells_whether_it_views<I, std::void_t<decltype(std::declval<const I&>().views())>>
    : std::true_type {};
//// (an index of the model's own data found within its size: its integers, count, size and 64 of its integers)
using an_index_checked_once = off_tls_index_checked_once;
//// (64 integers spread over the index, from its first to its last, summed with its count)
inline unsigned long probe_of_an_index(const int* integers,
                                       const long R) {

      unsigned long h = 1469598103934665603UL ^ static_cast<unsigned long>(R);
      const long samples = std::min<long>(R, 64);
      for (long k = 0; k < samples; k++) {
            const long i = samples == 1 ? 0 : k * (R - 1) / (samples - 1);
            h = (h ^ static_cast<unsigned long>(static_cast<unsigned int>(integers[i]))) * 1099511628211UL;
      }
      return h;

}
template <typename I>
inline bool integers_are_within(const I& ns,
                                const long size) {

      const long R = static_cast<long>(ns.size());
      if (R == 0) return true;
      const int* const integers = ns.data();
      //// (the model's own index checked before against the same size: not again)
      bool of_the_data = false;
      unsigned long probe = 0;
      if constexpr (index_tells_whether_it_views<I>::value) {
            of_the_data = ns.views();
      }
      if (of_the_data) {
            probe = probe_of_an_index(integers, R);
            for (const an_index_checked_once& c : off_tls_aux().indices_checked) {
                  if (c.integers == integers && c.count == R && c.size == size
                      && c.probe == probe) {
                        return true;
                  }
            }
      }
      int lowest = integers[0];
      int highest = integers[0];
      const auto range = [&](const long b, const long n) {

            const Eigen::Map<const Eigen::Array<int, -1, 1>> piece(integers + b, n);
            lowest = std::min(lowest, piece.minCoeff());
            highest = std::max(highest, piece.maxCoeff());

      };
      for_each_chunk(R, range);
      const bool within = lowest >= 1 && highest <= size;
      if (within && of_the_data) {
            auto& aux = off_tls_aux();
            aux.indices_checked[aux.next_index_checked]
                = an_index_checked_once{integers, R, size, probe};
            aux.next_index_checked = (aux.next_index_checked + 1) % 16;
      }
      return within;

}
template <typename I>
inline const int* integers_kept_once(const I& index,
                                     const long R) {

      const kept_index* k = index_kept_once(index, R);
      if (k != nullptr) return k->integers;
      int* copy = static_cast<int*>(carve_for_the_kept_indices(R * sizeof(int)));
      const auto keep = [&](const long b, const long n) {

            for (long i = b; i < b + n; i++) copy[i] = static_cast<int>(index[i]);

      };
      for_each_chunk(R, keep);
      return copy;

}
inline state_of_the_thread* stans_own_body_starts_at(const void* const frame) {

      state_of_the_thread* const counted_on = pointer_to_the_state_of_this_chain();
      if (counted_on != nullptr) {
            state_of_the_thread& st = *counted_on;
            const char* const f = static_cast<const char*>(frame);
            if (st.stan_bodies++ == 0) {
                  st.stan_body_frame = f;
                  //// (cut O1: the frame compare first, false on every element of a loop after the first, so the
                  ////  evaluation's tests run only when the frame could move; three pure reads, the same result)
                  if (f > st.evaluation_frame && !st.reverse_ran && evaluation_runs()) {
                        st.evaluation_frame = f;
                  }
            }
      }
      return counted_on;

}
inline void stans_own_body_ends(state_of_the_thread* const counted_on) {

      if (counted_on != nullptr) {
            if (--counted_on->stan_bodies == 0) {
                  counted_on->stan_body_frame = nullptr;
            }
      }

}
inline bool numbers_go_on_the_arena() {

      return state_of_this_thread().stan_bodies > 0 && evaluation_runs();

}
inline bool in_the_evaluations_lifetime(const void* const storage) {

      if (!evaluation_runs()) return false;
      const stack_of_the_thread& stack = off_tls_aux().thread_stack;
      const state_of_the_thread& st = state_of_this_thread();
      const char* const top = st.stan_bodies > 0 && st.stan_body_frame > st.evaluation_frame
                              ? st.stan_body_frame : st.evaluation_frame;
      const char* const c = static_cast<const char*>(storage);
      if (stack.low != nullptr && top != nullptr && c >= stack.low && c < top) return true;
      return stan::math::ChainableStack::instance_->memalloc_.in_stack(storage);

}
inline bool numbers_go_on_the_arena_for(const void* const storage) {

      (void)storage;
      return false;

}
inline double* numbers_on_the_arena(const Eigen::Index n) {

      if (evaluation_runs() && bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))) {
            return numbers_in_storage_made_once(static_cast<long>(n));
      }
      const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(bytes_on_the_arena(n * sizeof(double) + 64));
      return reinterpret_cast<double*>((p + 63) & ~static_cast<std::uintptr_t>(63));

}
inline bool buffer_can_wait(const Eigen::Index rows) {

      return state_of_this_thread().inside == 0 && rows_can_wait(rows) && evaluation_runs();

}
//// (the columns of a matrix of numbers: held when their rows can wait, as a vector's are)
inline bool columns_can_wait(const Eigen::Index rows) {

      return state_of_this_thread().inside == 0 && rows_can_wait(rows) && evaluation_runs();

}
inline void write_not_a_number(
    stan::math::var_value<double>* x,
    const Eigen::Index n) {

      static_assert(
          sizeof(stan::math::var_value<double>) == sizeof(std::uintptr_t),
          "var size");
      std::uintptr_t val = 0;
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (tape != nullptr && evaluation_runs()) {
            const state_of_the_thread& st = state_of_this_thread();
            off_tls_aux_tables& aux = off_tls_aux();
            if (aux.nan_vari_raw != 0
                && aux.nan_vari_eval == st.evaluations
                && aux.nan_vari_tape == static_cast<const void*>(tape)
                && aux.nan_vari_nochain_idx < tape->var_nochain_stack_.size()
                && tape->var_nochain_stack_[aux.nan_vari_nochain_idx]
                    == reinterpret_cast<stan::math::vari_base*>(aux.nan_vari_raw)) {
                  val = aux.nan_vari_raw;
            } else {
                  const std::size_t idx = tape->var_nochain_stack_.size();
                  const stan::math::var_value<double> not_a_number(
                      std::numeric_limits<double>::quiet_NaN());
                  val = not_a_number.vi_.raw();
                  aux.nan_vari_raw = val;
                  aux.nan_vari_eval = st.evaluations;
                  aux.nan_vari_tape = static_cast<const void*>(tape);
                  aux.nan_vari_nochain_idx = idx;
            }
      } else {
            const stan::math::var_value<double> not_a_number(
                std::numeric_limits<double>::quiet_NaN());
            val = not_a_number.vi_.raw();
      }
      std::uintptr_t* __restrict__ dst = reinterpret_cast<std::uintptr_t*>(x);
      for (Eigen::Index i = 0; i < n; i++) {
            dst[i] = val;
      }

}
//// (with NICO_AUTO_CHUNKING_REPORT set: each operation made whole and the call that read it, on stderr)
inline bool reports() {

      static const bool on = std::getenv("NICO_AUTO_CHUNKING_REPORT") != nullptr;
      return on;

}
#ifdef NICO_HAND_WRITTEN_SIMD
//// (with NICO_STAN_CALLS_CHUNKING_ONLY=1: Stan::math calls run pure chunking only, zero hand-written SIMD / shortcuts)
inline bool stan_calls_chunking_only() noexcept {

      static const bool on = []() {
            const char* v = std::getenv("NICO_STAN_CALLS_CHUNKING_ONLY");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
      }();
      return on;

}
#else
//// (a build without NICO_HAND_WRITTEN_SIMD, an A1 / A2 cell: Stan::math calls run pure chunking only, always, whatever
//// NICO_STAN_CALLS_CHUNKING_ONLY says; none of the shortcuts is reachable)
inline constexpr bool stan_calls_chunking_only() noexcept {

      return true;

}
#endif
//// (pure stan::math non-fused chunk-workspace formulas for standard densities and GLMs: enabled when
////  NICOSTAN_CHUNK_FORMULAS is defined, disabled for core-only verification when unset; A4-only fusions
////  and hand-written SIMD remain unconditionally disabled whenever stan_calls_chunking_only() is true)
inline constexpr bool stan_formulas_fall_back_to_own_body() noexcept {

#ifdef NICOSTAN_CHUNK_FORMULAS
      return false;
#else
      return true;
#endif

}
template <::nico::chunked_var::call name>
inline constexpr bool is_nico_origin_call() noexcept {

      return static_cast<int>(name) >= static_cast<int>(::nico::chunked_var::call::of_nico_dot_product_log_cumulative_sum_exp);

}
//// (an operation made whole through one closing, and whether it is: defined after the closings)
inline bool a_closing_makes_it_whole(const operation& op);
inline void whole_through_a_closing(const long* places,
                                    const int count);
//// (with auto-chunking on, a cut vector is never filled to its full length: the run stops, naming the call)
[[noreturn]] inline void never_run_unchunked(const char* call_name, const long elements) {

      throw std::logic_error(std::string("auto-chunking (B03/G04): ") + call_name + " cannot run unchunked on "
                             + std::to_string(elements) + " elements (min(49, chunk_size) or more; silent unchunked "
                             "fallback is banned)");

}
inline void forward_of_a_parameter_column(operation& op,
                                          const long b,
                                          const long n);
inline void rotate_late_varis_before_consumers(
    const std::size_t target_pos,
    const std::size_t before_count,
    const std::size_t shift0) {

      if (stan::math::ChainableStack::instance_ == nullptr) {
            return;
      }
      std::vector<stan::math::vari_base*>& vs = stan::math::ChainableStack::instance_->var_stack_;
      const std::size_t after_count = vs.size();
      const std::size_t shift_delta = state_of_this_thread().whole_rotate_shift - shift0;
      const std::size_t adj_before = before_count + shift_delta;
      if (after_count <= adj_before) {
            return;
      }
      const std::vector<std::size_t>& nested_sizes
          = stan::math::ChainableStack::instance_->nested_var_stack_sizes_;
      const std::size_t floor_pos = nested_sizes.empty() ? 0 : nested_sizes.back();
      const std::size_t insert_pos = std::max(
          target_pos,
          floor_pos);
      if (insert_pos < adj_before) {
            std::rotate(
                vs.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                vs.begin() + static_cast<std::ptrdiff_t>(adj_before),
                vs.begin() + static_cast<std::ptrdiff_t>(after_count));
            const std::size_t delta = after_count - adj_before;
            state_of_this_thread().whole_rotate_shift += delta;
            const long taken_count = state_of_this_thread().taken;
            for (long pool_idx = 0; pool_idx < taken_count; pool_idx++) {
                  operation& entry = state_of_this_thread().pool[pool_idx];
                  if (entry.created_var_stack_size >= insert_pos
                      && entry.created_var_stack_size <= adj_before) {
                        entry.created_var_stack_size += delta;
                  }
            }
      }

}
inline const stan::math::var* whole_vars_of_the_operation(const std::uintptr_t number) {

      operation& op = state_of_this_thread().pool[number - 1];
      op.shared = true;
      if (op.forward == &forward_of_a_parameter_column && op.operands[0].stride == 1
          && op.operands[0].vars != nullptr) {
            op.whole = op.operands[0].vars;
            return op.whole;
      }
      if (op.run_in_evaluation == state_of_this_thread().evaluations) {
            op.kept_values_were_read = true;
            op.evaluation_its_kept_values_were_last_read = state_of_this_thread().evaluations;
      }
      if (op.whole == nullptr) {
            if (reports()) {
                  std::fprintf(stderr, "MADE WHOLE %s (operation %ld, %ld rows), read by %s\n",
                               op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name]
                                            : "a read of the nuisance block",
                               static_cast<long>(number - 1), op.R,
                               state_of_this_thread().reader >= 0 ?
            ::nico::chunked_var::names_of_the_calls[state_of_this_thread().reader]
                                                 : "no Stan function");
                  //// (stays: the 24 frames of the backtrace printed with an error; never data of the model)
                  void* frames[24];
                  const int count = backtrace(frames, 24);
                  for (int i = 1; i < count; i++) {
                        Dl_info where;
                        if (dladdr(frames[i], &where) != 0 && where.dli_fbase != nullptr) {
                              std::fprintf(stderr, "  from +0x%lx\n",
                                           static_cast<unsigned long>(static_cast<char*>(frames[i])
                                                                      - static_cast<char*>(where.dli_fbase)));
                        }
                  }
            }
            //// (one that reads other operations: its values and one closing, nothing under it replayed)
            if (a_closing_makes_it_whole(op)) {
                  const long place = static_cast<long>(number - 1);
                  whole_through_a_closing(&place, 1);
                  return state_of_this_thread().pool[place].whole;
            }
            if (op.replay == nullptr) {
                  throw std::logic_error(std::string("auto-chunking: no replay of ")
                                         + (op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name]
                                                         : "a read of the nuisance block"));
            }
            //// (a cut operation is never filled to its full length: stop before anything is made)
            if (rows_are_cut(op.R)) never_run_unchunked((op.name >= 0 ? ::nico::chunked_var::names_of_the_calls[op.name] : "a read of the nuisance block"), op.R);
            const std::size_t op_idx = static_cast<std::size_t>(number - 1);
            const std::size_t before_count = (stan::math::ChainableStack::instance_ != nullptr)
                                                 ? stan::math::ChainableStack::instance_->var_stack_.size()
                                                 : 0;
            const std::size_t shift0 = state_of_this_thread().whole_rotate_shift;
            op.whole = op.replay(op);
            const std::size_t live_target_pos
                = state_of_this_thread().pool[op_idx].created_var_stack_size;
            rotate_late_varis_before_consumers(
                live_target_pos,
                before_count,
                shift0);
      }
      return op.whole;

}
//// operand o's vars at the given rows of its own (its first n rows when rows is nullptr): a held operation's
//// made at those rows only where it can be (defined after every replay)
inline const stan::math::var* vars_at_rows(const operand& o,
                               const long* rows,
                               const long n);

//// (the vectors that hold an operation now. What the model makes after a closing can read an operation only
////  through a vector that holds it then: an operation a vector holds when a closing that reads values only
////  runs it keeps its values from that run; one no vector holds is read only by the operations already
////  made on it)
inline void a_vector_holds_the_operation(const std::uintptr_t number) {

      state_of_the_thread& s = state_of_this_thread();
      if (number == 0 || static_cast<long>(number) > s.taken) return;
      ++s.pool[number - 1].holders;
      //// (cut F1 d: a holder of an operation of the open loop chunk counted, while the chunk is open)
      if (__builtin_expect(::nico::made_once_per_chain::this_thread_has_a_chain()
                           && (c09_chunk_active_of_this_chain() & 1) != 0, 0)) {
            off_tls_aux_tables& aux = off_tls_aux();
            if (static_cast<long>(number) - 1 >= aux.c09_pool_at_open) ++aux.c09_window_op_holders;
      }

}
inline void a_vector_lets_go_of_the_operation(const std::uintptr_t number) {

      state_of_the_thread& s = state_of_this_thread();
      if (number == 0 || static_cast<long>(number) > s.taken) return;
      operation& op = s.pool[number - 1];
      if (op.holders > 0) --op.holders;
      //// (cut F1 d: the count goes down with it, never below 0; at 0 a flush the window's holders deferred may run)
      if (__builtin_expect(::nico::made_once_per_chain::this_thread_has_a_chain()
                           && (c09_chunk_active_of_this_chain() & 1) != 0, 0)) {
            off_tls_aux_tables& aux = off_tls_aux();
            if (static_cast<long>(number) - 1 >= aux.c09_pool_at_open && aux.c09_window_op_holders > 0
                && --aux.c09_window_op_holders == 0) {
                  c09_maybe_fire_deferred_flush();
            }
      }

}
//// (an operation whose rows are still being written into a recurrence: its values are not yet complete)
inline bool is_open_recurrence(const operation& h) {

      return h.recurrence >= 0
          && h.recurrence < state_of_this_thread().recurrences_taken
          && state_of_this_thread().recurrences[h.recurrence].open;

}
//// (an operation marked to keep its values for the closings after the one that runs it first)
inline void mark_to_keep_its_values(const long place) {

      operation& h = state_of_this_thread().pool[place];
      if (h.kept_for_later_closings || is_open_recurrence(h)) return;
      h.kept_for_later_closings = true;
      const inside_the_engine growing_marked;
      if (marks_of_this_thread != nullptr) {
            the_vector_of_the_engine_may_grow(marks_of_this_thread->marked, marks_of_this_thread->marked.size() + 1, "the marked operations of the thread");
      }
      if (marks_of_this_thread != nullptr) marks_of_this_thread->marked.push_back(static_cast<int>(place));

}
//// (the operations made since the last closing that read values only, each found among those of the evaluation
////  before: the next one expected, else the nearest to it of the same name and rows whose next is the next
////  one's; one found marked, with its kept values read, keeps its values from its first run)
inline unsigned long op_topology_sig(const state_of_the_thread& s,
                                     const operation& x) noexcept {

      unsigned long h = static_cast<unsigned long>(x.n_operands + 1) * 0x9E3779B97F4A7C15UL;
      for (int i = 0; i < x.n_operands; i++) {
            const operand& o = x.operands[i];
            unsigned long t = static_cast<unsigned long>(static_cast<long>(o.kind) + 16L);
            if ((o.kind == held_operation || o.kind == held_clone) && o.operation >= 0) {
                  const operation& src
                      = (o.kind == held_operation) ? s.pool[o.operation] : s.clones[o.operation];
                  t = (t << 32) ^ static_cast<unsigned long>(src.name + 1024L);
            } else {
                  t = (t << 32) ^ static_cast<unsigned long>(o.cols + 32L);
            }
            h ^= t + 0x517cc1b727220a95UL + (h << 6) + (h >> 2);
      }
      return h;

}
inline void place_the_operations_made() {

      if (marks_of_this_thread == nullptr) return;
      marks_of_the_operations_made& m = *marks_of_this_thread;
      state_of_the_thread& s = state_of_this_thread();
      const long k0 = static_cast<long>(m.now.size());
      const long made = s.taken;
      if (k0 >= made) return;
      const long n_before = static_cast<long>(m.before.size());
      const marks_of_the_operations_made::made_operation* const before = m.before.data();
      constexpr long furthest = 512;
      bool have_cached_sig = false;
      unsigned long cached_sig = 0UL;
      for (long k = k0; k < made; k++) {
            const int k_name = s.pool[k].name;
            const long k_R = s.pool[k].R;
            const unsigned long k_sig = have_cached_sig ? cached_sig : op_topology_sig(s, s.pool[k]);
            have_cached_sig = false;
            const auto is_k = [&](const long at) noexcept {
                  return at >= 0 && at < n_before && before[at].name == k_name
                      && before[at].op_sig == k_sig && before[at].R == k_R;
            };
            long at = -1;
            if (is_k(m.expected)) {
                  at = m.expected;
            } else {
                  const bool has_next = (k + 1 < made);
                  const int next_name = has_next ? s.pool[k + 1].name : -1;
                  const long next_R = has_next ? s.pool[k + 1].R : -1L;
                  const unsigned long next_sig = has_next ? op_topology_sig(s, s.pool[k + 1]) : 0UL;
                  if (has_next) {
                        cached_sig = next_sig;
                        have_cached_sig = true;
                  }
                  const auto is_next = [&](const long pos) noexcept {
                        return !has_next || (pos >= 0 && pos < n_before
                            && before[pos].name == next_name
                            && before[pos].op_sig == next_sig && before[pos].R == next_R);
                  };
                  const auto topo_k = [&](const long pos) noexcept {
                        return pos >= 0 && pos < n_before
                            && before[pos].name == k_name && before[pos].op_sig == k_sig;
                  };
                  const auto topo_next = [&](const long pos) noexcept {
                        return !has_next || (pos >= 0 && pos < n_before
                            && before[pos].name == next_name && before[pos].op_sig == next_sig);
                  };
                  const auto named_k = [&](const long pos) noexcept {
                        return pos >= 0 && pos < n_before && before[pos].name == k_name;
                  };
                  const auto named_next = [&](const long pos) noexcept {
                        return !has_next
                            || (pos >= 0 && pos < n_before && before[pos].name == next_name);
                  };
                  for (long d = 1; d <= furthest && at < 0; d++) {
                        if (is_k(m.expected + d) && is_next(m.expected + d + 1)) {
                              at = m.expected + d;
                        } else if (is_k(m.expected - d) && is_next(m.expected - d + 1)) {
                              at = m.expected - d;
                        }
                  }
                  if (at < 0 && topo_k(m.expected)) at = m.expected;
                  for (long d = 1; d <= furthest && at < 0; d++) {
                        if (topo_k(m.expected + d) && topo_next(m.expected + d + 1)) {
                              at = m.expected + d;
                        } else if (topo_k(m.expected - d) && topo_next(m.expected - d + 1)) {
                              at = m.expected - d;
                        }
                  }
                  if (at < 0 && named_k(m.expected)) at = m.expected;
                  for (long d = 1; d <= furthest && at < 0; d++) {
                        if (named_k(m.expected + d) && named_next(m.expected + d + 1)) {
                              at = m.expected + d;
                        } else if (named_k(m.expected - d) && named_next(m.expected - d + 1)) {
                              at = m.expected - d;
                        }
                  }
            }
            operation& x = s.pool[k];
            x.marks_before = at >= 0 ? before[at].marks : 0;
            if (at >= 0) {
                  m.expected = at + 1;
                  ++m.found;
                  if (before[at].marks == 3 && !x.kept_for_later_closings) {
                        mark_to_keep_its_values(k);
                        ++m.marks_taken;
                  }
            } else {
                  ++m.not_found;
            }
            the_vector_of_the_engine_may_grow(m.now, m.now.size() + 1, "the placed operations of the evaluation");
            m.now.push_back(marks_of_the_operations_made::made_operation{x.name, 0, x.R, k_sig});
      }

}
//// (an evaluation starts: the marks of the one that ended, read where its operations are, become those of the
////  evaluation before)
inline void start_the_marks_of_an_evaluation() {

      marks_of_the_operations_made& m = *marks_of_this_thread;
      state_of_the_thread& s = state_of_this_thread();
      if (reports()) {
            std::fprintf(stderr, "MARKS in evaluation %ld: %zu operations placed, %ld found among the %zu of "
                         "the evaluation before, %ld not; %ld marks taken, %zu operations marked\n",
                         s.evaluations, m.now.size(), m.found, m.before.size(), m.not_found, m.marks_taken,
                         m.marked.size());
      }
      if (2 * m.now.size() >= m.before.size()) {
            //// (one not marked for its unread values: so still; one marked and not read twice in turn: 6)
            for (const int place : m.skipped) {
                  if (static_cast<std::size_t>(place) >= m.now.size()) continue;
                  m.now[place].marks = 4;
            }
            for (const int place : m.marked) {
                  if (static_cast<std::size_t>(place) >= m.now.size()) continue;
                  const int was = s.pool[place].marks_before;
                  m.now[place].marks = s.pool[place].kept_values_were_read ? 3 : (was == 1 || was == 6 ? 6 : 1);
            }
            m.before.swap(m.now);
      }
      m.now.clear();
      m.marked.clear();
      m.skipped.clear();
      m.expected = 0;
      m.found = 0;
      m.not_found = 0;
      m.marks_taken = 0;

}
inline void ensure_parameters_materialized_for_evaluation(const state_of_the_thread& st);
//// operation k of this evaluation: made at the first gradient, bound again by every later one (a slot made
//// after the first is counted)
//// (cut RP1 b, the contract of the pair: next_operation(-1), which next_operation() is, takes the next number
////  exactly as before. next_operation(number) makes THAT number of this evaluation fresh again in place, for a fused
////  fill's freed F or C: the number must already be taken (0 <= number < taken, else a stop by name); taken is not
////  raised and the pool does not grow; the fast-slot clear and the fresh block below run for it as for a new one.
////  The caller has run FR2's sweep for that number first)
inline long next_operation(const long number_to_make_fresh) {

      state_of_the_thread& st = state_of_this_thread();
      long k = number_to_make_fresh;
      if (__builtin_expect(number_to_make_fresh < 0, 1)) {
            k = st.taken++;
            if (__builtin_expect(k == 0, 0)) {
                  ensure_parameters_materialized_for_evaluation(st);
                  if (chunking_is_on() && st.local_completed == 0) {
                        maybe_push_after_first_reverse_node(st.depth);
                  }
            }
            if (__builtin_expect(k >= static_cast<long>(st.pool.size()), 0)) {
                  if (st.completed > 0) st.made_after_the_first += 1;
                  //// (cut RG1: after the seal the pool never grows past its capacity, so no operation moves)
                  the_vector_of_the_engine_may_grow(st.pool, st.pool.size() + 1, "the pool of operations");
                  st.pool.emplace_back();
                  if (st.marked.size() < st.pool.size()) {
                        const inside_the_engine growing_pool;
                        const std::size_t room = std::max<std::size_t>(256, 2 * st.pool.size());
                        the_vector_of_the_engine_may_grow(st.connected, room, "the connected operations");
                        the_vector_of_the_engine_may_grow(st.marked, room, "the marks of the operations");
                        the_vector_of_the_engine_may_grow(st.rel_id, room, "the relative ids of the operations");
                        st.connected.reserve(room);
                        st.marked.resize(room, 0);
                        st.rel_id.resize(room, 0);
                  }
            }
      } else if (number_to_make_fresh >= st.taken) {
            throw std::logic_error("auto-chunking: an operation number to make fresh again was never taken in this "
                                   "evaluation (next_operation of a freed fill's F or C)");
      }
      if (__builtin_expect(k >= 0 && k < most_operations_of_a_handle, 1)) {
            fast_kept_read_slot& fslot = st.fast_kept_slots[(k + 1) & 3];
            const std::uint32_t k_tag = (static_cast<std::uint32_t>(k + 1) << 2) | 1u;
            if (__builtin_expect(fslot.op_tag == k_tag, 0)) fslot.op_tag = 0u;
      }
      //// (every field a maker may leave unset: the value a new operation has, never what the operation
      ////  made in this place by the evaluation before left there)
      operation& fresh = st.pool[k];
      fresh.created_var_stack_size = (stan::math::ChainableStack::instance_ != nullptr)
                                         ? stan::math::ChainableStack::instance_->var_stack_.size()
                                         : 0;
      fresh.shared = false;
      fresh.multi_sources = 0;
      fresh.concatenates = false;
      fresh.kept_for_later_closings = false;
      fresh.kept_values_were_read = false;
      fresh.marks_before = 0;
      fresh.holders = 0;
      fresh.was_held_at_seed0 = false;
      //// (cut XR1-P: a new operation was given back by no probe flush)
      fresh.given_back_in_the_probe = false;
      fresh.forward_is_pointwise_of_one = false;
      fresh.forward_reads_its_kept_values = false;
      fresh.skips_its_dead_forward = false;
      fresh.forward_only_reads_its_operands = false;
      fresh.evaluation_its_operands_were_marked = -1;
      fresh.keeps_every_row = false;
      fresh.writes_onto_one_value = false;
      fresh.source_rows_given_once = false;
      fresh.gave_its_source_rows_once = false;
      fresh.count_of_the_rows = nullptr;
      fresh.scratch_columns = 3;
      fresh.chain_fusions = 0;
      fresh.last_row_read_as_a_var = -2;
      fresh.rows_read_as_vars_one_after_the_other = 0;
      fresh.connected_closing = nullptr;
      fresh.recurrence = -1;
      fresh.part = nullptr;
      fresh.element_of = -1;
      fresh.forward = nullptr;
      fresh.reverse = nullptr;
      fresh.replay = nullptr;
      fresh.written = false;
      fresh.rows = nullptr;
      fresh.name = -1;
      fresh.n_operands = 0;
      fresh.source = 0;
      fresh.once = false;
      fresh.reads_a_cut_one_once = false;
      fresh.gathers = false;
      fresh.reads_its_kept_values = false;
      fresh.rows_given = false;
      fresh.one_piece = false;
      fresh.scans = false;
      fresh.multiplies_chunks = false;
      //// (cut GLM1: no value made once and no finish, until a closing's choose sets them)
      fresh.value_made_once_of_the_closing = nullptr;
      fresh.finish_of_the_one_numbers = nullptr;
      //// (cut PL2: no LOG_ZERO return, until a closing's choose sets it)
      fresh.meets_a_whole_call_return_of_the_closing = nullptr;
      fresh.log_zero_of_stocks_call = 0;
      fresh.carry_only_in_scan_pass = false;
      fresh.lse_packet_ready = false;
      fresh.folds = false;
      fresh.selects_one_row = false;
      fresh.keeps_its_values = false;
      fresh.source_rows_of = nullptr;
      fresh.R = 0;
      fresh.original = -1;
      //// (cut G12p: its own place in the pool)
      fresh.index_in_its_list = k;
      fresh.in_the_clones = false;
      fresh.propto = false;
      fresh.reads_the_nuisance_block = false;
      fresh.position = 0;
      fresh.nuisance_stride = 1;
      fresh.nuisance_values = nullptr;
      fresh.nuisance_gradient = nullptr;
      fresh.upstream = false;
      fresh.scan_adjoint = 0.0;
      fresh.last_copy = -1;
      fresh.segmented = false;
      fresh.first_segment = -1;
      fresh.last_segment = -1;
      fresh.running = 0.0;
      fresh.winning_row = -1;
      fresh.count = 0;
      fresh.values_of_every_row = nullptr;
      fresh.whole = nullptr;
      fresh.writes_in_a_row = 0;
      fresh.chain = nullptr;
      fresh.chain_steps_of_chunk = -1;
      fresh.chain_steps_first = -1;
      fresh.chain_steps_count = -1;
      fresh.workspace_rows = 0;
      fresh.bound_block = -1;
      fresh.bound_rows = 0;
      fresh.lse_segment = -1;
      fresh.bound_with_adjoints = false;
      fresh.bound_pure = false;
      fresh.bound_temp_gen = 0;
      fresh.has_partial_restore = false;
      fresh.partial_saved_rows = nullptr;
      return k;

}
//// (RP1 b: every maker of an operation takes the next number, as it always has)
inline long next_operation() {

      return next_operation(-1);

}

//// persistent storage and connected-execution storage (no limit but the memory: a model is never refused)
constexpr long doubles_of_a_block = 8L << 10;
constexpr int max_blocks = 4096;
struct blocks_of_the_thread {

      std::vector<double*> block;
      std::vector<long> capacity;
      long block_doubles = doubles_of_a_block;
      //// (the numbers of the evaluation: a new block is at least an eighth of all the blocks made so far, so the count
      ////  of blocks grows with the log of the numbers asked and never reaches max_blocks, whatever the sizes asked as the
      ////  chunk length changes between sampling calls)
      bool grows_by_an_eighth = false;
      int n = 0;
      int current = 0;
      int big_current_cached = 0;
      long used = 0;
      long reserved = 0;
      int peak_current = 0;
      long peak_used = 0;
      //// (regions an operation gave back when it needed a larger one: taken again before a new carve; made with the
      ////  blocks, a region past the last place left where it is)
      static constexpr int max_given_back = 4096;
      //// (the record of those regions: max_given_back places, taken once from the one workspace of the chain at the
      ////  first region given back, never grown; once the workspace is sealed, take() refuses it with its named error)
      std::pair<double*, long>* given_back = nullptr;
      int n_given_back = 0;
      //// (cut BS2 b: the requests above block_doubles, each in a block of its own, in a store of their own, so no small
      ////  carve ever shifts them: the k-th big request of an evaluation takes the k-th big block. Only the two stores that
      ////  grow by an eighth have one, made with them before the seal; its current is the next big block)
      blocks_of_the_thread* big_requests = nullptr;
      std::uintptr_t min_addr = ~std::uintptr_t{0};
      std::uintptr_t max_addr = 0;
      explicit blocks_of_the_thread(const long doubles)
          : block_doubles(doubles) {}
      ~blocks_of_the_thread() {

            for (int i = 0; i < n; i++) {
                  ::nico::made_once_per_chain::release(block[i]);
            }
            ::nico::made_once_per_chain::release(given_back);
            delete big_requests;

      }

};
inline constexpr off_tls_ptr_proxy<blocks_of_the_thread, &off_tls_aux_tables::blocks_main>
    blocks_of_this_thread{};
inline blocks_of_the_thread& blocks() {

      if (blocks_of_this_thread == nullptr) blocks_of_this_thread = new blocks_of_the_thread(doubles_of_a_block);
      return *blocks_of_this_thread;

}
inline constexpr off_tls_ptr_proxy<blocks_of_the_thread, &off_tls_aux_tables::blocks_conn>
    connected_blocks_of_the_thread{};
inline blocks_of_the_thread& connected_blocks() {

      if (connected_blocks_of_the_thread == nullptr) {
            connected_blocks_of_the_thread = new blocks_of_the_thread(doubles_of_a_block);
      }
      return *connected_blocks_of_the_thread;

}
inline void destroy_kept_value_arena(void* p) {

      delete static_cast<blocks_of_the_thread*>(p);

}

//// (cut WB1, the checker's 17:4x ruling: the bytes of the workspace made once and used in sampling: the main and the
////  connected stores, and both holders of the numbers of the evaluation with their big stores; the one figure every
////  line of workspace_bytes takes, so they never differ, and a larger figure than before WB1, which left the holders out)
inline double bytes_of_the_workspace_made_once() {

      const auto reserved_of = [](const blocks_of_the_thread* const holder) -> long {
            if (holder == nullptr) return 0;
            return holder->reserved + (holder->big_requests != nullptr ? holder->big_requests->reserved : 0);
      };
      const long main_res = blocks_of_this_thread != nullptr ? blocks_of_this_thread->reserved : 0L;
      const long conn_res = connected_blocks_of_the_thread != nullptr ? connected_blocks_of_the_thread->reserved : 0L;
      return sizeof(double)
             * static_cast<double>(main_res + conn_res + reserved_of(off_tls_aux().blocks_eval_num)
                                   + reserved_of(off_tls_aux().blocks_engine_num));

}
inline void add_a_block(
    blocks_of_the_thread& storage,
    const long capacity) {

      if (storage.n == max_blocks) {
            throw std::bad_alloc();
      }
      //// (from the one workspace of the chain once it is allocated: vectors_of_the_chain_workspace.hpp)
      double* memory = static_cast<double*>(
          ::nico::made_once_per_chain::take(
              64,
              sizeof(double) * static_cast<std::size_t>(capacity),
              "a block of the engine's storage (add_a_block)"));
      storage.block.push_back(memory);
      storage.capacity.push_back(capacity);
      storage.n++;
      storage.reserved += capacity;
      const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(memory);
      const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(memory + capacity);
      if (lo < storage.min_addr) storage.min_addr = lo;
      if (hi > storage.max_addr) storage.max_addr = hi;

}
inline double* carve_from(blocks_of_the_thread& storage,
                           const long n) {

      if (n < 0 || n > std::numeric_limits<long>::max() - 7) throw std::bad_alloc();
      if (n == 0) return nullptr;
      const long rounded = (n + 7) / 8 * 8;
      //// (cut BS2 b: a request above block_doubles of a store with big_requests takes the next big block that fits,
      ////  from its current, one too small passed; none: before the seal a block of exactly its size, after it the named
      ////  error with k, its size and the k-th big block's size)
      if (storage.big_requests != nullptr && rounded > storage.block_doubles) {
            blocks_of_the_thread& big = *storage.big_requests;
            const int k = big.current;
            while (big.current < big.n && rounded > big.capacity[big.current]) big.current += 1;
            storage.big_current_cached = big.current;
            if (big.current == big.n) {
                  if (::nico::made_once_per_chain::this_thread_has_a_chain()
                      && ::nico::made_once_per_chain::state_of_this_chain().is_sealed) {
                        throw std::runtime_error("auto-chunking: big request " + std::to_string(k) + " of this evaluation asked for "
                                                 + std::to_string(rounded) + " numbers during sampling; the big block it reaches holds "
                                                 + (k < big.n ? std::to_string(big.capacity[k]) : std::string("none"))
                                                 + ", outside the workspace of the chain made once before sampling");
                  }
                  add_a_block(big, rounded);
                  //// (cut BS2 b c: counted as the small path counts its blocks)
                  if (state_of_this_thread().completed > 0) state_of_this_thread().made_after_the_first += 1;
                  state_of_this_thread().workspace_bytes = bytes_of_the_workspace_made_once();
            }
            double* const out = big.block[big.current];
            big.current += 1;
            storage.big_current_cached = big.current;
            return out;
      }
      while (storage.current < storage.n
             && rounded > storage.capacity[storage.current] - storage.used) {
            ++storage.current;
            storage.used = 0;
      }
      if (storage.current == storage.n) {
            const long an_eighth_of_the_blocks = storage.grows_by_an_eighth ? (storage.reserved / 8 + 7) / 8 * 8 : 0L;
            add_a_block(storage, std::max(std::max(storage.block_doubles, rounded), an_eighth_of_the_blocks));
            if (state_of_this_thread().completed > 0) state_of_this_thread().made_after_the_first += 1;
            state_of_this_thread().workspace_bytes = bytes_of_the_workspace_made_once();
      }
      double* out = storage.block[storage.current] + storage.used;
      storage.used += rounded;
      if (storage.current > storage.peak_current
          || (storage.current == storage.peak_current && storage.used > storage.peak_used)) {
            storage.peak_current = storage.current;
            storage.peak_used = storage.used;
      }
      return out;

}
inline constexpr off_tls_ptr_proxy<
    blocks_of_the_thread, &off_tls_aux_tables::blocks_kept_idx>
    kept_index_blocks_of_the_thread{};
inline blocks_of_the_thread& kept_index_blocks() {

      if (kept_index_blocks_of_the_thread == nullptr) {
            kept_index_blocks_of_the_thread = new blocks_of_the_thread(doubles_of_a_block);
      }
      return *kept_index_blocks_of_the_thread;

}
//// (the first reverse pass of the first evaluation: every workspace is given as many blocks again as that
////  evaluation made, none of them touched, so a later evaluation whose closings hold more at once makes none)
inline void add_as_many_blocks_again(blocks_of_the_thread& storage) {

      if (the_workspace_is_sealed() || storage.n <= 0 || storage.n >= max_blocks) return;
      const int chk_cur = std::max(storage.current, storage.peak_current);
      while (storage.n <= chk_cur + 2 && storage.n < max_blocks) {
            const long an_eighth_of_the_blocks = storage.grows_by_an_eighth ? (storage.reserved / 8 + 7) / 8 * 8 : 0L;
            add_a_block(storage, std::max(storage.block_doubles, an_eighth_of_the_blocks));
      }

}
inline blocks_of_the_thread& kept_value_arena_of_this_thread();
inline void reserve_the_workspaces_again() {

      if (blocks_of_this_thread != nullptr) {
            add_as_many_blocks_again(*blocks_of_this_thread);
      }
      if (connected_blocks_of_the_thread != nullptr) {
            add_as_many_blocks_again(*connected_blocks_of_the_thread);
      }
      if (kept_index_blocks_of_the_thread != nullptr) {
            add_as_many_blocks_again(*kept_index_blocks_of_the_thread);
      }
      if (state_of_this_thread().shared_temps != nullptr
          && state_of_this_thread().shared_temps->kept_value_arena != nullptr) {
            add_as_many_blocks_again(
                *static_cast<blocks_of_the_thread*>(state_of_this_thread().shared_temps->kept_value_arena));
      }
      //// (cut WB1: the one figure, with the holders of the numbers of the evaluation and their big stores)
      state_of_this_thread().workspace_bytes = bytes_of_the_workspace_made_once();

}
inline void carve_the_kept_index_blocks_from_their_start() {

      if (kept_index_blocks_of_the_thread == nullptr) {
            return;
      }
      kept_index_blocks_of_the_thread->current = 0;
      kept_index_blocks_of_the_thread->used = 0;

}
inline void prepare_the_workspaces() {

      state_of_the_thread& st_ws = state_of_this_thread();
      if (st_ws.shared_temps == nullptr) {
            st_ws.shared_temps = new shared_closing_temps_of_the_thread;
      }
      if (blocks_of_this_thread != nullptr) {
            blocks_of_this_thread->current = 0;
            blocks_of_this_thread->used = 0;
      }
      if (connected_blocks_of_the_thread != nullptr) {
            connected_blocks_of_the_thread->current = 0;
            connected_blocks_of_the_thread->used = 0;
      }

}
inline void* carve_for_the_kept_indices(const std::size_t bytes) {

      //// (Stan's arena only before any workspace is sealed; once sealed, never the arena: the index blocks already
      ////  reserved, and past their last place add_a_block's error at max_blocks)
      const bool sealed = ::nico::made_once_per_chain::this_thread_has_a_chain()
          ? ::nico::made_once_per_chain::state_of_this_chain().is_sealed
          : ::nico::made_once_per_chain::chains_sealed_in_the_process().load(std::memory_order_acquire) > 0;
      if (kept_index_blocks().n == max_blocks && !sealed) return bytes_on_the_arena(bytes);
      return carve_from(kept_index_blocks(), static_cast<long>((bytes + 7) / 8));

}
inline double* carve(const long n) {

      return carve_from(blocks(), n);

}
inline constexpr off_tls_ptr_proxy<
    blocks_of_the_thread, &off_tls_aux_tables::blocks_eval_num>
    blocks_of_the_numbers_of_the_evaluation{};
inline constexpr off_tls_val_proxy<long, &off_tls_aux_tables::eval_of_num_blocks>
    evaluation_of_the_numbers_of_the_evaluation{};
//// (the blocks made once for the numbers of an evaluation, whether or not an evaluation runs: never Stan's arena,
////  so nothing taken here is freed by a nested gradient's recovery)
inline double* numbers_of_the_blocks_made_once(const long n,
                                               const bool for_an_engine_storage) {

      //// (cut C2a part B: the engine storages' own blocks or the numbers of the evaluation's, each with its holder and
      ////  its evaluation, the same rules for both)
      blocks_of_the_thread*& holder = for_an_engine_storage ? off_tls_aux().blocks_engine_num : off_tls_aux().blocks_eval_num;
      long& evaluation_of_the_holder
          = for_an_engine_storage ? off_tls_aux().eval_of_engine_blocks : off_tls_aux().eval_of_num_blocks;
      if (holder == nullptr) {
            //// (the holder is made before the seal, by the setup's gradients; asked for first after the seal it is a
            ////  named error, before anything is made)
            const bool sealed = ::nico::made_once_per_chain::this_thread_has_a_chain()
                ? ::nico::made_once_per_chain::state_of_this_chain().is_sealed
                : ::nico::made_once_per_chain::chains_sealed_in_the_process().load(std::memory_order_acquire) > 0;
            if (sealed) {
                  throw std::runtime_error(for_an_engine_storage
                                               ? "auto-chunking: the engine storages' own blocks first asked for during "
                                                 "sampling: their holder is made only before the seal"
                                               : "auto-chunking: the numbers of the evaluation first asked for during "
                                                 "sampling: their holder is made only before the seal");
            }
            //// (cut C2a part B, fault 2: both holders made together, at the first ask of either before the seal, so
            ////  neither is first asked for after it, as the one shared holder of before never was)
            //// (cut BS2 b: each with its store of the big requests, made with it)
            if (off_tls_aux().blocks_eval_num == nullptr) {
                  off_tls_aux().blocks_eval_num = new blocks_of_the_thread(doubles_of_a_block / 16);
                  off_tls_aux().blocks_eval_num->grows_by_an_eighth = true;
                  off_tls_aux().blocks_eval_num->big_requests = new blocks_of_the_thread(doubles_of_a_block / 16);
            }
            if (off_tls_aux().blocks_engine_num == nullptr) {
                  off_tls_aux().blocks_engine_num = new blocks_of_the_thread(doubles_of_a_block / 16);
                  off_tls_aux().blocks_engine_num->grows_by_an_eighth = true;
                  off_tls_aux().blocks_engine_num->big_requests = new blocks_of_the_thread(doubles_of_a_block / 16);
            }
      }
      blocks_of_the_thread& storage = *holder;
      if (evaluation_of_the_holder != state_of_this_thread().evaluations) {
            evaluation_of_the_holder = state_of_this_thread().evaluations;
            storage.current = 0;
            storage.used = 0;
            if (storage.big_requests != nullptr) storage.big_requests->current = 0;
            storage.big_current_cached = 0;
      }
      return carve_from(storage, std::max(n, 1L));

}
//// (the last carve of the numbers of the evaluation taken back, when p is that carve: Eigen's panels of a product are
////  given back in the order they were taken, so the next product takes the same, still hot, numbers; any other p is
////  left as it is, given back with the evaluation)
//// (cut OA1 (5): whether the carve was taken back, so a caller whose free is not the last carve can count it)
inline bool give_back_the_last_numbers_of_the_evaluation(const double* p,
                                                         const long n) {

      if (p == nullptr || n <= 0) return false;
      //// (cut C2aB-g: since cut C2a part B a carve of numbers_in_storage_made_once is the engine storages' holder's, so
      ////  the last carve of either holder is taken back, each holder by its own evaluation; a carve is the last of one
      ////  holder at most)
      const long rounded = (std::max(n, 1L) + 7) / 8 * 8;
      const long evaluation_now = state_of_this_thread().evaluations;
      const auto take_back_from = [p, rounded, evaluation_now](blocks_of_the_thread* const holder,
                                                                 const long evaluation_of_the_holder) {
            if (holder == nullptr || evaluation_of_the_holder != evaluation_now) return false;
            blocks_of_the_thread& storage = *holder;
            //// (cut BS2 b: a big carve is its big block's start; given back when that block is the last big one taken)
            if (storage.big_requests != nullptr && rounded > storage.block_doubles) {
                  blocks_of_the_thread& big = *storage.big_requests;
                  if (big.current > 0 && big.block[big.current - 1] == p) {
                        big.current -= 1;
                        storage.big_current_cached = big.current;
                        return true;
                  }
                  return false;
            }
            if (storage.current >= storage.n) return false;
            if (storage.used >= rounded && storage.block[storage.current] + (storage.used - rounded) == p) {
                  storage.used -= rounded;
                  return true;
            }
            return false;
      };
      off_tls_aux_tables& aux = off_tls_aux();
      //// (cut GB1: never below a place a loop window kept, the open window's or the held one's, so its flush's
      ////  back_to_the_place finds the store at or above it; a carve made before the window and freed inside it stays,
      ////  and the caller sees it was not taken back)
      const auto below_a_place_kept = [&aux, rounded]() {
            if (aux.blocks_eval_num == nullptr) return false;
            const blocks_of_the_thread& storage = *aux.blocks_eval_num;
            const long used_after = storage.used - rounded;
            const bool a_window_is_open = ::nico::made_once_per_chain::this_thread_has_a_chain()
                                          && c09_chunk_active_of_this_chain() != 0;
            //// (cut BS2 b: a big carve against the windows' big marks)
            if (storage.big_requests != nullptr && rounded > storage.block_doubles) {
                  const int big_after = storage.big_requests->current - 1;
                  if (a_window_is_open && aux.c09_store_at_open_evaluation == aux.eval_of_num_blocks
                      && big_after < aux.c09_store_at_open_big_current) {
                        return true;
                  }
                  return aux.c09_held && aux.c09_store_of_the_held_evaluation == aux.eval_of_num_blocks
                         && big_after < aux.c09_store_of_the_held_big_current;
            }
            if (a_window_is_open && aux.c09_store_at_open_evaluation == aux.eval_of_num_blocks
                && (storage.current < aux.c09_store_at_open_current
                    || (storage.current == aux.c09_store_at_open_current && used_after < aux.c09_store_at_open_used))) {
                  return true;
            }
            if (aux.c09_held && aux.c09_store_of_the_held_evaluation == aux.eval_of_num_blocks
                && (storage.current < aux.c09_store_of_the_held_current
                    || (storage.current == aux.c09_store_of_the_held_current
                        && used_after < aux.c09_store_of_the_held_used))) {
                  return true;
            }
            return false;
      };
      if (!below_a_place_kept() && take_back_from(aux.blocks_eval_num, aux.eval_of_num_blocks)) return true;
      return take_back_from(aux.blocks_engine_num, aux.eval_of_engine_blocks);

}
//// (FIX-7d/7e: zero-header membership test for std::vector<int> buffers carved from blocks_eval_num or blocks_engine_num)
inline bool pointer_is_in_numbers_of_the_evaluation(const void* const p) noexcept {

      if (p == nullptr) return false;
      if (::nico::made_once_per_chain::this_thread_has_a_chain() == false) return false;
      if (pointer_to_the_state_of_this_chain() == nullptr) return false;
      const off_tls_aux_tables& aux = off_tls_aux();
      const blocks_of_the_thread* const ev = aux.blocks_eval_num;
      const blocks_of_the_thread* const eng = aux.blocks_engine_num;
      if (ev == nullptr && eng == nullptr) return false;
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
      const auto in_store = [](const blocks_of_the_thread& st_blk,
                               const std::uintptr_t target) noexcept -> bool {
            if (target < st_blk.min_addr || target >= st_blk.max_addr) return false;
            for (int b = 0; b < st_blk.n; b++) {
                  const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(st_blk.block[b]);
                  const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(st_blk.block[b] + st_blk.capacity[b]);
                  if (target >= lo && target < hi) return true;
            }
            return false;
      };
      if (ev != nullptr) {
            if (in_store(*ev, addr)) return true;
            if (ev->big_requests != nullptr && in_store(*ev->big_requests, addr)) return true;
      }
      if (eng != nullptr) {
            if (in_store(*eng, addr)) return true;
            if (eng->big_requests != nullptr && in_store(*eng->big_requests, addr)) return true;
      }
      return false;

}
//// (the place of the numbers of the evaluation, kept before a carve whose numbers are dead once a chunk's reverse has
////  run, and put back after it: both the block and the place in it, so a carve that moved on to the next block is
////  given back as well, which the give-back of the last carve above cannot do; a store already below the place kept,
////  so numbers taken before it would be handed out again, is a stop by name)
struct place_of_the_store {

      long evaluation = -1;
      int current = 0;
      long used = 0;
      int n_given_back = 0;
      //// (cut BS2 b: the big requests' cursor)
      int big_current = 0;

};
inline place_of_the_store place_of_the_store_of_the_evaluation() {

      place_of_the_store place;
      if (blocks_of_the_numbers_of_the_evaluation == nullptr) return place;
      if (evaluation_of_the_numbers_of_the_evaluation != state_of_this_thread().evaluations) return place;
      const blocks_of_the_thread& storage = *blocks_of_the_numbers_of_the_evaluation;
      place.evaluation = evaluation_of_the_numbers_of_the_evaluation;
      place.current = storage.current;
      place.used = storage.used;
      place.n_given_back = storage.n_given_back;
      place.big_current = storage.big_requests != nullptr ? storage.big_requests->current : 0;
      return place;

}
//// (cut NW1: the place of the numbers of the evaluation now, for stack_alloc's c09_save: this evaluation, and its
////  store's block and place, or its start when nothing was carved from it yet in this evaluation)
__attribute__((always_inline)) inline void the_place_of_the_numbers_now_with_aux(const off_tls_aux_tables& aux,
                                                                                 stan::math::ChainableStack::AutodiffStackStorage* const tape,
                                                                                 long& evaluation,
                                                                                 int& current,
                                                                                 long& used,
                                                                                 int& big_current) noexcept {

      //// (cut NW1 c: this evaluation's start even with no holder yet: a holder made later in the same evaluation starts
      ////  at block 0, so only what is carved after the mark can match, and nothing matches while there is none)
      //// (cut NW1 f: only while an evaluation runs; outside one the mark has no place, -1)
      const state_of_the_thread* const st
          = tape != nullptr ? tape->nico_state_of_the_chain_.state_of_the_engine : nullptr;
      const bool runs = st != nullptr && st->open && st->tape == tape
                        && tape->nested_var_stack_sizes_.size() == st->depth
                        && tape->var_stack_.size() >= st->stack_at_the_start;
      evaluation = runs ? st->evaluations : -1;
      const blocks_of_the_thread* const blocks = aux.blocks_eval_num;
      if (evaluation < 0 || blocks == nullptr || aux.eval_of_num_blocks != evaluation) {
            current = 0;
            used = 0;
            big_current = 0;
            return;
      }
      current = blocks->current;
      used = blocks->used;
      //// (cut BS2 b: cached big requests cursor on the same cache line as current and used)
      big_current = blocks->big_current_cached;

}
inline void the_place_of_the_numbers_now(long& evaluation, int& current, long& used, int& big_current) {

      the_place_of_the_numbers_now_with_aux(off_tls_aux(), stan::math::ChainableStack::instance_,
                                            evaluation, current, used, big_current);

}
//// (cut NW1: p carved from the numbers of the evaluation after the place kept, in the same evaluation: from the
////  place's block and place to the store's block and place now, each block between whole; cut BS2 b: or in a big
////  block taken since the mark's big cursor, each whole)
__attribute__((always_inline)) inline bool lies_in_the_numbers_since_with_aux(const off_tls_aux_tables& aux,
                                                                              const long evaluation,
                                                                              const int current,
                                                                              const long used,
                                                                              const int big_current,
                                                                              const void* p) noexcept {

      if (p == nullptr || evaluation < 0) return false;
      const blocks_of_the_thread* const blocks = aux.blocks_eval_num;
      if (blocks == nullptr || aux.eval_of_num_blocks != evaluation) return false;
      const blocks_of_the_thread& storage = *blocks;
      const int big_now = storage.big_current_cached;
      //// (cut NW1 b: nothing carved since the place kept, the common case: a no in three compares, before any walk)
      if (storage.current == current && storage.used == used && big_now == big_current) return false;
      const std::uintptr_t p_addr = reinterpret_cast<std::uintptr_t>(p);
      const bool in_small_env = p_addr >= storage.min_addr && p_addr < storage.max_addr;
      const bool in_big_env = storage.big_requests != nullptr && big_now > big_current
          && p_addr >= storage.big_requests->min_addr && p_addr < storage.big_requests->max_addr;
      if (!in_small_env && !in_big_env) return false;
      return [](const blocks_of_the_thread* const st, const int cur, const long u, const int big_cur,
                const int big_n, const void* const ptr) __attribute__((noinline, cold)) -> bool {
            const std::uintptr_t q_addr = reinterpret_cast<std::uintptr_t>(ptr);
            if (!(st->current == cur && st->used == u)
                && q_addr >= st->min_addr && q_addr < st->max_addr) {
                  for (int blk = cur; blk <= st->current && blk < st->n; blk++) {
                        const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(st->block[blk] + (blk == cur ? u : 0));
                        const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(st->block[blk] + (blk == st->current ? st->used : st->capacity[blk]));
                        if (q_addr >= lo && q_addr < hi) return true;
                  }
            }
            if (st->big_requests != nullptr && big_n > big_cur) {
                  const blocks_of_the_thread& big = *st->big_requests;
                  if (q_addr >= big.min_addr && q_addr < big.max_addr) {
                        for (int blk = std::min(big_n, big.n); blk-- > big_cur;) {
                              const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(big.block[blk]);
                              const std::uintptr_t hi = reinterpret_cast<std::uintptr_t>(big.block[blk] + big.capacity[blk]);
                              if (q_addr >= lo && q_addr < hi) return true;
                        }
                  }
            }
            return false;
      }(blocks, current, used, big_current, big_now, p);

}
inline bool lies_in_the_numbers_since(const long evaluation,
                                      const int current,
                                      const long used,
                                      const int big_current,
                                      const void* p) {

      if (p == nullptr || evaluation < 0) return false;
      return lies_in_the_numbers_since_with_aux(off_tls_aux(), evaluation, current, used, big_current, p);

}
//// (cut NW1 d: the bytes carved from the numbers of the evaluation since the place kept, in the same evaluation;
////  0 when nothing was carved since, or when the store went back below the place; cut BS2 b: and the big blocks
////  taken since the mark's big cursor, each whole)
__attribute__((always_inline)) inline std::size_t bytes_of_the_numbers_since_with_aux(const off_tls_aux_tables& aux,
                                                                                      const long evaluation,
                                                                                      const int current,
                                                                                      const long used,
                                                                                      const int big_current) noexcept {

      if (evaluation < 0) return 0;
      const blocks_of_the_thread* const blocks = aux.blocks_eval_num;
      if (blocks == nullptr || aux.eval_of_num_blocks != evaluation) return 0;
      const blocks_of_the_thread& storage = *blocks;
      const int big_now = storage.big_current_cached;
      if (storage.current == current && storage.used == used && big_now == big_current) return 0;
      return [](const blocks_of_the_thread* const st, const int cur, const long u,
                const int big_cur) __attribute__((noinline, cold)) -> std::size_t {
            long doubles = 0;
            const bool the_small_moved_on = st->current > cur || (st->current == cur && st->used > u);
            if (the_small_moved_on) {
                  for (int blk = cur; blk <= st->current && blk < st->n; blk++) {
                        const long lo = blk == cur ? u : 0;
                        const long hi = blk == st->current ? st->used : st->capacity[blk];
                        if (hi > lo) doubles += hi - lo;
                  }
            }
            if (st->big_requests != nullptr) {
                  const blocks_of_the_thread& big = *st->big_requests;
                  for (int blk = big_cur; blk < big.current && blk < big.n; blk++) doubles += big.capacity[blk];
            }
            return static_cast<std::size_t>(doubles) * sizeof(double);
      }(blocks, current, used, big_current);

}
inline std::size_t bytes_of_the_numbers_since(const long evaluation,
                                              const int current,
                                              const long used,
                                              const int big_current) {

      if (evaluation < 0) return 0;
      return bytes_of_the_numbers_since_with_aux(off_tls_aux(), evaluation, current, used, big_current);

}
inline void back_to_the_place(const place_of_the_store& place) {

      if (blocks_of_the_numbers_of_the_evaluation == nullptr) return;
      if (evaluation_of_the_numbers_of_the_evaluation != state_of_this_thread().evaluations) return;
      blocks_of_the_thread& storage = *blocks_of_the_numbers_of_the_evaluation;
      //// (a place kept in another evaluation is never put back: the store's numbers belong to this one)
      if (place.evaluation >= 0 && place.evaluation != evaluation_of_the_numbers_of_the_evaluation) {
            throw std::runtime_error("auto-chunking: back_to_the_place: the place was kept in another evaluation");
      }
      //// (a place kept before this evaluation's first carve: the store was empty then)
      const int current = place.evaluation == evaluation_of_the_numbers_of_the_evaluation ? place.current : 0;
      const long used = place.evaluation == evaluation_of_the_numbers_of_the_evaluation ? place.used : 0;
      const int n_given_back = place.evaluation == evaluation_of_the_numbers_of_the_evaluation ? place.n_given_back : 0;
      if (storage.current < current || (storage.current == current && storage.used < used)) {
            throw std::runtime_error("auto-chunking: back_to_the_place: the numbers of the evaluation are already below "
                                     "the place kept, so numbers taken before it would be given out again");
      }
      storage.current = current;
      storage.used = used;
      if (storage.n_given_back > n_given_back) storage.n_given_back = n_given_back;
      //// (cut BS2 b: the big requests given back too, so a loop chunk's big carves are taken again by its next chunk)
      if (storage.big_requests != nullptr) {
            const int big_current = place.evaluation == evaluation_of_the_numbers_of_the_evaluation ? place.big_current : 0;
            if (storage.big_requests->current < big_current) {
                  throw std::runtime_error("auto-chunking: back_to_the_place: the big requests of the evaluation are already "
                                           "below the place kept, so numbers taken before it would be given out again");
            }
            storage.big_requests->current = big_current;
            storage.big_current_cached = big_current;
      }

}
//// (FIX-7m (B1): snapshot and rewind the engine storage pool blocks_engine_num across per-chunk nested
////  replay scopes once nested_rev_autodiff has unwound and neither the ring nor the op pool grew)
inline place_of_the_store place_of_the_engine_store() {

      place_of_the_store place;
      if (::nico::made_once_per_chain::this_thread_has_a_chain() == false) return place;
      const off_tls_aux_tables& aux = off_tls_aux();
      if (aux.blocks_engine_num == nullptr) return place;
      if (aux.eval_of_engine_blocks != state_of_this_thread().evaluations) return place;
      const blocks_of_the_thread& storage = *aux.blocks_engine_num;
      place.evaluation = aux.eval_of_engine_blocks;
      place.current = storage.current;
      place.used = storage.used;
      place.n_given_back = storage.n_given_back;
      place.big_current = storage.big_requests != nullptr ? storage.big_requests->current : 0;
      return place;

}
inline void back_to_the_engine_place(const place_of_the_store& place) {

      if (::nico::made_once_per_chain::this_thread_has_a_chain() == false) return;
      off_tls_aux_tables& aux = off_tls_aux();
      if (aux.blocks_engine_num == nullptr) return;
      const long eval_now = state_of_this_thread().evaluations;
      if (aux.eval_of_engine_blocks != eval_now) return;
      if (place.evaluation >= 0 && place.evaluation != eval_now) return;
      blocks_of_the_thread& storage = *aux.blocks_engine_num;
      const int current = place.evaluation == eval_now ? place.current : 0;
      const long used = place.evaluation == eval_now ? place.used : 0;
      const int n_given_back = place.evaluation == eval_now ? place.n_given_back : 0;
      if (storage.current < current || (storage.current == current && storage.used < used)) return;
      storage.current = current;
      storage.used = used;
      if (storage.n_given_back > n_given_back) storage.n_given_back = n_given_back;
      if (storage.big_requests != nullptr) {
            const int big_current = place.evaluation == eval_now ? place.big_current : 0;
            if (storage.big_requests->current >= big_current) {
                  storage.big_requests->current = big_current;
                  storage.big_current_cached = big_current;
            }
      }

}
inline double* numbers_of_the_evaluation(const long n) {

      //// (outside a top-level evaluation, including nested autodiff scopes whose arena recover_memory_nested
      ////  rewinds while blocks_eval_num is not rewound, keep Stan's arena before and after allocation)
      if (evaluation_runs() == false) {
            return numbers_on_the_arena(n);
      }
      return numbers_of_the_blocks_made_once(n, false);

}
inline double* numbers_in_storage_made_once(const long n) {

      //// (cut C2a part B: during an open evaluation, including nested scopes whose storage must outlive
      ////  recover_memory_nested, carve from the engine storage blocks both before and after workspace
      ////  allocation so sizing counts every byte; outside an evaluation keep Stan's arena consistently)
      if (::nico::made_once_per_chain::this_thread_has_a_chain() == false) {
            return numbers_on_the_arena(n);
      }
      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      const state_of_the_thread& st = state_of_this_thread();
      if (st.open == false
          || tape == nullptr
          || st.tape != tape
          || tape->var_stack_.size() < st.stack_at_the_start) {
            return numbers_on_the_arena(n);
      }
      return numbers_of_the_blocks_made_once(n, true);

}
constexpr long nodes_of_a_page_off_the_ring = 4096;
//// (the slot of a node made when the ring came round: its page and the list of pages taken from the storage made
////  once when first needed, so any order of nodes is one read and one write; none when not taking and not there)
inline stan::math::vari** place_of_a_node_made_off_the_ring(ring_of_the_thread& ring_ref,
                                                             const long sequence,
                                                             const bool taking) {

      static_assert(sizeof(stan::math::vari*) == sizeof(double), "a node's pointer fits in one number");
      static_assert(sizeof(stan::math::vari**) == sizeof(double), "a page's pointer fits in one number");
      if (ring_ref.evaluation_of_the_pages != state_of_this_thread().evaluations) {
            ring_ref.pages_of_nodes_made_off_the_ring = nullptr;
            ring_ref.pages_in_the_list = 0;
            ring_ref.evaluation_of_the_pages = state_of_this_thread().evaluations;
      }
      const long place = sequence - ring_ref.first_of_the_evaluation;
      if (place < 0) return nullptr;
      const long page = place / nodes_of_a_page_off_the_ring;
      const long slot = place % nodes_of_a_page_off_the_ring;
      if (page >= ring_ref.pages_in_the_list) {
            if (!taking) return nullptr;
            long pages_wanted = ring_ref.pages_in_the_list > 0 ? ring_ref.pages_in_the_list : 1;
            while (pages_wanted <= page) pages_wanted *= 2;
            stan::math::vari*** const list = reinterpret_cast<stan::math::vari***>(
                numbers_of_the_blocks_made_once(pages_wanted, true));
            for (long p = 0; p < ring_ref.pages_in_the_list; p++) {
                  list[p] = ring_ref.pages_of_nodes_made_off_the_ring[p];
            }
            for (long p = ring_ref.pages_in_the_list; p < pages_wanted; p++) {
                  list[p] = nullptr;
            }
            ring_ref.pages_of_nodes_made_off_the_ring = list;
            ring_ref.pages_in_the_list = pages_wanted;
      }
      stan::math::vari**& page_of_the_node = ring_ref.pages_of_nodes_made_off_the_ring[page];
      if (page_of_the_node == nullptr) {
            if (!taking) return nullptr;
            page_of_the_node = reinterpret_cast<stan::math::vari**>(
                numbers_of_the_blocks_made_once(nodes_of_a_page_off_the_ring, true));
            std::fill(page_of_the_node, page_of_the_node + nodes_of_a_page_off_the_ring, nullptr);
      }
      return page_of_the_node + slot;

}
//// (vars kept for a read of a vector the model can still write: a block of the storage made once at
////  min(49, chunk_size) or more, else the arena)
inline stan::math::var_value<double>* vars_kept_for_a_read(const long n) {

      static_assert(sizeof(stan::math::var_value<double>) == sizeof(double), "a var fits in one number");
      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      //       return reinterpret_cast<stan::math::var_value<double>*>(numbers_in_storage_made_once(n));
      // }
      // return vars_on_the_arena(n);
      //// (every n from the storage made once: a dynamic-sized piece is never taken from the arena during sampling)
      return reinterpret_cast<stan::math::var_value<double>*>(numbers_in_storage_made_once(n));

}
//// (numbers kept for a read of numbers the model can still write: the same rule)
inline double* numbers_kept_for_a_read(const long n) {

      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      //       return numbers_in_storage_made_once(n);
      // }
      // return numbers_on_the_arena(n);
      return numbers_in_storage_made_once(n);

}
//// (integers kept for a read of an array the model can still write: the same rule)
inline int* integers_kept_for_a_read(const long n) {

      static_assert(sizeof(double) >= sizeof(int), "an int fits in one number");
      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      const long doubles = (n * static_cast<long>(sizeof(int))
                            + static_cast<long>(sizeof(double)) - 1)
                           / static_cast<long>(sizeof(double));
      return reinterpret_cast<int*>(numbers_in_storage_made_once(doubles));
      // }
      // return static_cast<int*>(bytes_on_the_arena(static_cast<std::size_t>(n) * sizeof(int)));

}
inline long* rows_kept_for_a_read(const long n) {

      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      //       return reinterpret_cast<long*>(numbers_in_storage_made_once(n));
      // }
      // return rows_on_the_arena(n);
      return reinterpret_cast<long*>(numbers_in_storage_made_once(n));

}
template <typename PtrT>
inline PtrT* pointers_kept_for_a_read(const long n) {

      static_assert(sizeof(PtrT) == sizeof(double), "a pointer fits in one number");
      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      //       return reinterpret_cast<PtrT*>(numbers_in_storage_made_once(n));
      // }
      // return static_cast<PtrT*>(bytes_on_the_arena(static_cast<std::size_t>(n) * sizeof(PtrT)));
      return reinterpret_cast<PtrT*>(numbers_in_storage_made_once(n));

}
template <typename ByteT>
inline ByteT* bytes_kept_for_a_read(const long n) {

      static_assert(sizeof(ByteT) == 1, "a single-byte type");
      // if (bigger_than_min_of_50_and_chunk_size(n)) {
      const long doubles = (n + static_cast<long>(sizeof(double)) - 1L) / static_cast<long>(sizeof(double));
      return reinterpret_cast<ByteT*>(numbers_in_storage_made_once(doubles));
      // }
      // return static_cast<ByteT*>(bytes_on_the_arena(static_cast<std::size_t>(n)));

}
inline int* integers_in_storage_made_once(const std::size_t n,
                                          void*& place_of_the_view) {

      static_assert(sizeof(range_of_an_array<int>) <= 4 * sizeof(double), "the view fits in 4 numbers");
      const long doubles = 4 + static_cast<long>((n + 1) / 2);
      //// (cut C2a part B: an engine storage, so the engine storages' own blocks)
      double* const numbers = numbers_in_storage_made_once(doubles);
      place_of_the_view = numbers;
      return reinterpret_cast<int*>(numbers + 4);

}
//// (the kept set-ups' own blocks: carved at the first evaluation only; a set-up that needs more after it is not
////  kept)
inline constexpr off_tls_ptr_proxy<
    blocks_of_the_thread, &off_tls_aux_tables::blocks_kept_setup>
    kept_set_up_blocks_of_the_thread{};
inline void reset_kept_set_ups_for_sweep(const bool model_or_N_changed) {

      if (kept_set_up_blocks_of_the_thread != nullptr) {
            kept_set_up_blocks_of_the_thread->current = 0;
            kept_set_up_blocks_of_the_thread->used = 0;
            kept_set_up_blocks_of_the_thread->peak_current = 0;
            kept_set_up_blocks_of_the_thread->peak_used = 0;
      }
      if (state_of_this_thread().shared_temps != nullptr
          && state_of_this_thread().shared_temps->kept_value_arena != nullptr) {
            blocks_of_the_thread& kv
                = *static_cast<blocks_of_the_thread*>(
                    state_of_this_thread().shared_temps->kept_value_arena);
            kv.current = 0;
            kv.used = 0;
            kv.peak_current = 0;
            kv.peak_used = 0;
      }
      if (kept_set_ups_of_this_thread != nullptr) {
            kept_set_ups_of_the_thread& kept = *kept_set_ups_of_this_thread;
            if (kept.taken > 0) {
                  for (std::size_t i = 0; i < kept_set_ups_of_the_thread::size; i++) {
                        kept.closings[i] = kept_set_up_of_a_closing{};
                  }
                  kept.taken = 0;
            }
            kept.bytes = 0;
      }
      if (model_or_N_changed && marks_of_this_thread != nullptr) {
            marks_of_the_operations_made& m = *marks_of_this_thread;
            m.before.clear();
            m.now.clear();
            m.marked.clear();
            m.skipped.clear();
            m.expected = 0;
            m.found = 0;
            m.not_found = 0;
            m.marks_taken = 0;
      }
      state_of_the_thread& s = state_of_this_thread();
      if (s.inside == 0) {
            if (connected_blocks_of_the_thread != nullptr) {
                  blocks_of_the_thread& cb = *connected_blocks_of_the_thread;
                  for (int i = 0; i < cb.n; i++) {
                        ::nico::made_once_per_chain::release(cb.block[i]);
                  }
                  cb.block.clear();
                  cb.capacity.clear();
                  cb.n = 0;
                  cb.current = 0;
                  cb.used = 0;
                  cb.reserved = 0;
                  cb.peak_current = 0;
                  cb.peak_used = 0;
                  cb.n_given_back = 0;
                  cb.min_addr = ~std::uintptr_t{0};
                  cb.max_addr = 0;
            }
            if (s.shared_temps != nullptr) {
                  shared_closing_temps_of_the_thread& st = *s.shared_temps;
                  for (int d = 0; d < shared_closing_temps_of_the_thread::max_depths; d++) {
                        for (double* p : st.retired[d]) ::nico::made_once_per_chain::release(p);
                        st.retired[d].clear();
                        st.has_retired[d] = false;
                        ::nico::made_once_per_chain::release(st.temp[d]);
                        st.temp[d] = nullptr;
                        st.cap[d] = 0;
                        ++st.gen[d];
                  }
            }
            for (std::size_t i = 0; i < s.pool.size(); i++) {
                  s.pool[i].bound_block = -1;
                  s.pool[i].bound_used = -1;
            }
            for (std::size_t i = 0; i < s.clones.size(); i++) {
                  s.clones[i].bound_block = -1;
                  s.clones[i].bound_used = -1;
            }
      }

}
inline void* carve_for_the_kept_set_ups(const std::size_t bytes) {

      if (kept_set_ups_of_this_thread == nullptr) return nullptr;
      const long doubles = static_cast<long>((bytes + 7) / 8);
      const long rounded = (doubles + 7) / 8 * 8;
      if (rounded <= 0) return nullptr;
      if (kept_set_ups_of_this_thread->bytes + 8 * rounded > (4L << 20)) return nullptr;
      if (state_of_this_thread().local_completed == 0
          && kept_set_up_blocks_of_the_thread == nullptr) {
            kept_set_up_blocks_of_the_thread
                = new blocks_of_the_thread(doubles_of_a_block / 2);
      }
      if (kept_set_up_blocks_of_the_thread == nullptr) return nullptr;
      blocks_of_the_thread& storage = *kept_set_up_blocks_of_the_thread;
      int cur = storage.current;
      long used = storage.used;
      while (cur < storage.n && rounded > storage.capacity[cur] - used) {
            ++cur;
            used = 0;
      }
      if (cur >= storage.n) {
            if (state_of_this_thread().local_completed != 0) return nullptr;
            const long add_cap = std::max(storage.block_doubles, rounded);
            if (storage.reserved + add_cap > (512L << 10)) return nullptr;
            if (storage.n == max_blocks) return nullptr;
      }
      kept_set_ups_of_this_thread->bytes += 8 * rounded;
      return carve_from(storage, doubles);

}
//// (room for n of what a kept set-up keeps: the room it has, else room carved at the first evaluation)
template <typename T>
inline bool room_in_the_kept_set_up(T*& at,
                                    long& room,
                                    const long n) {

      if (n <= room) return true;
      const long more = n + n / 4 + 16;
      void* carved = carve_for_the_kept_set_ups(static_cast<std::size_t>(more) * sizeof(T));
      if (carved == nullptr) return false;
      at = static_cast<T*>(carved);
      room = more;
      return true;

}
//// return a region only after its replacement has been acquired
inline void give_back(
    double* memory,
    const long n) {

      if (blocks_of_this_thread == nullptr) {
            return;
      }
      blocks_of_the_thread& storage = *blocks_of_this_thread;
      if (memory != nullptr && n > 0 && storage.n_given_back < blocks_of_the_thread::max_given_back) {
            //// (never caught here: once the workspace is sealed, take()'s named error stops the evaluation)
            if (storage.given_back == nullptr) {
                  storage.given_back = static_cast<std::pair<double*, long>*>(
                      ::nico::made_once_per_chain::take(
                          alignof(std::pair<double*, long>),
                          sizeof(std::pair<double*, long>)
                              * static_cast<std::size_t>(blocks_of_the_thread::max_given_back),
                          "the record of the regions given back (give_back)"));
            }
            storage.given_back[storage.n_given_back] = std::make_pair(
                memory,
                (n + 7) / 8 * 8);
            storage.n_given_back++;
      }

}
//// take the smallest available region, or a new carve, before releasing the old region
inline double* carve_in_place_of(
    double* old,
    const long old_n,
    const long n) {

      if (n < 0 || n > std::numeric_limits<long>::max() - 7) {
            throw std::bad_alloc();
      }
      blocks_of_the_thread& storage = blocks();
      const long rounded = (n + 7) / 8 * 8;
      if (old != nullptr && n > 0 && rounded <= old_n) {
            return old;
      }
      int best = -1;
      for (int i = 0; i < storage.n_given_back && rounded > 0; i++) {
            const long c = storage.given_back[i].second;
            if (c >= rounded && (best < 0 || c < storage.given_back[best].second)) {
                  best = i;
            }
      }
      double* out = nullptr;
      if (best < 0) {
            out = carve(n);
      } else {
            out = storage.given_back[best].first;
            const long left = storage.given_back[best].second - rounded;
            if (left >= 8) {
                  storage.given_back[best] = std::make_pair(
                      out + rounded,
                      left);
            } else {
                  storage.n_given_back--;
                  storage.given_back[best] = storage.given_back[storage.n_given_back];
            }
      }
      give_back(
          old,
          old_n);
      return out;

}

//// the most rows a chunk has asked of an operation at these chunks (their bytes, count and list), count among them
inline long most_rows_with(operation& op,
                           const long count) {

      if (op.bytes_of_most_rows != chunks.bytes_of_one_chunk
          || op.N_chunks_of_most_rows != count_and_list_of_the_chunks()
          || op.most_rows_name != op.name) {
            op.bytes_of_most_rows = chunks.bytes_of_one_chunk;
            op.N_chunks_of_most_rows = count_and_list_of_the_chunks();
            op.most_rows_name = op.name;
            op.most_rows_R = op.R;
            op.most_rows = 0;
      } else if (op.most_rows_R != op.R) {
            if (rows_are_cut(op.most_rows_R) && rows_are_cut(op.R)) {
                  op.most_rows = std::min(op.most_rows, op.R);
            } else {
                  op.most_rows = 0;
            }
            op.most_rows_R = op.R;
      }
      op.most_rows = std::max(op.most_rows, count);
      return op.most_rows;

}
//// (the rows an operation's workspace is bound at: the most a chunk has asked of it, in whole cache lines, so that the
//// columns of an operation of a few rows lie side by side)
inline long rows_bound_at(const long most_rows) {

      return std::max(8L, (most_rows + 7) / 8 * 8);

}
inline long quantized_bound_rows(const long most_rows,
                                 const long x_R,
                                 const long chunk_bound) noexcept {

      long r = std::max(8L, (most_rows + 7) / 8 * 8);
      if (chunk_bound > 0 && x_R > 0) {
            const long cap = ((x_R + 7) / 8) * 8;
            const long floor_r = std::min(cap, std::min(chunk_bound, 256L));
            if (r < floor_r) r = floor_r;
      }
      if (r <= 128L || (chunk_bound > 0 && r == chunk_bound)) {
            return r;
      }
      long b = 128L;
      while (b < r) {
            if (b + b / 2 >= r) {
                  b += b / 2;
                  break;
            }
            b *= 2;
      }
      if (chunk_bound >= r && b > chunk_bound) b = chunk_bound;
      if (x_R > 0 && r <= x_R) {
            const long cap = ((x_R + 7) / 8) * 8;
            if (b > cap) b = cap;
      }
      return b;

}
inline shared_closing_temps_of_the_thread& shared_closing_temps() {

      state_of_the_thread& s = state_of_this_thread();
      if (s.shared_temps == nullptr) s.shared_temps = new shared_closing_temps_of_the_thread;
      return *s.shared_temps;

}
inline double* acquire_shared_closing_temp(const int depth,
                                           const long need) {

      shared_closing_temps_of_the_thread& st = shared_closing_temps();
      if (need <= st.cap[depth]) return st.temp[depth];
      if (state_of_this_thread().local_completed > 0) return nullptr;
      const long new_cap = std::max(
          std::max(
              need,
              st.cap[depth] * 2L),
          4096L);
      double* const next = static_cast<double*>(
          ::nico::made_once_per_chain::take(
              64,
              static_cast<std::size_t>(new_cap) * sizeof(double),
              "a closing temp (acquire_shared_closing_temp)"));
      if (st.temp[depth] != nullptr) {
            the_vector_of_the_engine_may_grow(st.retired[depth], st.retired[depth].size() + 1, "the retired closing temps of the thread");
            st.retired[depth].push_back(st.temp[depth]);
            st.has_retired[depth] = true;
      }
      st.temp[depth] = next;
      st.cap[depth] = new_cap;
      ++st.gen[depth];
      return next;

}
inline bool reverse_reads_the_values_of_its_operands(const operation& reader);

//// (the checkpoints of a scan: its carry and small values, one column per partition depth or per chunk; sized
//// for the chunks of now, kept when they are big enough)
inline void size_the_checkpoints_of_a_scan(operation& op,
                                           const long small_rows) {

      using map_of_a_matrix = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long saved = small_rows + 1;
      const long columns = std::max(64L, op.one_piece ? 1L : count_of_the_chunks(op.R));
      if (op.scan_checkpoints.rows() >= saved && op.scan_checkpoints.cols() >= columns) return;
      double* old = op.scan_checkpoints.data();
      const long old_n = op.scan_checkpoints.rows() * op.scan_checkpoints.cols();
      new (&op.scan_checkpoints) map_of_a_matrix(carve_in_place_of(old, old_n, columns * saved), saved, columns);

}
//// dimensions retained; prepared small values, scan checkpoints and row bindings stay with their operation
inline void size_the_workspace(operation& op,
                               const long small_rows,
                               const long at_least_rows) {

      using map_of_a_vector = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      const long rows = std::max(std::max(op.one_piece ? op.R : chunk_size_of(op.R),
                                         most_rows_of_a_chunk_of_any_length()), at_least_rows);
      if (op.scans || op.connected_closing != nullptr) size_the_checkpoints_of_a_scan(op, small_rows);
      if (small_rows > op.small_capacity) {
            if (small_rows > (std::numeric_limits<long>::max() - 7) / 2 - 7) throw std::bad_alloc();
            const long half = (small_rows + 7) / 8 * 8;
            double* values = carve_in_place_of(nullptr, 0, 2 * half);
            give_back(op.small_values_storage, op.small_capacity);
            give_back(op.small_adjoints_storage, op.small_capacity);
            op.small_values_storage = values;
            op.small_adjoints_storage = values + half;
            op.small_capacity = small_rows;
      }
      if (op.small_values.rows() != small_rows) {
            new (&op.small_values) map_of_a_vector(op.small_values_storage, small_rows);
            new (&op.small_adjoints) map_of_a_vector(op.small_adjoints_storage, small_rows);
      }
      op.workspace_rows = std::max(rows, op.workspace_rows);

}
//// (cut SD1: a closing's one-number operand j given its partial of a chunk: while its driver runs one seed over every
////  chunk of the pass, the partial is summed seed-free into slot j; else seed times it into the node, as before)
inline void give_a_one_number(operation& op,
                              const int j,
                              const double seed,
                              const double partial) {

      if (op.its_one_numbers_wait_for_the_seed) {
            const unsigned int bit = 1u << j;
            if ((op.one_numbers_waiting_for_the_seed & bit) == 0u) {
                  op.seed_free_sums_of_the_one_numbers[j] = partial;
                  op.one_numbers_waiting_for_the_seed |= bit;
            } else {
                  op.seed_free_sums_of_the_one_numbers[j] += partial;
            }
            return;
      }
      op.operands[j].node->adj_ += seed * partial;

}
//// (cut SD1: the closings of a pass run with one seed over every chunk keep their one-number partials seed-free; their
////  slots carved once for the record by the workspace's own carve; the flag cleared on every exit, a thrown one too)
struct one_numbers_wait_for_the_seed_in_this_pass {

      operation* const* closings;
      int count;
      one_numbers_wait_for_the_seed_in_this_pass(operation* const* given,
                                                 const int how_many)
          : closings(given),
            count(how_many) {

            for (int m = 0; m < count; m++) {
                  operation& c = *closings[m];
                  if (c.seed_free_sums_of_the_one_numbers == nullptr) {
                        c.seed_free_sums_of_the_one_numbers = carve_in_place_of(nullptr, 0, max_operands);
                  }
                  c.one_numbers_waiting_for_the_seed = 0u;
                  //// (cut SD1 b: the small operands' room used from its start again)
                  c.small_operands_waiting_for_the_seed = 0u;
                  c.used_of_the_small_operands = 0;
                  c.its_one_numbers_wait_for_the_seed = true;
            }

      }
      ~one_numbers_wait_for_the_seed_in_this_pass() {

            for (int m = 0; m < count; m++) {
                  closings[m]->its_one_numbers_wait_for_the_seed = false;
                  closings[m]->one_numbers_waiting_for_the_seed = 0u;
                  //// (cut SZ1: bit 30, the carried value sums, kept for a value_made_once applied after this scope)
                  closings[m]->small_operands_waiting_for_the_seed &= (1u << 30);
            }

      }

};
//// (cut GLM1 b: the closings of a call whose driver makes their value once after the last chunk take their terms
////  made once out of their chunks; the flag lowered on every exit, a thrown one too)
struct the_value_is_made_once_in_this_call {

      operation* const* closings;
      int count;
      the_value_is_made_once_in_this_call(operation* const* given,
                                          const int how_many)
          : closings(given),
            count(how_many) {

            for (int m = 0; m < count; m++) {
                  closings[m]->its_value_is_made_once = closings[m]->value_made_once_of_the_closing != nullptr;
                  //// (cut SZ1: no carried sums left from an earlier call, and the small room used from its start)
                  closings[m]->small_operands_waiting_for_the_seed &= ~(1u << 30);
                  closings[m]->used_of_the_small_operands = 0;
                  //// (cut PL2: no LOG_ZERO state left from an earlier call)
                  closings[m]->log_zero_of_stocks_call = 0;
            }

      }
      ~the_value_is_made_once_in_this_call() {

            for (int m = 0; m < count; m++) closings[m]->its_value_is_made_once = false;

      }

};
//// (cut SD1 b: the seed times each of the length partials into the small operand's own vars or adjoints, at its
////  stride, as the closings' reverses add them)
inline void add_into_a_small_operand(const operand& o,
                                     const double seed,
                                     const double* const partials,
                                     const long length,
                                     const long stride) {

      if (o.vars != nullptr) {
            for (long k = 0; k < length; k++) o.vars[k * stride].vi_->adj_ += seed * partials[k];
      } else if (o.adjoints != nullptr) {
            for (long k = 0; k < length; k++) o.adjoints[k * stride] += seed * partials[k];
      }

}
//// (cut SD1 b: a closing's small vector operand j given its length partials of a chunk: while its driver runs one
////  seed over every chunk of the pass, summed seed-free in its entry of the record's room (assigned at its first
////  chunk, then +=); else seed times each into the operand, as before)
inline void give_a_small_operand(operation& op,
                                 const int j,
                                 const double seed,
                                 const double* const partials,
                                 const long length,
                                 const long stride) {

      if (!op.its_one_numbers_wait_for_the_seed) {
            add_into_a_small_operand(op.operands[j], seed, partials, length, stride);
            return;
      }
      const unsigned int bit = 1u << j;
      if ((op.small_operands_waiting_for_the_seed & bit) == 0u) {
            const long place = op.used_of_the_small_operands;
            const long needed = place + 2 + length;
            if (needed > op.room_of_the_small_operands) {
                  double* const old = op.seed_free_sums_of_the_small_operands;
                  double* const room = carve_in_place_of(old, op.room_of_the_small_operands, needed);
                  if (room != old && old != nullptr && place > 0) std::copy(old, old + place, room);
                  op.seed_free_sums_of_the_small_operands = room;
                  op.room_of_the_small_operands = needed;
            }
            double* const entry = op.seed_free_sums_of_the_small_operands + place;
            entry[0] = static_cast<double>(length);
            entry[1] = static_cast<double>(stride);
            for (long k = 0; k < length; k++) entry[2 + k] = partials[k];
            op.seed_free_sums_of_the_one_numbers[j] = static_cast<double>(place);
            op.small_operands_waiting_for_the_seed |= bit;
            op.used_of_the_small_operands = needed;
            return;
      }
      double* const sums = op.seed_free_sums_of_the_small_operands
          + static_cast<long>(op.seed_free_sums_of_the_one_numbers[j]) + 2;
      for (long k = 0; k < length; k++) sums[k] += partials[k];

}
//// (cut AOV2: a closing whose small partials go to its own adjoint pointers, not to operands: while its driver runs
////  one seed over every chunk of the pass, the length partials of a chunk are summed seed-free in one entry of the
////  record's small room (bit 31 of the mask, which no operand uses), and the closing's finish adds seed times each
////  sum into its destination once; else seed times each into its destination, as before)
inline void give_the_closings_own_partials(operation& op,
                                           const double seed,
                                           const double* const partials,
                                           const long length,
                                           double* const* const destinations) {

      if (!op.its_one_numbers_wait_for_the_seed) {
            for (long s = 0; s < length; s++) *(destinations[s]) += seed * partials[s];
            return;
      }
      const unsigned int bit = 1u << 31;
      if ((op.small_operands_waiting_for_the_seed & bit) == 0u) {
            const long place = op.used_of_the_small_operands;
            const long needed = place + length;
            if (needed > op.room_of_the_small_operands) {
                  double* const old = op.seed_free_sums_of_the_small_operands;
                  double* const room = carve_in_place_of(old, op.room_of_the_small_operands, needed);
                  if (room != old && old != nullptr && place > 0) std::copy(old, old + place, room);
                  op.seed_free_sums_of_the_small_operands = room;
                  op.room_of_the_small_operands = needed;
            }
            double* const sums = op.seed_free_sums_of_the_small_operands + place;
            for (long s = 0; s < length; s++) sums[s] = partials[s];
            op.place_of_the_closings_own_partials = place;
            op.small_operands_waiting_for_the_seed |= bit;
            op.used_of_the_small_operands = needed;
            return;
      }
      double* const sums = op.seed_free_sums_of_the_small_operands + op.place_of_the_closings_own_partials;
      for (long s = 0; s < length; s++) sums[s] += partials[s];

}
//// (cut SZ1: a closing's value sums of a chunk carried across the pass, stock's S of a vector operand's (S N) /
////  size(x) over all N: one entry of the record's small room under bit 30 (which no operand uses), assigned at the
////  pass's first chunk, then +=; read once by the closing's value_made_once)
template <typename... Sums>
inline void carry_the_sums_of_the_closing(operation& op,
                                          const Sums... sums_of_the_chunk) {

      constexpr long length = static_cast<long>(sizeof...(Sums));
      const unsigned int bit = 1u << 30;
      if ((op.small_operands_waiting_for_the_seed & bit) == 0u) {
            const long place = op.used_of_the_small_operands;
            const long needed = place + length;
            if (needed > op.room_of_the_small_operands) {
                  double* const old = op.seed_free_sums_of_the_small_operands;
                  double* const room = carve_in_place_of(old, op.room_of_the_small_operands, needed);
                  if (room != old && old != nullptr && place > 0) std::copy(old, old + place, room);
                  op.seed_free_sums_of_the_small_operands = room;
                  op.room_of_the_small_operands = needed;
            }
            double* const sums = op.seed_free_sums_of_the_small_operands + place;
            long s = 0;
            ((sums[s++] = static_cast<double>(sums_of_the_chunk)), ...);
            op.place_of_the_closings_carried_sums = place;
            op.small_operands_waiting_for_the_seed |= bit;
            op.used_of_the_small_operands = needed;
            return;
      }
      double* const sums = op.seed_free_sums_of_the_small_operands + op.place_of_the_closings_carried_sums;
      long s = 0;
      ((sums[s++] += static_cast<double>(sums_of_the_chunk)), ...);

}
//// (cut SZ1: the carried sums, or nullptr when no chunk of the pass carried any)
inline const double* carried_sums_of_the_closing(const operation& op) {

      if ((op.small_operands_waiting_for_the_seed & (1u << 30)) == 0u) return nullptr;
      return op.seed_free_sums_of_the_small_operands + op.place_of_the_closings_carried_sums;

}
//// (cut AOV2: the closing's finish, after the last chunk: seed times each of its own sums into its destination)
inline void give_the_closings_own_partials_their_seed(operation& op,
                                                      const double seed,
                                                      const long length,
                                                      double* const* const destinations) {

      if ((op.small_operands_waiting_for_the_seed & (1u << 31)) == 0u) return;
      const double* const sums = op.seed_free_sums_of_the_small_operands + op.place_of_the_closings_own_partials;
      for (long s = 0; s < length; s++) *(destinations[s]) += seed * sums[s];

}
//// (cut SD1: after the last chunk of the pass, stock's adj times S: the seed times each one-number operand's sum,
////  added into its node once; SD1 b: the seed times each small operand's sums into its vars or adjoints once)
inline void give_the_one_numbers_their_seed(operation& c,
                                            const double seed) {

      if (!c.its_one_numbers_wait_for_the_seed) return;
      //// (cut GLM1: a closing's one-number partial made from its seed-free sum over all N, stock's own formula, before
      ////  the seed)
      if (c.finish_of_the_one_numbers != nullptr) c.finish_of_the_one_numbers(c, seed);
      c.its_one_numbers_wait_for_the_seed = false;
      for (int j = 0; j < c.n_operands; j++) {
            if (((c.one_numbers_waiting_for_the_seed >> j) & 1u) != 0u) {
                  c.operands[j].node->adj_ += seed * c.seed_free_sums_of_the_one_numbers[j];
            }
            if (((c.small_operands_waiting_for_the_seed >> j) & 1u) != 0u) {
                  const double* const entry = c.seed_free_sums_of_the_small_operands
                      + static_cast<long>(c.seed_free_sums_of_the_one_numbers[j]);
                  add_into_a_small_operand(c.operands[j],
                                           seed,
                                           entry + 2,
                                           static_cast<long>(entry[0]),
                                           static_cast<long>(entry[1]));
            }
      }
      c.one_numbers_waiting_for_the_seed = 0u;
      //// (cut SZ1: bit 30, the carried value sums, kept for value_made_once, which reads them after this)
      c.small_operands_waiting_for_the_seed &= (1u << 30);

}

inline bool op_needs_gathered(const operation& op,
                              const state_of_the_thread& s_ref,
                              const bool closing_has_gather,
                              const bool has_keepers) {

      if (closing_has_gather || has_keepers) return true;
      if (op.rows != nullptr || op.gathers || op.concatenates || op.keeps_every_row
          || op.multi_sources > 0 || op.source_rows_of != nullptr || op.selects_one_row
          || op.scans || op.folds || op.recurrence >= 0) {
            return true;
      }
      for (int j = 0; j < op.n_operands; j++) {
            const operand& o = op.operands[j];
            switch (o.kind) {
            case one_number:
            case one_var:
            case one_integer:
                  break;
            case held_operation:
            case held_clone: {
                  if (o.positions != nullptr) return true;
                  const operation& held = (o.kind == held_clone)
                      ? s_ref.clones[o.operation] : s_ref.pool[o.operation];
                  if (held.once) return true;
                  break;
            }
            case cut_numbers:
            case cut_numbers_with_adjoints:
            case cut_soa_vars:
            case small_numbers:
            case small_soa_vars:
                  if (o.stride != 1) return true;
                  break;
            default:
                  return true;
            }
      }
      return false;

}
//// distinct slices for the complete live set, retained until its reverse and scan replay finish (an operation run
//// once for all its rows: its own rows only)
inline void bind_the_connected_workspace(operation& op,
                                          const long rows) {

      using map_of_a_matrix = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long cols = op.n_operands > 0 ? op.n_operands : 1;
      const int eff_scratch = std::max(op.scratch_columns,
                                       op.multi_sources > 0 ? (std::max(op.multi_sources, 3) + 1) : 1);
      state_of_the_thread& s_ref = state_of_this_thread();
      const long g_cols = op_needs_gathered(op, s_ref, off_tls_aux().closing_has_gather, !s_ref.keepers.empty())
          ? cols : 0L;
      const int d = s_ref.inside;
      const bool in_d = d >= 1 && d < shared_closing_temps_of_the_thread::max_depths;
      const bool pure = in_d && !op.once && !op.gathers && !op.concatenates && !op.scans
          && !op.folds && !op.selects_one_row && op.recurrence < 0
          && op.connected_closing == nullptr && op.forward_of_the_closing == nullptr
          && op.multi_sources == 0 && op.scratch_columns <= 3;
      blocks_of_the_thread& storage = connected_blocks();
      shared_closing_temps_of_the_thread* const st = in_d
          ? (s_ref.shared_temps != nullptr ? s_ref.shared_temps : &shared_closing_temps())
          : nullptr;
      const bool with_adj = st != nullptr ? st->with_adjoints[d] : true;
      const std::uint64_t cur_gen = (pure && st != nullptr) ? st->gen[d] : 0ULL;
      if (op.bound_block == storage.current && op.bound_used == storage.used
          && op.bound_rows == rows && op.bound_cols == g_cols
          && op.bound_scratch_columns == eff_scratch && op.bound_gathers == op.gathers
          && op.bound_concatenates == op.concatenates && op.bound_multi_sources == op.multi_sources
          && op.bound_pure == pure
          && (!pure || (op.bound_temp_gen == cur_gen && op.bound_with_adjoints == with_adj))) {
            storage.current = op.bound_end_block;
            storage.used = op.bound_end_used;
            return;
      }
      bool share_scratch = false;
      bool share_gathered = false;
      const bool skip_adjoints = pure && !with_adj;
      double* shared_ptr = nullptr;
      if (pure) {
            const bool want_gath = g_cols > 0 && (!with_adj || !reverse_reads_the_values_of_its_operands(op));
            const long need = rows * ((want_gath ? g_cols : 0L) + eff_scratch);
            shared_ptr = acquire_shared_closing_temp(d, need);
            if (shared_ptr != nullptr) {
                  share_scratch = true;
                  share_gathered = want_gath;
            }
      }
      op.bound_block = storage.current;
      op.bound_used = storage.used;
      op.bound_with_adjoints = with_adj;
      op.bound_pure = pure;
      op.bound_temp_gen = (pure && st != nullptr) ? st->gen[d] : 0ULL;
      new (&op.values) map_of_a_matrix(carve_from(connected_blocks(), rows), rows, 1);
      double* const a_ptr = skip_adjoints ? nullptr : carve_from(connected_blocks(), rows);
      new (&op.adjoints) map_of_a_matrix(a_ptr, rows, 1);
      op.own_adjoints = op.adjoints.data();
      op.adjoints_lent_by = nullptr;
      op.own_values = op.values.data();
      op.values_lent_by = nullptr;
      double* const g_ptr = g_cols == 0 ? nullptr
          : (share_gathered ? shared_ptr : carve_from(connected_blocks(), rows * g_cols));
      double* const s_ptr = share_scratch
          ? (shared_ptr + (share_gathered ? rows * g_cols : 0L))
          : carve_from(connected_blocks(), rows * eff_scratch);
      new (&op.gathered) map_of_a_matrix(g_ptr, g_cols > 0 ? rows : 0, g_cols);
      new (&op.scratch) map_of_a_matrix(s_ptr, rows, eff_scratch);
      op.rows_of_the_source = op.gathers
          ? reinterpret_cast<long*>(carve_from(connected_blocks(), rows)) : nullptr;
      op.rows_of_the_second_source = op.concatenates
          ? reinterpret_cast<long*>(carve_from(connected_blocks(), rows)) : nullptr;
      op.list_of_the_source = op.rows_of_the_source;
      op.list_of_the_second_source = op.rows_of_the_second_source;
      for (int m = 0; m < op.multi_sources; m++) {
            op.multi_lists[m] = reinterpret_cast<long*>(carve_from(connected_blocks(), rows));
            op.multi_rows[m] = op.multi_lists[m];
      }
      op.bound_end_block = storage.current;
      op.bound_end_used = storage.used;
      op.bound_rows = rows;
      op.bound_cols = g_cols;
      op.bound_scratch_columns = eff_scratch;
      op.bound_gathers = op.gathers;
      op.bound_concatenates = op.concatenates;
      op.bound_multi_sources = op.multi_sources;

}

struct connected_workspace_scope {

      const int depth = state_of_this_thread().inside;
      const bool prev_with_adj = (depth >= 1 && depth < shared_closing_temps_of_the_thread::max_depths)
          ? shared_closing_temps().with_adjoints[depth] : false;
      const int current = connected_blocks().current;
      const long used = connected_blocks().used;
      ~connected_workspace_scope() {

            if (depth >= 1 && depth < shared_closing_temps_of_the_thread::max_depths
                && state_of_this_thread().shared_temps != nullptr) {
                  shared_closing_temps_of_the_thread& st = *state_of_this_thread().shared_temps;
                  st.with_adjoints[depth] = prev_with_adj;
                  if (st.has_retired[depth]) {
                        for (double* p : st.retired[depth]) ::nico::made_once_per_chain::release(p);
                        st.retired[depth].clear();
                        st.has_retired[depth] = false;
                  }
            }
            connected_blocks().current = current;
            connected_blocks().used = used;

      }

};

////

