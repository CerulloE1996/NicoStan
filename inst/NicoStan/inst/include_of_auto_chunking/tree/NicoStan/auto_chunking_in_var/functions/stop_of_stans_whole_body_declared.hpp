#pragma once
//// The stop of Stan's own whole body (B03/G04, no unchunked fallback): a function whose fixed-width route was removed
//// (25 Nov) and whose call no chunked route took never runs Stan's own body on more than min(50, chunk_size) elements
//// whilst an evaluation runs outside a chunk; the run stops, naming the call, through the engine's never_run_unchunked,
//// with the same test as the engine's b03_reject_unchunked_call_if_cut (operations_piece_12.hpp). Included before
//// Stan's own includes (no Stan header read): the engine's functions are only declared here, as
//// storage_of_a_vector_of_var.hpp declares them, and defined in operations_piece_00.hpp.
#include <type_traits>
#include <utility>

namespace nico {
namespace auto_chunking {

inline bool chunking_is_on();
inline bool evaluation_runs();
inline bool inside_a_chunk();
inline bool bigger_than_min_of_50_and_chunk_size(const long elements);
[[noreturn]] inline void never_run_unchunked(const char* call_name, const long elements);

}  // namespace auto_chunking

namespace chunked_functions {

inline void stop_if_stans_whole_body_would_run(const char* name_of_the_call,
                                               const long elements) {

      namespace ac = ::nico::auto_chunking;
      //// (the size first: the same tests, all reads, in another order, and bigger_than_min_of_50_and_chunk_size
      ////  holds chunking_is_on; so a single number returns after one size test)
      if (!ac::bigger_than_min_of_50_and_chunk_size(elements)) return;
      if (!ac::evaluation_runs() || ac::inside_a_chunk()) return;
      ac::never_run_unchunked(name_of_the_call, elements);

}

//// (the elements of an operand: its size, or 1 for a number or a var of one value)
template <typename T, typename = void>
struct operand_has_a_size : std::false_type {};
template <typename T>
struct operand_has_a_size<T, std::void_t<decltype(std::declval<const T&>().size())>> : std::true_type {};
//// (cut EO1: a range whose elements have a size of their own, e.g. a std::vector of Eigen vectors, counts the total
////  of its elements' counts, never its outer size alone)
template <typename T, typename Void>
struct operand_is_a_range_of_sized_elements_given : std::false_type {};
template <typename T>
struct operand_is_a_range_of_sized_elements_given<T, std::void_t<decltype(*std::declval<const T&>().begin())>>
    : operand_has_a_size<std::decay_t<decltype(*std::declval<const T&>().begin())>> {};
template <typename T>
struct operand_is_a_range_of_sized_elements : operand_is_a_range_of_sized_elements_given<T, void> {};
template <typename T>
inline long elements_of_an_operand(const T& x) {

      if constexpr (operand_is_a_range_of_sized_elements<T>::value) {
            long total = 0;
            for (const auto& e : x) total += elements_of_an_operand(e);
            return total;
      } else if constexpr (operand_has_a_size<T>::value) {
            return static_cast<long>(x.size());
      } else {
            return 1;
      }

}

}  // namespace chunked_functions
}  // namespace nico
