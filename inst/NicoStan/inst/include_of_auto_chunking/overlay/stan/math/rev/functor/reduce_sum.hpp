#ifndef STAN_MATH_REV_FUNCTOR_REDUCE_SUM_HPP
#define STAN_MATH_REV_FUNCTOR_REDUCE_SUM_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor.hpp>
#include <stan/math/rev/core.hpp>

#include <tbb/task_arena.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>

#include <tuple>
#include <memory>
#include <utility>
#include <vector>

// NicoStan patch of stan/math/rev/functor/reduce_sum.hpp, "lean slicing" (applied by
// R_fn_bridge_memory_patch_reduce_sum_lean_slicing to NicoStan's private BridgeStan runtime when
// options(NicoStan.reduce_sum_lean_slicing = TRUE); never to a user's own Stan): reduce_sum's own bookkeeping of
// the sliced terms is done inside the chunks, in N_chunks blocks, instead of in passes over all N terms on the
// main thread. For every sliced term Stan's reduce_sum (1) writes a pointer to its node into a list on the main
// tape, (2) zero-fills its partial, both in passes over all N terms before the chunks, and (3) after the chunks
// adds the adjoints through the pointer list. Here:
//   (1) each chunk writes the pointers of its own terms into the list, from the same terms it is copying onto its
//       own tape (so they are already in cache), in place of the pass over all N on the main thread;
//   (2) each chunk zeroes its own partials just before it accumulates them (each term belongs to exactly one
//       chunk), so the separate zero-fill pass over all of them is gone;
//   (3) the adjoints are added by Stan's own precomputed_gradients_vari, through the same pointer list in the
//       same order, so the gradient is identical.
// General: any sliced argument (arrays of scalars, of vectors or row_vectors, of arrays; data or parameters) and
// any shared arguments. The same runtime for every math backend (Stan math, AVX2, AVX-512).
#include <algorithm>






















// NicoStan patch of stan/math/rev/functor/reduce_sum.hpp, "the nuisance block owned by NicoStan" (applied by
// R_fn_bridge_memory_patch_reduce_sum_nuisance_block to NicoStan's private BridgeStan runtime when
// options(NicoStan.reduce_sum_nuisance_block = TRUE), on top of the lean slicing; never to a user's own Stan).
// A model written in this form declares only its main parameters in its parameters block; its N-sized nuisance
// block (one or more latent values per unit, e.g. the latent path of a state-space model) is NicoStan's, and the
// model reads its values with nicostan_nuisance_values(first, last, type) inside the chunks of a reduce_sum. So:
//   - no node of the main tape, no copy in the model and no entry of reduce_sum's lists is made for the nuisance
//     values: each chunk makes nodes of its own values on its own tape, from NicoStan's array of values;
//   - after the chunk's own gradient, the adjoints of its own values are added straight into NicoStan's array of
//     the nuisance gradient (each unit belongs to exactly one chunk); the adjoints of values a chunk read from
//     other units (e.g. the previous unit of a recursion), and of values read on the main tape, are added after
//     all the chunks;
//   - the sum returned by reduce_sum must be added to the target as it is (its adjoint is then exactly 1): any
//     other use stops the gradient with an error, since the chunks' adjoints were added with a factor of 1.
// The gradient is the same as that of the model with the nuisance block declared as parameters, up to the
// order of the additions of the few values read outside their own chunk.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace stan {
namespace math {
namespace internal {

//// the (value, node) of every value read on the main tape, kept as runs: one entry for each run of values
//// read one after another whose nodes were made at addresses one node apart (as nodes made one after another
//// are), never one entry per value; iterated as the (value, node) of every value, in the order they were read.
//// Nodes of the model's own tape are marked shared: a repeated read of their value returns the same node.
//// Values read out of order (more runs than number_of_runs_before_the_node_of_every_value): from then on one
//// (value, node) pair per value, as before the runs, iterated after the runs
class nicostan_nodes_on_the_main_tape_t {
 public:
  //// (the address of a run's node k: the address of its first node plus k node sizes, in integers; a run grows
  ////  only when the new node's own address is that address)
  static_assert(std::is_same<vari, vari_value<double>>::value, "the nodes of the values are vari_value<double>");
  static constexpr std::uintptr_t node_stride = sizeof(vari_value<double>);

  struct run_t {
    std::uintptr_t first_address;
    int first_value;
    int n;
    bool shared;
  };

  //// (indices into the runs and the pairs, the runs first)
  class iterator {
    const nicostan_nodes_on_the_main_tape_t* nodes_;
    std::size_t number_of_runs_;
    std::size_t run_;
    int offset_;
    std::size_t pair_;

   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = std::pair<int, vari*>;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = value_type;
    iterator(const nicostan_nodes_on_the_main_tape_t* nodes, std::size_t run, int offset, std::size_t pair)
        : nodes_(nodes), number_of_runs_(nodes->runs_.size()), run_(run), offset_(offset), pair_(pair) {}
    value_type operator*() const {
      if (run_ < number_of_runs_) {
        const run_t& run = nodes_->runs_[run_];
        return value_type(run.first_value + offset_,
                          reinterpret_cast<vari*>(run.first_address +
                                                  static_cast<std::uintptr_t>(offset_) * node_stride));
      }
      return nodes_->pairs_[pair_];
    }
    iterator& operator++() {
      if (run_ < number_of_runs_) {
        if (++offset_ == nodes_->runs_[run_].n) {
          ++run_;
          offset_ = 0;
        }
      } else {
        ++pair_;
      }
      return *this;
    }
    bool operator==(const iterator& other) const {
      return run_ == other.run_ && offset_ == other.offset_ && pair_ == other.pair_;
    }
    bool operator!=(const iterator& other) const { return !(*this == other); }
  };

  iterator begin() const { return iterator(this, 0, 0, 0); }
  iterator end() const { return iterator(this, runs_.size(), 0, pairs_.size()); }
  bool empty() const { return runs_.empty() && pairs_.empty(); }
  std::size_t number_of_runs() const { return runs_.size(); }
  std::size_t number_of_pairs() const { return pairs_.size(); }

  //// above this many runs the values are read out of order: from then on one (value, node) pair per value, and
  //// a node pointer per value (nicostan_nuisance_block_t::nodes_by_value_on_the_main_tape), as before the runs
  static constexpr std::size_t number_of_runs_before_the_node_of_every_value = 32;
  bool values_read_out_of_order() const { return values_read_out_of_order_; }
  //// (the node pointers are written chunk by chunk)
  static constexpr int values_per_chunk_of_the_node_of_every_value = 512;
  //// the node of every shared value of the runs at its value, nullptr for the others
  void fill_the_node_of_every_value(std::vector<vari*>& node_of_every_value, int size) const {
    const int chunk = values_per_chunk_of_the_node_of_every_value;
    node_of_every_value.clear();
    node_of_every_value.reserve(size);
    for (int first = 0; first < size; first += chunk) {
      node_of_every_value.insert(node_of_every_value.end(), std::min(chunk, size - first), nullptr);
    }
    for (const run_t& run : runs_) {
      if (!run.shared) continue;
      for (int first = 0; first < run.n; first += chunk) {
        const int length = std::min(chunk, run.n - first);
        const std::size_t first_index = static_cast<std::size_t>(run.first_value) + first;
        const std::uintptr_t first_address = run.first_address + static_cast<std::uintptr_t>(first) * node_stride;
        for (int k = 0; k < length; ++k) {
          node_of_every_value[first_index + k] =
                reinterpret_cast<vari*>(first_address + static_cast<std::uintptr_t>(k) * node_stride);
        }
      }
    }
  }

  //// a node of a nested tape: listed, never shared
  void emplace_back(int value, vari* node) { add(value, node, false); }
  //// a node of the model's own tape: listed and shared
  void emplace_back_shared(int value, vari* node) { add(value, node, true); }

  //// the shared node of a value in the runs, or nullptr (the run of the last value found, then the next run,
  //// first: a repeated read goes through the values in the same order)
  vari* shared_node_of_value(int value) {
    if (value < first_shared_value_ || value >= end_of_the_shared_values_) return nullptr;
    const std::size_t n_runs = runs_.size();
    for (std::size_t k = run_of_the_last_value_found_; k < n_runs && k < run_of_the_last_value_found_ + 2;
         ++k) {
      const run_t& run = runs_[k];
      if (run.shared && value >= run.first_value && value < run.first_value + run.n) {
        run_of_the_last_value_found_ = k;
        return node_of_run(run, value);
      }
    }
    for (std::size_t k = 0; k < n_runs; ++k) {
      const run_t& run = runs_[k];
      if (run.shared && value >= run.first_value && value < run.first_value + run.n) {
        run_of_the_last_value_found_ = k;
        return node_of_run(run, value);
      }
    }
    return nullptr;
  }

  void clear() {
    runs_.clear();
    pairs_.clear();
    values_read_out_of_order_ = false;
    run_of_the_last_value_found_ = 0;
    first_shared_value_ = std::numeric_limits<int>::max();
    end_of_the_shared_values_ = 0;
  }

 private:
  std::vector<run_t> runs_;
  std::vector<std::pair<int, vari*>> pairs_;
  bool values_read_out_of_order_ = false;
  std::size_t run_of_the_last_value_found_ = 0;
  int first_shared_value_ = std::numeric_limits<int>::max();
  int end_of_the_shared_values_ = 0;

  static vari* node_of_run(const run_t& run, int value) {
    return reinterpret_cast<vari*>(run.first_address +
                                   static_cast<std::uintptr_t>(value - run.first_value) * node_stride);
  }

  void add(int value, vari* node, bool shared) {
    if (values_read_out_of_order_) {
      pairs_.emplace_back(value, node);
      return;
    }
    if (shared) {
      if (value < first_shared_value_) first_shared_value_ = value;
      if (value + 1 > end_of_the_shared_values_) end_of_the_shared_values_ = value + 1;
    }
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(node);
    if (!runs_.empty()) {
      run_t& last = runs_.back();
      if (last.shared == shared && value == last.first_value + last.n &&
          address == last.first_address + static_cast<std::uintptr_t>(last.n) * node_stride) {
        ++last.n;
        return;
      }
    }
    runs_.push_back(run_t{address, value, 1, shared});
    if (runs_.size() > number_of_runs_before_the_node_of_every_value) values_read_out_of_order_ = true;
  }
};

struct nicostan_nuisance_block_t {
  const double* values = nullptr;   // NicoStan's array of the nuisance values (0-based)
  double* gradient = nullptr;       // NicoStan's array of their gradient, zeroed before the gradient call
  int size = 0;
  // std::vector<std::pair<int, vari*>> nodes_on_the_main_tape;   // (unit, node) of values read on the main tape
  nicostan_nodes_on_the_main_tape_t nodes_on_the_main_tape;        // (unit, node) of values read on the main tape
  std::vector<std::pair<int, double>> adjoints_from_other_chunks;  // (unit, adjoint) of values read by the chunk
  std::mutex mutex_of_the_adjoints_from_other_chunks;              //  of another unit
  std::atomic<bool> read_inside_a_reduce_sum{false};
  //// Repeated main-tape reads share one leaf per nuisance value within this gradient only.
  //// No storage is allocated for a model which reads its nuisance values only inside chunks.
  //// (filled only once the values are read out of order, i.e. in more runs than
  ////  nicostan_nodes_on_the_main_tape_t::number_of_runs_before_the_node_of_every_value; until then the shared
  ////  runs of nodes_on_the_main_tape find a value's node; cleared by BridgeStan's gradient)
  std::vector<vari*> nodes_by_value_on_the_main_tape;
  const ChainableStack::AutodiffStackStorage* identity_of_the_main_tape = nullptr;
  std::size_t nested_depth_of_the_main_tape = std::numeric_limits<std::size_t>::max();
};
//// (set by NicoStan's gradient call for its duration, on the chain's thread; set for each chunk on the thread
////  that runs it)
inline thread_local nicostan_nuisance_block_t* nicostan_nuisance_block = nullptr;
//// (the nuisance values used when the model is evaluated outside NicoStan's gradient call, e.g. through
////  BridgeStan's own interface: set by nicostan_set_the_nuisance_values_used_outside_NicoStan_R; their gradient
////  is not kept)
inline std::vector<double> nicostan_nuisance_values_used_outside_NicoStan;

//// ---- Numeric nuisance derivatives of one reduce_sum call:
////
inline thread_local std::vector<std::pair<int, double>>* nicostan_nuisance_derivatives_of_the_chunk = nullptr;

struct nicostan_scope_of_the_nuisance_derivative_collection {
  std::vector<std::pair<int, double>>* previous_collection;

  explicit nicostan_scope_of_the_nuisance_derivative_collection(
        std::vector<std::pair<int, double>>& derivatives)
      : previous_collection(nicostan_nuisance_derivatives_of_the_chunk) {
    nicostan_nuisance_derivatives_of_the_chunk = &derivatives;
  }

  ~nicostan_scope_of_the_nuisance_derivative_collection() {
    nicostan_nuisance_derivatives_of_the_chunk = previous_collection;
  }
};

struct nicostan_chunk_of_the_nuisance_block_t {
  bool active = false;
  const ChainableStack::AutodiffStackStorage* identity_of_the_tape = nullptr;
  std::size_t nested_depth_of_the_tape = std::numeric_limits<std::size_t>::max();
  int first = 0;   // the chunk's own terms (0-based, inclusive): the terms of reduce_sum's sliced argument
  int last = -1;
  //// (value, node on the chunk's own tape) of every value it read: the values of its own terms (each term
  ////  belongs to exactly one chunk, so only this chunk adds into their gradient), and the values of other terms
  ////  (e.g. the previous term of a recursion), whose adjoints are added after all the chunks; the readers
  ////  decide which is which, from the term of each value
  std::vector<std::pair<int, vari*>> nodes;
  std::vector<std::pair<int, vari*>> nodes_of_the_values_of_other_terms;
};
inline thread_local nicostan_chunk_of_the_nuisance_block_t nicostan_chunk_of_the_nuisance_block;

//// for the duration of one chunk: the caller's nuisance block and the chunk's own units
struct nicostan_scope_of_a_chunk_of_the_nuisance_block {
  nicostan_nuisance_block_t* previous_block;
  nicostan_chunk_of_the_nuisance_block_t previous_chunk;
  nicostan_scope_of_a_chunk_of_the_nuisance_block(nicostan_nuisance_block_t* block, int first, int last)
      : previous_block(nicostan_nuisance_block),
        previous_chunk(std::move(nicostan_chunk_of_the_nuisance_block)) {
    nicostan_nuisance_block = block;
    nicostan_chunk_of_the_nuisance_block = nicostan_chunk_of_the_nuisance_block_t();
    nicostan_chunk_of_the_nuisance_block.active = (block != nullptr);
    nicostan_chunk_of_the_nuisance_block.identity_of_the_tape = ChainableStack::instance_;
    nicostan_chunk_of_the_nuisance_block.nested_depth_of_the_tape =
        ChainableStack::instance_->nested_var_stack_sizes_.size();
    nicostan_chunk_of_the_nuisance_block.first = first;
    nicostan_chunk_of_the_nuisance_block.last = last;
  }
  ~nicostan_scope_of_a_chunk_of_the_nuisance_block() {
    nicostan_nuisance_block = previous_block;
    nicostan_chunk_of_the_nuisance_block = std::move(previous_chunk);
  }
};

//// after the chunk's own gradient (its nodes still hold their adjoints): the adjoints of the values of its own
//// terms into the nuisance gradient, those of the values of other terms kept for after all the chunks
inline void nicostan_add_the_adjoints_of_the_chunk_of_the_nuisance_block() {
  nicostan_chunk_of_the_nuisance_block_t& chunk = nicostan_chunk_of_the_nuisance_block;
  nicostan_nuisance_block_t* block = nicostan_nuisance_block;
  if (!chunk.active || block == nullptr) return;
  if (chunk.nodes.empty() && chunk.nodes_of_the_values_of_other_terms.empty()) return;
  if (nicostan_nuisance_derivatives_of_the_chunk != nullptr) {
    auto& derivatives = *nicostan_nuisance_derivatives_of_the_chunk;
    for (const auto& value_and_node : chunk.nodes) {
      derivatives.emplace_back(value_and_node.first, value_and_node.second->adj_);
    }
    for (const auto& value_and_node : chunk.nodes_of_the_values_of_other_terms) {
      derivatives.emplace_back(value_and_node.first, value_and_node.second->adj_);
    }
    chunk.nodes.clear();
    chunk.nodes_of_the_values_of_other_terms.clear();
    return;
  }
  for (const auto& value_and_node : chunk.nodes) {
    block->gradient[value_and_node.first] += value_and_node.second->adj_;
  }
  chunk.nodes.clear();
  block->read_inside_a_reduce_sum.store(true, std::memory_order_relaxed);
  if (chunk.nodes_of_the_values_of_other_terms.empty()) return;
  std::vector<std::pair<int, double>> other_values;
  other_values.reserve(chunk.nodes_of_the_values_of_other_terms.size());
  for (const auto& value_and_node : chunk.nodes_of_the_values_of_other_terms) {
    other_values.emplace_back(value_and_node.first, value_and_node.second->adj_);
  }
  chunk.nodes_of_the_values_of_other_terms.clear();
  std::lock_guard<std::mutex> lock(block->mutex_of_the_adjoints_from_other_chunks);
  block->adjoints_from_other_chunks.insert(block->adjoints_from_other_chunks.end(), other_values.begin(),
                                           other_values.end());
}

//// the derivatives of the nuisance values read by the chunks of one reduce_sum call: one list per chunk, each
//// of the size of its chunk, moved (never copied) from the chunks to the node of the sum; freed with the tape
struct nicostan_nuisance_derivatives_of_the_chunks_t : public chainable_alloc {
  std::vector<std::vector<std::pair<int, double>>> of_each_chunk;

  explicit nicostan_nuisance_derivatives_of_the_chunks_t(
        std::vector<std::vector<std::pair<int, double>>>&& derivatives_of_each_chunk)
      : of_each_chunk(std::move(derivatives_of_each_chunk)) {

  }
};

//// reduce_sum's node of the sum: the derivatives of the nuisance values, chunk by chunk, times the actual
//// multiplier in the reverse pass; nested calls add to the outer collection
class nicostan_precomputed_gradients_vari_of_the_nuisance_block : public precomputed_gradients_vari {
  nicostan_nuisance_block_t* block_;
  nicostan_nuisance_derivatives_of_the_chunks_t* derivatives_of_the_chunks_;

 public:
  nicostan_precomputed_gradients_vari_of_the_nuisance_block(
        double val, std::size_t size, vari** varis, double* gradients, nicostan_nuisance_block_t* block,
        std::vector<std::vector<std::pair<int, double>>>&& derivatives_of_each_chunk)
      : precomputed_gradients_vari(val, size, varis, gradients), block_(block),
        derivatives_of_the_chunks_(nullptr) {

    if (derivatives_of_each_chunk.empty()) return;
    derivatives_of_the_chunks_ = new nicostan_nuisance_derivatives_of_the_chunks_t(
        std::move(derivatives_of_each_chunk));

  }

  void chain() {

    if (adj_ == 0.0) return;
    precomputed_gradients_vari::chain();
    if (derivatives_of_the_chunks_ == nullptr) return;
    for (const auto& derivatives_of_the_chunk : derivatives_of_the_chunks_->of_each_chunk) {
      for (const auto& unit_and_derivative : derivatives_of_the_chunk) {
        const double derivative = adj_ == 1.0 ? unit_and_derivative.second : adj_ * unit_and_derivative.second;
        if (nicostan_nuisance_derivatives_of_the_chunk != nullptr) {
          nicostan_nuisance_derivatives_of_the_chunk->emplace_back(unit_and_derivative.first, derivative);
        } else if (block_ != nullptr) {
          block_->gradient[unit_and_derivative.first] += derivative;
        }
      }
    }

  }
};

}  // namespace internal
}  // namespace math
}  // namespace stan






















namespace stan {
namespace math {
namespace internal {

/**
 * Var specialization of reduce_sum_impl
 *
 * @tparam ReduceFunction Type of reducer function
 * @tparam ReturnType Must be var
 * @tparam Vec Type of sliced argument
 * @tparam Args Types of shared arguments
 */
template <typename ReduceFunction, typename ReturnType, typename Vec,
          typename... Args>
struct reduce_sum_impl<ReduceFunction, require_var_t<ReturnType>, ReturnType,
                       Vec, Args...> {
  struct scoped_args_tuple {
    ScopedChainableStack stack_;
    using args_tuple_t
        = std::tuple<decltype(deep_copy_vars(std::declval<Args>()))...>;
    std::unique_ptr<args_tuple_t> args_tuple_holder_;

    scoped_args_tuple() : stack_(), args_tuple_holder_(nullptr) {}
  };

  /**
   * This struct is used by the TBB to accumulate partial
   *  sums over consecutive ranges of the input. To distribute the workload,
   *  the TBB can split larger partial sums into smaller ones in which
   *  case the splitting copy constructor is used. It is designed to
   *  meet the Imperative form requirements of `tbb::parallel_reduce`.
   *
   * @note see link [here](https://tinyurl.com/vp7xw2t) for requirements.
   */
  struct recursive_reducer {
    const size_t num_vars_per_term_;
    const size_t num_vars_shared_terms_;  // Number of vars in shared arguments
    double* sliced_partials_;  // Points to adjoints of the partial calculations
    Vec vmapped_;
    std::stringstream msgs_;
    std::tuple<Args...> args_tuple_;
    scoped_args_tuple local_args_tuple_scope_;
    double sum_{0.0};
    vari** nicostan_sliced_varis_{nullptr};  // (NicoStan: each chunk writes its own terms' nodes here)
    nicostan_nuisance_block_t* nicostan_nuisance_block_of_the_caller_{nicostan_nuisance_block};
    std::vector<std::vector<std::pair<int, double>>> nicostan_nuisance_derivatives_of_each_chunk_;
    Eigen::Matrix<double, -1, 1> args_adjoints_{0};

    template <typename VecT, typename... ArgsT>
    recursive_reducer(size_t num_vars_per_term, size_t num_vars_shared_terms,
                      double* sliced_partials, VecT&& vmapped, ArgsT&&... args)
        : num_vars_per_term_(num_vars_per_term),
          num_vars_shared_terms_(num_vars_shared_terms),
          sliced_partials_(sliced_partials),
          vmapped_(std::forward<VecT>(vmapped)),
          args_tuple_(std::forward<ArgsT>(args)...) {}

    /*
     * This is the copy operator as required for tbb::parallel_reduce
     *   Imperative form. This requires sum_ and arg_adjoints_ be reset
     *   to zero since the newly created reducer is used to accumulate
     *   an independent partial sum.
     */
    recursive_reducer(recursive_reducer& other, tbb::split)
        : num_vars_per_term_(other.num_vars_per_term_),
          num_vars_shared_terms_(other.num_vars_shared_terms_),
          sliced_partials_(other.sliced_partials_),
          vmapped_(other.vmapped_),
          args_tuple_(other.args_tuple_) {
      nicostan_sliced_varis_ = other.nicostan_sliced_varis_;
      nicostan_nuisance_block_of_the_caller_ = other.nicostan_nuisance_block_of_the_caller_;
    }

    /**
     * Compute, using nested autodiff, the value and Jacobian of
     *  `ReduceFunction` called over the range defined by r and accumulate those
     *  in member variable sum_ (for the value) and args_adjoints_ (for the
     *  Jacobian). The nested autodiff uses deep copies of the involved operands
     *  ensuring that no side effects are implied to the adjoints of the input
     *  operands which reside potentially on a autodiff tape stored in a
     *  different thread other than the current thread of execution. This
     * function may be called multiple times per object instantiation (so the
     * sum_ and args_adjoints_ must be accumulated, not just assigned).
     *
     * @param r Range over which to compute reduce_sum
     */
    inline void operator()(const tbb::blocked_range<size_t>& r) {
      if (r.empty()) {
        return;
      }

      if (args_adjoints_.size() == 0) {
        args_adjoints_ = Eigen::Matrix<double, -1, 1>::Zero(num_vars_shared_terms_);
      }

      // Obtain reference to a local copy of all shared arguments that do
      // not point
      //   back to main autodiff stack

      if (!local_args_tuple_scope_.args_tuple_holder_) {
        // shared arguments need to be copied to reducer-specific
        // scope. In this case no need for zeroing adjoints, since the
        // fresh copy has all adjoints set to zero.
        local_args_tuple_scope_.stack_.execute([&]() {
          math::apply(
              [&](auto&&... args) {
                local_args_tuple_scope_.args_tuple_holder_ = std::make_unique<
                    typename scoped_args_tuple::args_tuple_t>(
                    deep_copy_vars(args)...);
              },
              args_tuple_);
        });
      } else {
        // set adjoints of shared arguments to zero
        local_args_tuple_scope_.stack_.execute([] { set_zero_all_adjoints(); });
      }

      auto& args_tuple_local = *(local_args_tuple_scope_.args_tuple_holder_);

      // Initialize nested autodiff stack
      const nested_rev_autodiff begin_nest;
      nicostan_scope_of_a_chunk_of_the_nuisance_block nicostan_scope(
          nicostan_nuisance_block_of_the_caller_, static_cast<int>(r.begin()),
          static_cast<int>(r.end()) - 1);
      nicostan_nuisance_derivatives_of_each_chunk_.emplace_back();
      nicostan_scope_of_the_nuisance_derivative_collection nicostan_derivative_scope(
          nicostan_nuisance_derivatives_of_each_chunk_.back());

      // Create nested autodiff copies of sliced argument that do not point
      //   back to main autodiff stack
      std::decay_t<Vec> local_sub_slice;
      local_sub_slice.reserve(r.size());
      vari** nicostan_next_vari = nicostan_sliced_varis_ + r.begin() * num_vars_per_term_;
      for (size_t i = r.begin(); i < r.end(); ++i) {
        nicostan_next_vari = save_varis(nicostan_next_vari, vmapped_[i]);
        local_sub_slice.emplace_back(deep_copy_vars(vmapped_[i]));
      }

      // Perform calculation
      var sub_sum_v = math::apply(
          [&](auto&&... args) {
            return ReduceFunction()(local_sub_slice, r.begin(), r.end() - 1,
                                    &msgs_, args...);
          },
          args_tuple_local);

      // Compute Jacobian
      sub_sum_v.grad();
      nicostan_add_the_adjoints_of_the_chunk_of_the_nuisance_block();

      // Accumulate value of reduce_sum
      sum_ += sub_sum_v.val();

      // Accumulate adjoints of sliced_arguments
      std::fill(sliced_partials_ + r.begin() * num_vars_per_term_,
                sliced_partials_ + r.end() * num_vars_per_term_, 0.0);
      accumulate_adjoints(sliced_partials_ + r.begin() * num_vars_per_term_,
                          std::move(local_sub_slice));

      // Accumulate adjoints of shared_arguments
      math::apply(
          [&](auto&&... args) {
            accumulate_adjoints(args_adjoints_.data(), args...);
          },
          args_tuple_local);
    }

    /**
     * Join reducers. Accumuluate the value (sum_) and Jacobian (arg_adoints_)
     *   of the other reducer.
     *
     * @param rhs Another partial sum
     */
    inline void join(const recursive_reducer& rhs) {
      sum_ += rhs.sum_;
      for (auto& derivatives_of_a_chunk : const_cast<recursive_reducer&>(rhs)
                                              .nicostan_nuisance_derivatives_of_each_chunk_) {
        nicostan_nuisance_derivatives_of_each_chunk_.emplace_back(
            std::move(derivatives_of_a_chunk));
      }
      if (args_adjoints_.size() != 0 && rhs.args_adjoints_.size() != 0) {
        args_adjoints_ += rhs.args_adjoints_;
      } else if (args_adjoints_.size() == 0 && rhs.args_adjoints_.size() != 0) {
        args_adjoints_ = rhs.args_adjoints_;
      }
      msgs_ << rhs.msgs_.str();
    }
  };

  /**
   * Call an instance of the function `ReduceFunction` on every element
   *   of an input sequence and sum these terms.
   *
   * This specialization is parallelized using tbb and works for reverse
   *   mode autodiff.
   *
   * ReduceFunction must define an operator() with the same signature as:
   *   var f(Vec&& vmapped_subset, int start, int end, std::ostream* msgs,
   * Args&&... args)
   *
   * `ReduceFunction` must be default constructible without any arguments
   *
   * Each call to `ReduceFunction` is responsible for computing the
   *   start through end (inclusive) terms of the overall sum. All args are
   * passed from this function through to the `ReduceFunction` instances.
   *   However, only the start through end (inclusive) elements of the vmapped
   * argument are passed to the `ReduceFunction` instances (as the
   * `vmapped_subset` argument).
   *
   * This function distributes computation of the desired sum and the Jacobian
   * of that sum over multiple threads by coordinating calls to `ReduceFunction`
   * instances. Results are stored as precomputed varis in the autodiff tree.
   *
   * If auto partitioning is true, break work into pieces automatically,
   *  taking chunk_size as a recommended work size. The partitioning is
   *  not deterministic nor is the order guaranteed in which partial
   *  sums are accumulated. Due to floating point imprecisions this will likely
   *  lead to slight differences in the accumulated results between
   *  multiple runs. If false, break work deterministically into pieces smaller
   *  than or equal to chunk_size and accumulate all the partial sums
   *  in the same order. This still may not achieve bitwise reproducibility.
   *
   * @param vmapped Vector containing one element per term of sum
   * @param auto_partitioning Work partitioning style
   * @param chunk_size Suggested chunk_size for tbb
   * @param[in, out] msgs The print stream for warning messages
   * @param args Shared arguments used in every sum term
   * @return Summation of all terms
   */
  inline var operator()(Vec&& vmapped, bool auto_partitioning, int chunk_size,
                        std::ostream* msgs, Args&&... args) const {
    if (vmapped.empty()) {
      return var(0.0);
    }

    const std::size_t num_terms = vmapped.size();
    const std::size_t num_vars_per_term = count_vars(vmapped[0]);
    const std::size_t num_vars_sliced_terms = num_terms * num_vars_per_term;
    const std::size_t num_vars_shared_terms = count_vars(args...);

    vari** varis = ChainableStack::instance_->memalloc_.alloc_array<vari*>(
        num_vars_sliced_terms + num_vars_shared_terms);
    double* partials = ChainableStack::instance_->memalloc_.alloc_array<double>(
        num_vars_sliced_terms + num_vars_shared_terms);

    //// (NicoStan lean slicing: each chunk writes the pointers of its own terms)
    save_varis(varis + num_vars_sliced_terms, args...);

    //// (NicoStan lean slicing: each chunk zeroes its own partials)
    ////
    ////

    recursive_reducer worker(num_vars_per_term, num_vars_shared_terms, partials,
                             std::forward<Vec>(vmapped),
                             std::forward<Args>(args)...);
    worker.nicostan_sliced_varis_ = varis;

    // we must use task isolation as described here:
    // https://software.intel.com/content/www/us/en/develop/documentation/tbb-documentation/top/intel-threading-building-blocks-developer-guide/task-isolation.html
    // this is to ensure that the thread local AD tape ressource is
    // not being modified from a different task which may happen
    // whenever this function is being used itself in a parallel
    // context (like running multiple chains for Stan)
    tbb::this_task_arena::isolate([&] {
      if (auto_partitioning) {
        tbb::parallel_reduce(
            tbb::blocked_range<std::size_t>(0, num_terms, chunk_size), worker);
      } else {
        tbb::simple_partitioner partitioner;
        tbb::parallel_deterministic_reduce(
            tbb::blocked_range<std::size_t>(0, num_terms, chunk_size), worker,
            partitioner);
      }
    });

    for (size_t i = 0; i < num_vars_shared_terms; ++i) {
      partials[num_vars_sliced_terms + i] = worker.args_adjoints_.coeff(i);
    }

    if (msgs) {
      *msgs << worker.msgs_.str();
    }

    return var(new nicostan_precomputed_gradients_vari_of_the_nuisance_block(
        worker.sum_, num_vars_sliced_terms + num_vars_shared_terms, varis,
        partials, worker.nicostan_nuisance_block_of_the_caller_,
        std::move(
            worker.nicostan_nuisance_derivatives_of_each_chunk_)));
  }
};
}  // namespace internal

}  // namespace math
}  // namespace stan

#endif
