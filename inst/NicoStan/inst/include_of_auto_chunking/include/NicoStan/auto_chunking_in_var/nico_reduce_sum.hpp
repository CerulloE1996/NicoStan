#ifndef NICOSTAN_NICO_REDUCE_SUM_HPP
#define NICOSTAN_NICO_REDUCE_SUM_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/functor/reduce_sum.hpp>
#include <tbb/task_arena.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace stan {
namespace math {
namespace internal {
namespace nico {

//// The original scalar type controls which density terms the numeric value method includes.
template <typename T, typename Enable = void>
struct numeric_operand {

  using type = std::decay_t<T>;

};

template <typename T>
struct numeric_operand<T, require_var_t<std::decay_t<T>>> {

  using type = double;

};

template <typename T>
struct numeric_operand<T, require_std_vector_t<T>> {

  using type = std::vector<typename numeric_operand<value_type_t<T>>::type>;

};

template <typename T>
struct numeric_operand<T, require_eigen_t<T>> {

  using type = Eigen::Matrix<typename numeric_operand<scalar_type_t<T>>::type,
                            std::decay_t<T>::RowsAtCompileTime,
                            std::decay_t<T>::ColsAtCompileTime>;

};

template <typename To, typename From>
inline void size_like(To& to,
                      const From& from) {

  if constexpr (is_std_vector<To>::value) {
    to.resize(from.size());
    for (std::size_t i = 0; i < to.size(); ++i) size_like(to[i], from[i]);
  } else if constexpr (is_eigen<To>::value) {
    to.resize(from.rows(), from.cols());
  }

}

//// Fill pre-sized containers; only the current piece's leaves are registered on its nested tape.
template <typename To, typename From>
inline void copy_piece_operand(To& to,
                               const From& from) {

  if constexpr (is_std_vector<To>::value) {
    for (std::size_t i = 0; i < to.size(); ++i) copy_piece_operand(to[i], from[i]);
  } else if constexpr (is_eigen<To>::value) {
    for (Eigen::Index i = 0; i < to.size(); ++i) copy_piece_operand(to.coeffRef(i), from.coeff(i));
  } else if constexpr (is_var<std::decay_t<From>>::value) {
    to = from.val();
  } else {
    to = from;
  }

}

//// No full list of operand pointers or numerical partials is retained.
template <typename Outer, typename Local>
inline void add_piece_adjoints(const Outer& outer,
                               const Local& local) {

  if constexpr (is_std_vector<std::decay_t<Outer>>::value) {
    for (std::size_t i = 0; i < outer.size(); ++i) add_piece_adjoints(outer[i], local[i]);
  } else if constexpr (is_eigen<std::decay_t<Outer>>::value) {
    for (Eigen::Index i = 0; i < outer.size(); ++i) {
      add_piece_adjoints(outer.coeff(i), local.coeff(i));
    }
  } else if constexpr (is_var<std::decay_t<Outer>>::value) {
    outer.adj() += local.adj();
  }

}

//// Scalar handles and immutable descriptors are kept by value; container references retain caller ownership.
template <typename T>
using kept_operand_t = std::conditional_t<
    is_std_vector<std::decay_t<T>>::value || is_eigen<std::decay_t<T>>::value,
    T, std::decay_t<T>>;

template <typename T>
struct piece_view {

  T* first;
  std::size_t count;

  std::size_t size() const { return count; }
  bool empty() const { return count == 0; }
  T& operator[](std::size_t i) const { return first[i]; }
  T* begin() const { return first; }
  T* end() const { return first + count; }

};

template <typename ReduceFunction, typename Enable, typename ReturnType,
          typename Vec, typename... Args>
struct reduce_sum_impl;

template <typename ReduceFunction, typename ReturnType, typename Vec, typename... Args>
struct reduce_sum_impl<ReduceFunction, require_var_t<ReturnType>, ReturnType, Vec, Args...> {

  using term_type = std::decay_t<decltype(std::declval<Vec&>()[0])>;
  using number_type = typename numeric_operand<term_type>::type;
  using local_args_type = std::tuple<std::decay_t<decltype(deep_copy_vars(std::declval<Args>()))>...>;
  using number_args_type = std::tuple<typename numeric_operand<std::decay_t<Args>>::type...>;

  struct kept_arguments {

    kept_operand_t<Vec> vmapped;
    std::tuple<kept_operand_t<Args>...> args;
    nicostan_nuisance_block_t* block;
    std::mutex adjoint_mutex;

    kept_arguments(Vec&& terms,
                   Args&&... shared)
        : vmapped(std::forward<Vec>(terms)), args(std::forward<Args>(shared)...),
          block(nicostan_nuisance_block) {

    }

  };

  struct workspace {

    std::vector<term_type> terms;
    std::vector<number_type> numbers;
    local_args_type args;
    number_args_type number_args;
    std::vector<std::pair<int, vari*>> own_nodes;
    std::vector<std::pair<int, vari*>> other_nodes;
    std::vector<std::pair<int, double>> nuisance_derivatives;

    template <std::size_t... I>
    void prepare_args(kept_arguments& kept,
                      std::index_sequence<I...>) {

      (size_like(std::get<I>(args), std::get<I>(kept.args)), ...);
      (size_like(std::get<I>(number_args), std::get<I>(kept.args)), ...);
      (copy_piece_operand(std::get<I>(number_args), std::get<I>(kept.args)), ...);

    }

    workspace(kept_arguments& kept,
              std::size_t capacity)
        : terms(capacity), numbers(capacity) {

      for (std::size_t i = 0; i < capacity; ++i) {
        size_like(terms[i], kept.vmapped[0]);
        size_like(numbers[i], kept.vmapped[0]);
      }
      prepare_args(kept, std::index_sequence_for<Args...>{});
      if (kept.block != nullptr) {
        const std::size_t values = static_cast<std::size_t>(kept.block->size);
        const std::size_t rows = kept.vmapped.size();
        const std::size_t values_per_term = values / rows + (values % rows != 0);
        own_nodes.reserve(capacity * values_per_term);
        other_nodes.reserve(capacity * values_per_term);
      }

    }

    template <std::size_t... I>
    void copy_args(kept_arguments& kept,
                   std::index_sequence<I...>) {

      (copy_piece_operand(std::get<I>(args), std::get<I>(kept.args)), ...);

    }

    template <std::size_t... I>
    void add_args(kept_arguments& kept,
                  std::index_sequence<I...>) {

      (add_piece_adjoints(std::get<I>(kept.args), std::get<I>(args)), ...);

    }

    struct return_buffers {

      workspace& work;
      nicostan_chunk_of_the_nuisance_block_t& chunk;

      ~return_buffers() {

        chunk.nodes.clear();
        chunk.nodes_of_the_values_of_other_terms.clear();
        chunk.nodes.swap(work.own_nodes);
        chunk.nodes_of_the_values_of_other_terms.swap(work.other_nodes);

      }

    };

    double value(kept_arguments& kept,
                 const tbb::blocked_range<std::size_t>& r,
                 std::ostream* msgs) {

      const nested_rev_autodiff begin_nest;
      nicostan_scope_of_a_chunk_of_the_nuisance_block scope(
          kept.block, static_cast<int>(r.begin()), static_cast<int>(r.end()) - 1);
      auto& chunk = nicostan_chunk_of_the_nuisance_block;
      chunk.nodes.swap(own_nodes);
      chunk.nodes_of_the_values_of_other_terms.swap(other_nodes);
      return_buffers buffers{*this, chunk};
      for (std::size_t i = 0; i < r.size(); ++i) {
        copy_piece_operand(numbers[i], kept.vmapped[r.begin() + i]);
      }
      return math::apply([&](auto&... shared) {
        return ReduceFunction().value(piece_view<number_type>{numbers.data(), r.size()},
                                      r.begin(), r.end() - 1, msgs, shared...);
      }, number_args);

    }

    void replay(kept_arguments& kept,
                const tbb::blocked_range<std::size_t>& r,
                double seed,
                bool parallel,
                std::vector<std::pair<int, double>>* collection) {

      const nested_rev_autodiff begin_nest;
      nicostan_scope_of_a_chunk_of_the_nuisance_block scope(
          kept.block, static_cast<int>(r.begin()), static_cast<int>(r.end()) - 1);
      auto& chunk = nicostan_chunk_of_the_nuisance_block;
      chunk.nodes.swap(own_nodes);
      chunk.nodes_of_the_values_of_other_terms.swap(other_nodes);
      return_buffers buffers{*this, chunk};
      nuisance_derivatives.clear();
      nicostan_scope_of_the_nuisance_derivative_collection derivative_scope(nuisance_derivatives);
      if (collection == nullptr) nicostan_nuisance_derivatives_of_the_chunk = nullptr;
      copy_args(kept, std::index_sequence_for<Args...>{});
      for (std::size_t i = 0; i < r.size(); ++i) {
        copy_piece_operand(terms[i], kept.vmapped[r.begin() + i]);
      }
      std::ostream discarded_messages(nullptr);
      var sub_sum = math::apply([&](auto&... shared) {
        return ReduceFunction()(piece_view<term_type>{terms.data(), r.size()},
                                r.begin(), r.end() - 1, &discarded_messages, shared...);
      }, args);
      sub_sum.adj() = seed;
      stan::math::grad();
      std::mutex& mutex = kept.block == nullptr ? kept.adjoint_mutex
                                                : kept.block->mutex_of_the_adjoints_from_other_chunks;
      std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
      if (parallel) lock.lock();
      for (std::size_t i = 0; i < r.size(); ++i) {
        add_piece_adjoints(kept.vmapped[r.begin() + i], terms[i]);
      }
      add_args(kept, std::index_sequence_for<Args...>{});
      if (lock.owns_lock()) lock.unlock();
      nicostan_add_the_adjoints_of_the_chunk_of_the_nuisance_block();
      if (collection != nullptr) {
        std::lock_guard<std::mutex> collection_lock(kept.adjoint_mutex);
        collection->insert(collection->end(), nuisance_derivatives.begin(), nuisance_derivatives.end());
        nuisance_derivatives.clear();
      }

    }

  };

  struct replay_state {

    kept_arguments kept;
    std::size_t num_terms;
    int chunk_size;
    std::vector<std::unique_ptr<workspace>> workspaces;

    replay_state(Vec&& terms,
                 int size,
                 Args&&... shared)
        : kept(std::forward<Vec>(terms), std::forward<Args>(shared)...),
          num_terms(kept.vmapped.size()), chunk_size(size) {

      const int concurrency = std::max(1, tbb::this_task_arena::max_concurrency());
      workspaces.reserve(concurrency);
      const std::size_t capacity = std::min(num_terms, static_cast<std::size_t>(chunk_size));
      for (int i = 0; i < concurrency; ++i) {
        workspaces.emplace_back(std::make_unique<workspace>(kept, capacity));
      }

    }

    workspace& local_workspace() {

      const int slot = tbb::this_task_arena::current_thread_index();
      return *workspaces[slot < 0 ? 0 : static_cast<std::size_t>(slot)];

    }

  };

  //// The copied deterministic reducer retains only its scalar sum between pieces.
  struct recursive_reducer {

    replay_state& state;
    std::stringstream msgs;
    double sum{0.0};
    bool reverse;
    double seed;
    std::vector<std::pair<int, double>>* collection;

    recursive_reducer(replay_state& inputs,
                      bool replay,
                      double adjoint)
        : state(inputs), reverse(replay), seed(adjoint),
          collection(replay ? nicostan_nuisance_derivatives_of_the_chunk : nullptr) {

    }

    recursive_reducer(recursive_reducer& other,
                      tbb::split)
        : state(other.state), reverse(other.reverse), seed(other.seed), collection(other.collection) {

    }

    void operator()(const tbb::blocked_range<std::size_t>& r) {

      if (r.empty()) return;
      workspace& work = state.local_workspace();
      if (reverse) {
        work.replay(state.kept, r, seed, state.workspaces.size() > 1, collection);
      } else {
        sum += work.value(state.kept, r, &msgs);
      }

    }

    void join(const recursive_reducer& rhs) {

      sum += rhs.sum;
      msgs << rhs.msgs.str();

    }

  };

  static void run_every_piece(recursive_reducer& worker) {

    tbb::this_task_arena::isolate([&] {
      tbb::simple_partitioner partitioner;
      tbb::parallel_deterministic_reduce(
          tbb::blocked_range<std::size_t>(0, worker.state.num_terms, worker.state.chunk_size),
          worker, partitioner);
    });

  }

  inline var operator()(Vec&& vmapped,
                        bool,
                        int chunk_size,
                        std::ostream* msgs,
                        Args&&... args) const {

    if (vmapped.empty()) return var(0.0);
    auto owned = std::make_unique<replay_state>(std::forward<Vec>(vmapped), chunk_size,
                                               std::forward<Args>(args)...);
    auto* state = owned.get();
    recursive_reducer worker(*state, false, 0.0);
    run_every_piece(worker);
    if (msgs != nullptr) *msgs << worker.msgs.str();
    make_chainable_ptr(std::move(owned));
    return make_callback_var(worker.sum, [state](auto& result) {
      recursive_reducer replay(*state, true, result.adj());
      run_every_piece(replay);
    });

  }

};

template <typename ReduceFunction, typename ReturnType, typename Vec, typename... Args>
struct reduce_sum_impl<ReduceFunction, require_arithmetic_t<ReturnType>, ReturnType, Vec, Args...> {

  inline ReturnType operator()(Vec&& vmapped,
                               bool,
                               int chunk_size,
                               std::ostream* msgs,
                               Args&&... args) const {

    if (vmapped.empty()) return 0.0;
    using implementation = reduce_sum_impl<ReduceFunction, void, var, Vec, Args...>;
    typename implementation::replay_state state(
        std::forward<Vec>(vmapped), chunk_size, std::forward<Args>(args)...);
    typename implementation::recursive_reducer worker(state, false, 0.0);
    implementation::run_every_piece(worker);
    if (msgs != nullptr) *msgs << worker.msgs.str();
    return worker.sum;

  }

};

}  // namespace nico
}  // namespace internal

template <typename ReduceFunction, typename Vec,
          typename = require_vector_like_t<Vec>, typename... Args>
auto nico_reduce_sum_static(Vec&& vmapped,
                            int chunk_size,
                            std::ostream* msgs,
                            Args&&... args) {

  using return_type = return_type_t<Vec, Args...>;
  check_positive("reduce_sum", "chunk_size", chunk_size);
  return internal::nico::reduce_sum_impl<ReduceFunction, void, return_type, Vec, Args...>()(
      std::forward<Vec>(vmapped), false, chunk_size, msgs, std::forward<Args>(args)...);

}

}  // namespace math
}  // namespace stan

#endif
