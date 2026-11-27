#pragma once

#include <limits>
#include <memory>
#include <vector>

#include <stan/math/prim/fun/Eigen.hpp>
#include <tbb/task_arena.h>

#include <NicoStan/runtime/general_functions/full_clock_of_the_compute_threads.hpp>
#include <NicoStan/runtime/general_functions/chunk_local_leapfrog_step_of_the_nuisance_block.hpp>

//// -------------------------------------------------------------------------------------
//// Per-chain runtime workspace, made once per chain inside its LC_MVP_workspace_struct
//// and freed automatically when the chain ends. Zero thread_local / __thread / pthread_key.
struct BurninTauJitterOverride {
      bool active = false;
      double tau_main_ii = 0.0;
      double tau_us_ii = 0.0;
};

struct SamplingTauJitterSequence {
      unsigned long long index_main = 0;
      unsigned long long index_us = 0;
};

struct failed_gradient_message_state_t {
      int chain = -1;
      int iteration = -1;
      int n_failed_gradients = 0;
};

struct tbb_arena_state_of_a_chain_t {
      std::unique_ptr<full_clock_of_the_threads_entering_an_arena> full_clock_of_the_arena;
      std::unique_ptr<tbb::task_arena> arena;
      int n_threads = -1;

      ~tbb_arena_state_of_a_chain_t() {

            full_clock_of_the_arena.reset();
            arena.reset();

      }
};

struct factors_of_the_nuisance_rotation_t {
      double eps = std::numeric_limits<double>::quiet_NaN();
      Eigen::Matrix<double, -1, 1> M_us_vec;
      Eigen::Matrix<double, -1, 1> M_inv_us_vec;
      Eigen::Matrix<double, -1, 1> cos_t;
      Eigen::Matrix<double, -1, 1> sqrt_M_sin_t;
      Eigen::Matrix<double, -1, 1> inv_sqrt_M_sin_t;
};

struct next_nuisance_values_of_this_chain_thread_t {
      Eigen::Matrix<double, -1, 1> theta_next;
      Eigen::Matrix<double, -1, 1> velocity_next;
      std::vector<int> values_read_outside_their_own_chunk_in_the_previous_gradient_call;
};

struct chain_runtime_workspace_t {
      BurninTauJitterOverride burnin_tau_jitter_override;
      SamplingTauJitterSequence sampling_tau_jitter_sequence;
      failed_gradient_message_state_t failed_gradient_message_state;
      tbb_arena_state_of_a_chain_t tbb_arena_state;
      Eigen::Matrix<double, -1, 1> stan_params;
      Eigen::Matrix<double, -1, 1> stan_full_lp_grad_buffer;
      //// (theta at the end of the last iteration, for the frozen-chain test of fn_sample_HMC_multi_iter_single_thread:
      ////  n_params_main numbers, resized once per sampling or burn-in call, before the seal, in the setup of
      ////  EHMC_pb_multi_thread_samp_fns_RCPP.hpp and EHMC_burn_multi_thread_samp_fns_RCPP.hpp, then filled in place)
      Eigen::Matrix<double, -1, 1> theta_prev_of_the_frozen_chain_test;
      std::shared_ptr<const factors_of_the_nuisance_rotation_t> nuisance_rotation_factors;
      next_nuisance_values_of_this_chain_thread_t next_nuisance_values;
      int n_threads_serial_order_lp_grad = 1;
      //// (the chunk-local leapfrog step of the gradient call being made by this chain: set by the leapfrog loop
      ////  of the sampler only, for the duration of the gradient call of each leapfrog step)
      nicostan_chunk_local_leapfrog_step_t* chunk_local_leapfrog_step_of_this_gradient_call = nullptr;
};

//// Copy-isolating holder: copying a workspace struct for a new chain leaves the copy empty
//// so each chain allocates and owns its own independent chain_runtime_workspace_t once.
struct chain_runtime_workspace_holder_t {
      std::unique_ptr<chain_runtime_workspace_t> ptr;

      chain_runtime_workspace_holder_t() = default;

      chain_runtime_workspace_holder_t(const chain_runtime_workspace_holder_t&)
          : ptr(nullptr) {}

      chain_runtime_workspace_holder_t& operator=(const chain_runtime_workspace_holder_t&) {

            ptr.reset();
            return *this;

      }

      chain_runtime_workspace_holder_t(chain_runtime_workspace_holder_t&&) noexcept = default;
      chain_runtime_workspace_holder_t& operator=(chain_runtime_workspace_holder_t&&) noexcept = default;

      chain_runtime_workspace_t& get() {

            if (__builtin_expect(ptr == nullptr, 0)) {
                  ptr.reset(new chain_runtime_workspace_t());
            }
            return *ptr;

      }
};
