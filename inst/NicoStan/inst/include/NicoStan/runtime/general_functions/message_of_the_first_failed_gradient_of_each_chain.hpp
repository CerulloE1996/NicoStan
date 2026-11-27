#pragma once

#include <cstdio>
#include <exception>

////
//// ---- The message of the first failed gradient of each chain (a diagnostic; it changes nothing the sampler does):
////      a gradient that throws (e.g. "Gradient computation failed: <BridgeStan / Stan error message>") is still
////      recorded as a divergent transition and its proposal rejected, as before; this only writes the message of
////      the FIRST such failure of each chain thread to stderr, with the chain and the iteration, so that the cause
////      of a "divergence" that is in fact a failed gradient can be read in the log of the run.
////      The chain and the iteration of the chain thread are set at the start of every iteration
////      (fn_sample_HMC_multi_iter_single_thread); each chain runs on a thread of its own.
////
inline void fn_set_the_chain_and_the_iteration_of_this_thread_for_the_message_of_a_failed_gradient(
      std::vector<LC_MVP_workspace_struct>& ws_structs,
      const int chain,
      const int iteration) {

      failed_gradient_message_state_t& state = fn_chain_runtime_workspace(ws_structs).failed_gradient_message_state;
      if (chain != state.chain) state.n_failed_gradients = 0;
      state.chain = chain;
      state.iteration = iteration;

}

inline void fn_write_the_message_of_the_first_failed_gradient_of_this_chain(
      std::vector<LC_MVP_workspace_struct>& ws_structs,
      const char *where_it_failed,
      const char *message) noexcept {

      try {
            failed_gradient_message_state_t& state = fn_chain_runtime_workspace(ws_structs).failed_gradient_message_state;
            state.n_failed_gradients += 1;
            if (state.n_failed_gradients != 1) return;
            std::fprintf(stderr,
                         "NicoStan: the first failed gradient of chain %d, at iteration %d (%s), recorded as a "
                         "divergent transition: %s\n",
                         state.chain,
                         state.iteration,
                         where_it_failed,
                         (message != nullptr) ? message : "no message");
            std::fflush(stderr);
      } catch (...) {
      }

}























