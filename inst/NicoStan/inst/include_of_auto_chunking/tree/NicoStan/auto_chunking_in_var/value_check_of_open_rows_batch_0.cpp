#include <stan/model/model_header.hpp>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <thread>
#include <vector>

//// -------------------------------------------------------------------------------------
//// One evaluation at a number of chunks: the value, the gradient, the var stack before the reverse pass, the
//// operations, recurrences and closings of the evaluation, and the message of the unchunked check when it throws
struct result_of_an_evaluation {

      double value = 0.0;
      std::vector<double> gradient;
      std::size_t var_stack_before_the_reverse_pass = 0;
      long operations_taken = 0;
      long recurrences_taken = 0;
      long closings_run = 0;
      bool threw = false;
      std::string message;

};

//// (a read case asked for "value": its value and a sum of its gradient printed, i + 1 times gradient i)
bool print_the_value_and_gradient = false;
//// (a read case asked for "bytes": the bytes of its gradient after the reverse pass printed, the M of the calculator,
////  as the bytes branch of the other cases prints them)
bool print_the_bytes_of_a_read = false;
//// (timing only, argument 5 "no_zero_pass": the block's gradient is not zeroed before the gradient call)
bool the_zero_pass_is_left_out = false;
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the process's one nuisance block, made once before the timing, as bridgestan.cpp keeps one per chain)
stan::math::internal::nicostan_nuisance_block_t the_nuisance_block_of_the_chain;
#endif
template <typename Body>
result_of_an_evaluation evaluate_at(
    const int n_chunks,
    const int number_of_rows,
    const std::vector<double>& theta,
    Body&& body) {

      if constexpr (std::is_invocable<Body&, stan::io::deserializer<stan::math::var_value<double>>&>::value) {
            //// (a case that reads its operand as a model does, through the deserializer: the first half of theta; the
            ////  gradient written to the tape's arena)
            stan::math::recover_memory();
            result_of_an_evaluation result;
            const std::size_t m = theta.size() / 2;
            const Eigen::Map<const Eigen::Matrix<int, -1, 1>> no_integers(nullptr, 0);
            double* const gradient = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(m);
#ifdef NICOSTAN_AUTO_CHUNKING
            //// (NicoStan's gradient with the nuisance block, as bridgestan.cpp and model_rng.cpp: the values read where
            ////  NicoStan keeps them, their adjoints collected into the block's gradient after the reverse pass)
            stan::math::internal::nicostan_nuisance_block_t& block = the_nuisance_block_of_the_chain;
            block.values = theta.data();
            block.gradient = gradient;
            block.size = static_cast<int>(m);
            block.adjoints_from_other_chunks.clear();
            block.read_inside_a_reduce_sum.store(false, std::memory_order_relaxed);
#ifdef NICOSTAN_NUISANCE_GRADIENT_ZEROED_WHERE_FIRST_WRITTEN
            //// (no whole zero pass: each writer zeroes its part where it first writes it, the rest after the reverse)
            block.zeroed_lazily = true;
            block.zeroed_everything = false;
            block.zeroed_count = 0;
#else
            if (!the_zero_pass_is_left_out) {
                  for (std::size_t i = 0; i < m; i++) {
                        gradient[i] = 0.0;
                  }
            }
#endif
            stan::math::internal::nicostan_nuisance_block_t* const previous_block
                = stan::math::internal::nicostan_nuisance_block;
            stan::math::internal::nicostan_nuisance_block = &block;
            block.identity_of_the_main_tape = stan::math::ChainableStack::instance_;
            block.nested_depth_of_the_main_tape = stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size();
            const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> no_main_parameters(nullptr, 0);
            ::nico::chunked_var::nuisance_deserializer_scope read_scope(no_main_parameters.data(),
                                                                        0,
                                                                        m,
                                                                        nullptr);
            ::nico::auto_chunking::chunks.N = number_of_rows;
            ::nico::auto_chunking::chunks.N_chunks = n_chunks;
            try {
                  stan::io::deserializer<stan::math::var_value<double>> in(no_main_parameters, no_integers);
                  stan::math::var_value<double> log_density = body(in);
                  log_density.grad();
                  result.value = log_density.val();
#ifdef NICOSTAN_NUISANCE_GRADIENT_ZEROED_WHERE_FIRST_WRITTEN
                  ::nico::auto_chunking::zero_the_rest_of_the_nuisance_gradient(&block);
#endif
                  const int end = block.end_of_the_values_read_on_the_main_tape;
                  for (int value = block.first_value_read_on_the_main_tape; value < end; value++) {
                        stan::math::vari*& node = block.nodes_by_value_on_the_main_tape[value];
                        if (node == nullptr) continue;
                        block.gradient[value] += node->adj_;
                        node = nullptr;
                  }
                  for (const auto& unit_and_adjoint : block.adjoints_from_other_chunks) {
                        block.gradient[unit_and_adjoint.first] += unit_and_adjoint.second;
                  }
            } catch (const std::exception& error) {
                  result.threw = true;
                  result.message = std::string(error.what()).substr(
                      0,
                      420);
            }
            block.first_value_read_on_the_main_tape = std::numeric_limits<int>::max();
            block.end_of_the_values_read_on_the_main_tape = 0;
            block.identity_of_the_main_tape = nullptr;
            block.nested_depth_of_the_main_tape = std::numeric_limits<std::size_t>::max();
            stan::math::internal::nicostan_nuisance_block = previous_block;
#else
            //// (stock: stan::math::gradient's parameter vars, on the tape's arena, read by Stan's own deserializer)
            stan::math::var_value<double>* const parameters
                = stan::math::ChainableStack::instance_->memalloc_.alloc_array<stan::math::var_value<double>>(m);
            for (std::size_t i = 0; i < m; i++) {
                  new (&parameters[i]) stan::math::var_value<double>(theta[i]);
            }
            const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> main_parameters(parameters,
                                                                                                        m);
            try {
                  stan::io::deserializer<stan::math::var_value<double>> in(main_parameters, no_integers);
                  stan::math::var_value<double> log_density = body(in);
                  log_density.grad();
                  if (print_the_bytes_of_a_read) {
                        const auto* stack = stan::math::ChainableStack::instance_;
                        std::printf("BYTES\tread\t%d\t%zu\n", number_of_rows,
                                    stack->memalloc_.bytes_allocated()
                                    + stack->var_stack_.capacity() * sizeof(void*)
                                    + stack->var_nochain_stack_.capacity() * sizeof(void*));
                  }
                  result.value = log_density.val();
                  for (std::size_t i = 0; i < m; i++) {
                        gradient[i] = parameters[i].adj();
                  }
            } catch (const std::exception& error) {
                  result.threw = true;
                  result.message = std::string(error.what()).substr(
                      0,
                      420);
            }
#endif
            if (print_the_value_and_gradient) {
                  double weighted_sum_of_the_gradient = 0.0;
                  for (std::size_t i = 0; i < m; i++) {
                        weighted_sum_of_the_gradient += static_cast<double>(i + 1) * gradient[i];
                  }
                  //// (fixed_width_part_3: every element of the gradient into the file GRADIENT_FILE names, one a line,
                  ////  so every gradient is compared with stock's, not only the weighted sum)
                  if (const char* file_of_the_gradient = std::getenv("GRADIENT_FILE")) {
                        if (FILE* out = std::fopen(file_of_the_gradient, "w")) {
                              for (std::size_t i = 0; i < m; i++) std::fprintf(out, "%.17g\n", gradient[i]);
                              std::fclose(out);
                        }
                  }
                  const auto* stack = stan::math::ChainableStack::instance_;
                  std::printf("VALUE\t%.17g\tGRADIENT\t%.17g\tTHREW\t%d\tARENA_BYTES\t%zu\tVAR_STACK\t%zu\t%s\n",
                              result.value,
                              weighted_sum_of_the_gradient,
                              static_cast<int>(result.threw),
                              stack->memalloc_.bytes_allocated(),
                              stack->var_stack_.size() + stack->var_nochain_stack_.size(),
                              result.message.c_str());
            }
            stan::math::recover_memory();
            return result;
      } else {
      stan::math::recover_memory();
      result_of_an_evaluation result;
      //// (the parameter vars are made before the evaluation starts, as stan::math::gradient makes them)
      std::vector<stan::math::var_value<double>> parameters;
      parameters.reserve(theta.size());
      for (std::size_t i = 0; i < theta.size(); i++) {
            parameters.emplace_back(theta[i]);
      }
#ifdef NICOSTAN_AUTO_CHUNKING
      ::nico::auto_chunking::chunks.N = number_of_rows;
      ::nico::auto_chunking::chunks.N_chunks = n_chunks;
      ::nico::auto_chunking::start_of_an_evaluation();
#endif
      try {
            stan::math::var_value<double> log_density = body(parameters);
            log_density.grad();
            result.value = log_density.val();
            result.gradient.resize(theta.size());
            for (std::size_t i = 0; i < theta.size(); i++) {
                  result.gradient[i] = parameters[i].adj();
            }
      } catch (const std::exception& error) {
            result.threw = true;
            result.message = std::string(error.what()).substr(
                0,
                420);
      }
      if (print_the_value_and_gradient) {
            //// (the same line as the read cases print: value, the gradient summed i + 1 times gradient i, whether it
            ////  threw, the arena's bytes and the var stack before the memory is recovered)
            double weighted_sum_of_the_gradient = 0.0;
            for (std::size_t i = 0; i < result.gradient.size(); i++) {
                  weighted_sum_of_the_gradient += static_cast<double>(i + 1) * result.gradient[i];
            }
            //// (fixed_width_part_3: every element of the gradient into the file GRADIENT_FILE names, one a line)
            if (const char* file_of_the_gradient = std::getenv("GRADIENT_FILE")) {
                  if (FILE* out = std::fopen(file_of_the_gradient, "w")) {
                        for (std::size_t i = 0; i < result.gradient.size(); i++) {
                              std::fprintf(out, "%.17g\n", result.gradient[i]);
                        }
                        std::fclose(out);
                  }
            }
            const auto* stack = stan::math::ChainableStack::instance_;
            std::printf("VALUE\t%.17g\tGRADIENT\t%.17g\tTHREW\t%d\tARENA_BYTES\t%zu\tVAR_STACK\t%zu\t%s\n",
                        result.value,
                        weighted_sum_of_the_gradient,
                        static_cast<int>(result.threw),
                        stack->memalloc_.bytes_allocated(),
                        stack->var_stack_.size() + stack->var_nochain_stack_.size(),
                        result.message.c_str());
      }
      stan::math::recover_memory();
      return result;
      }

}

//// -------------------------------------------------------------------------------------
//// The time of one evaluation (value and gradient) of a case, in milliseconds: one evaluation first (the arena's
//// blocks made), then 3 runs of at least 0.5 seconds each, the mean of the 3 (at most 2 seconds in all)
//// (the start of the process, and the start of the first evaluation in ns after it: the watchdog reads both)
std::chrono::steady_clock::time_point start_of_the_process = std::chrono::steady_clock::now();
std::atomic<long long> start_of_the_first_evaluation_in_ns(-1);
std::atomic<bool> time_printed(false);

template <typename Body>
double milliseconds_of_an_evaluation(
    const int n_chunks,
    const int number_of_rows,
    const std::vector<double>& theta,
    Body& body) {

      const auto start_of_the_test = std::chrono::steady_clock::now();
      start_of_the_first_evaluation_in_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
          start_of_the_test - start_of_the_process).count());
      if (evaluate_at(n_chunks, number_of_rows, theta, body).threw) {
            return -1.0;
      }
      const double seconds_of_the_first = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                                        - start_of_the_test).count();
      //// (3 runs of about 0.1 seconds each, every run stopped so that the whole test ends inside 0.5 seconds of the
      ////  start of the process: a function's whole row, 3 sizes and about 7 processes each, inside about 10 seconds,
      ////  his cap of a function test)
      double sum_of_the_runs = 0.0;
      int runs_done = 0;
      for (int run = 0; run < 3; run++) {
            const double seconds_used = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                                      - start_of_the_process).count();
            if (seconds_used + seconds_of_the_first > 0.5) {
                  break;
            }
            long evaluations = 0;
            const auto start = std::chrono::steady_clock::now();
            double seconds = 0.0;
            while (evaluations < 1
                   || (seconds < 0.1
                       && seconds_used + seconds + seconds / static_cast<double>(evaluations) < 0.5)) {
                  evaluate_at(
                      n_chunks,
                      number_of_rows,
                      theta,
                      body);
                  evaluations++;
                  seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            sum_of_the_runs += 1000.0 * seconds / static_cast<double>(evaluations);
            runs_done++;
      }
      if (runs_done == 0) {
            return 1000.0 * seconds_of_the_first;
      }
      return sum_of_the_runs / static_cast<double>(runs_done);

}

const char* name_of_the_case_asked = "";
const char* what_is_asked = "time";
int n_chunks_asked = 1;

template <typename Body>
int check_a_case(
    const char* name_of_the_case,
    const int number_of_rows,
    const std::vector<double>& theta,
    Body&& body) {

      if (std::string(name_of_the_case_asked) != name_of_the_case) {
            return 0;
      }
      if (std::string(what_is_asked) == "value") {
            print_the_value_and_gradient = true;
            evaluate_at(n_chunks_asked, number_of_rows, theta, body);
            evaluate_at(n_chunks_asked, number_of_rows, theta, body);
            return 0;
      }
      if constexpr (std::is_invocable<Body&, stan::io::deserializer<stan::math::var_value<double>>&>::value) {
            if (std::string(what_is_asked) == "bytes") {
                  print_the_bytes_of_a_read = true;
                  evaluate_at(n_chunks_asked, number_of_rows, theta, body);
                  return 0;
            }
      }
      if constexpr (!std::is_invocable<Body&, stan::io::deserializer<stan::math::var_value<double>>&>::value) {
      if (std::string(what_is_asked) == "bytes") {
            //// (the bytes of one evaluation in a fresh process, read after the reverse pass and before the arena is
            ////  recovered: the arena's blocks and the autodiff stacks; the M of NicoStan's calculator)
            stan::math::recover_memory();
            std::vector<stan::math::var_value<double>> parameters;
            parameters.reserve(theta.size());
            for (std::size_t i = 0; i < theta.size(); i++) {
                  parameters.emplace_back(theta[i]);
            }
            stan::math::var_value<double> log_density = body(parameters);
            const auto* stack = stan::math::ChainableStack::instance_;
            //// (the bytes after the forward pass first, so a reverse pass longer than the test still leaves its M)
            std::printf("BYTES_FORWARD\t%s\t%d\t%zu\n",
                        name_of_the_case,
                        number_of_rows,
                        stack->memalloc_.bytes_allocated()
                        + stack->var_stack_.capacity() * sizeof(void*)
                        + stack->var_nochain_stack_.capacity() * sizeof(void*));
            std::fflush(stdout);
            log_density.grad();
            const std::size_t bytes = stack->memalloc_.bytes_allocated()
                                      + stack->var_stack_.capacity() * sizeof(void*)
                                      + stack->var_nochain_stack_.capacity() * sizeof(void*);
            std::printf("BYTES\t%s\t%d\t%zu\n",
                        name_of_the_case,
                        number_of_rows,
                        bytes);
            stan::math::recover_memory();
            return 0;
      }
      }
      const double ms = milliseconds_of_an_evaluation(
          n_chunks_asked,
          number_of_rows,
          theta,
          body);
      time_printed.store(true);
#ifdef NICOSTAN_AUTO_CHUNKING
      std::printf("TIME\t%s\t%d\tchunked\t%d\t%.6f\n", name_of_the_case, number_of_rows, n_chunks_asked, ms);
#else
      std::printf("TIME\t%s\t%d\tstock\t1\t%.6f\n", name_of_the_case, number_of_rows, ms);
#endif
      return 0;

}

int main(int argc, char** argv) {
      start_of_the_process = std::chrono::steady_clock::now();
      const int n = argc > 1 ? std::atoi(argv[1]) : 120;
      const int number_of_rows = n;
      name_of_the_case_asked = argc > 2 ? argv[2] : "";
      what_is_asked = argc > 3 ? argv[3] : "time";
      n_chunks_asked = argc > 4 ? std::atoi(argv[4]) : 1;
      the_zero_pass_is_left_out = argc > 5 && std::string(argv[5]) == "no_zero_pass";
      //// (the watchdog, a hard cap: the timing loop starts no run after 1.8 seconds, so a test ends inside 2 seconds
      ////  unless its first evaluation alone is longer; that one evaluation is let finish, up to 15 seconds after the
      ////  start of the process, when a test still running is stopped and the time its first evaluation had run by
      ////  then is printed, a lower bound of one evaluation)
      if (std::string(what_is_asked) == "time") {
            std::thread([n]() {
                  std::this_thread::sleep_until(start_of_the_process + std::chrono::milliseconds(15000));
                  if (time_printed.load()) {
                        return;
                  }
                  const long long started = start_of_the_first_evaluation_in_ns.load();
                  const long long now_in_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - start_of_the_process).count();
                  const double milliseconds_so_far = started < 0 ? 0.0 : 1e-6 * static_cast<double>(now_in_ns - started);
#ifdef NICOSTAN_AUTO_CHUNKING
                  std::printf("STOPPED\t%s\t%d\tchunked\t%d\t%.6f\n", name_of_the_case_asked, n, n_chunks_asked,
                              milliseconds_so_far);
#else
                  std::printf("STOPPED\t%s\t%d\tstock\t1\t%.6f\n", name_of_the_case_asked, n, milliseconds_so_far);
#endif
                  std::fflush(stdout);
                  std::_Exit(0);
            }).detach();
      }
      std::vector<double> theta(2 * n);
      for (int i = 0; i < 2 * n; i++) {
            theta[i] = 0.3 * std::cos(0.37 * (i + 1));
      }
      Eigen::Matrix<double, -1, 1> xd(n);
      std::vector<int> ns(n);
      std::vector<int> ts(n);
      std::vector<int> bs(n);
      std::vector<int> ks(n);
      for (int i = 0; i < n; i++) {
            xd(i) = 0.4 + 0.3 * std::cos(0.11 * (i + 1));
            ns[i] = i % 5;
            ts[i] = 6;
            bs[i] = i % 2;
            ks[i] = 1 + i % 4;
      }
      const Eigen::Matrix<double, -1, 1> cuts = (Eigen::Matrix<double, -1, 1>(3) << -1.0, 0.0, 1.0).finished();
      int failures = 0;
      std::vector<std::string> failed;
      using var_t = stan::math::var_value<double>;
      //// CASES_OF_BATCH_0
      (void)failures;
      return 0;
}
