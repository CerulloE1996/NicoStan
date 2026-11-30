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
                  const auto* stack = stan::math::ChainableStack::instance_;
                  std::printf("VALUE\t%.17g\tGRADIENT\t%.17g\tTHREW\t%d\tARENA_BYTES\t%zu\tVAR_STACK\t%zu\t%s\n",
                              result.value,
                              weighted_sum_of_the_gradient,
                              static_cast<int>(result.threw),
                              stack->memalloc_.bytes_allocated(),
                              stack->var_stack_.size() + stack->var_nochain_stack_.size(),
                              result.message.c_str());
                  //// (open rows batch 2: every gradient value, one a line, for the STANDING_SPECS 74-77 metric)
                  for (std::size_t i = 0; i < m; i++) std::printf("G\t%zu\t%.17g\n", i, gradient[i]);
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
            const auto* stack = stan::math::ChainableStack::instance_;
            std::printf("VALUE\t%.17g\tGRADIENT\t%.17g\tTHREW\t%d\tARENA_BYTES\t%zu\tVAR_STACK\t%zu\t%s\n",
                        result.value,
                        weighted_sum_of_the_gradient,
                        static_cast<int>(result.threw),
                        stack->memalloc_.bytes_allocated(),
                        stack->var_stack_.size() + stack->var_nochain_stack_.size(),
                        result.message.c_str());
            //// (open rows batch 2: every gradient value, one a line, for the STANDING_SPECS 74-77 metric)
            for (std::size_t i = 0; i < result.gradient.size(); i++) {
                  std::printf("G\t%zu\t%.17g\n", i, result.gradient[i]);
            }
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
            //// (open rows batch 2: a case named "..._positive" reads parameters shifted by 2, all in [1.7, 2.3], so the
            ////  counted densities' positive parameters pass Stan's checks; every other case as agent 1 made it)
            // theta[i] = 0.3 * std::cos(0.37 * (i + 1));
            theta[i] = (std::string(name_of_the_case_asked).find("_positive") != std::string::npos ? 2.0 : 0.0)
                       + 0.3 * std::cos(0.37 * (i + 1));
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
      {
            const int f = check_a_case("sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(v));
                });
            failures += f;
            if (f) failed.push_back("sum");
      }
      //// (the operand read as a model reads its parameters, through the deserializer: NicoStan's nuisance block in
      ////  the chunked build, stan::math::gradient's parameter vars in stock)
      using deserializer_of_vars = stan::io::deserializer<stan::math::var_value<double>>;
      failures += check_a_case("sum_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::sum(
                    in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
          });
      failures += check_a_case("dot_self_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::dot_self(
                    in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
          });
      failures += check_a_case("log_sum_exp_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::log_sum_exp(
                    in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
          });
      failures += check_a_case("categorical_logit_lpmf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::categorical_logit_lpmf(
                    3,
                    in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
          });
      failures += check_a_case("log_mix_vector_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::log_mix(
                    stan::math::softmax(xd),
                    in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
          });
      failures += check_a_case("dirichlet_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                return stan::math::var_value<double>(stan::math::dirichlet_lpdf(
                    stan::math::softmax(xd),
                    stan::math::exp(stan::math::multiply(
                        0.1,
                        in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)))));
          });
      {
            //// (the 2n parameters of every case alone, no function)
            const int f = check_a_case("only_the_parameters", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      return stan::math::var_value<double>(p[0] + p[2 * n - 1]);
                });
            failures += f;
      }
      {
            const int f = check_a_case("log_sum_exp", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::log_sum_exp(v));
                });
            failures += f;
            if (f) failed.push_back("log_sum_exp");
      }
      {
            const int f = check_a_case("mean", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::mean(v));
                });
            failures += f;
            if (f) failed.push_back("mean");
      }
      {
            const int f = check_a_case("variance", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::variance(v));
                });
            failures += f;
            if (f) failed.push_back("variance");
      }
      {
            const int f = check_a_case("sd", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sd(v));
                });
            failures += f;
            if (f) failed.push_back("sd");
      }
      {
            const int f = check_a_case("prod", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::prod(stan::math::multiply(0.99, v)));
                });
            failures += f;
            if (f) failed.push_back("prod");
      }
      {
            const int f = check_a_case("max", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::max(v));
                });
            failures += f;
            if (f) failed.push_back("max");
      }
      {
            const int f = check_a_case("min", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::min(v));
                });
            failures += f;
            if (f) failed.push_back("min");
      }
      {
            const int f = check_a_case("dot_self", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_self(v));
                });
            failures += f;
            if (f) failed.push_back("dot_self");
      }
      {
            const int f = check_a_case("dot_product_data", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(v, xd));
                });
            failures += f;
            if (f) failed.push_back("dot_product_data");
      }
      {
            const int f = check_a_case("dot_product_vars", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(v, w));
                });
            failures += f;
            if (f) failed.push_back("dot_product_vars");
      }
      {
            const int f = check_a_case("squared_distance", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::squared_distance(v, w));
                });
            failures += f;
            if (f) failed.push_back("squared_distance");
      }
      {
            const int f = check_a_case("distance", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::distance(v, w));
                });
            failures += f;
            if (f) failed.push_back("distance");
      }
      {
            const int f = check_a_case("norm1", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::norm1(v));
                });
            failures += f;
            if (f) failed.push_back("norm1");
      }
      {
            const int f = check_a_case("norm2", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::norm2(v));
                });
            failures += f;
            if (f) failed.push_back("norm2");
      }
      {
            const int f = check_a_case("softmax_then_sum_log", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::log(stan::math::softmax(v))));
                });
            failures += f;
            if (f) failed.push_back("softmax_then_sum_log");
      }
      {
            const int f = check_a_case("log_softmax_then_sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::log_softmax(v)));
                });
            failures += f;
            if (f) failed.push_back("log_softmax_then_sum");
      }
      {
            const int f = check_a_case("cumulative_sum_then_sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::cumulative_sum(v)));
                });
            failures += f;
            if (f) failed.push_back("cumulative_sum_then_sum");
      }
      //// (every unary function of Stan Math, one case each: Stan's own vectorised call on the 2N parameter vars as they
      ////  are, then summed; the parameters lie in (-0.3, 0.3), so this batch holds the functions defined there; a failed
      ////  one prints its name)
      auto one_unary_function = [&](const char* name_of_the_function, auto&& the_function) {
            const int f = check_a_case(name_of_the_function, number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      return stan::math::var_value<double>(stan::math::sum(the_function(p)));
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", name_of_the_function);
      };
      one_unary_function("abs", [](const auto& p) { return stan::math::abs(p); });
      one_unary_function("fabs", [](const auto& p) { return stan::math::fabs(p); });
      one_unary_function("acos", [](const auto& p) { return stan::math::acos(p); });
      one_unary_function("asin", [](const auto& p) { return stan::math::asin(p); });
      one_unary_function("atan", [](const auto& p) { return stan::math::atan(p); });
      one_unary_function("asinh", [](const auto& p) { return stan::math::asinh(p); });
      one_unary_function("atanh", [](const auto& p) { return stan::math::atanh(p); });
      one_unary_function("cbrt", [](const auto& p) { return stan::math::cbrt(p); });
      one_unary_function("cos", [](const auto& p) { return stan::math::cos(p); });
      one_unary_function("cosh", [](const auto& p) { return stan::math::cosh(p); });
      one_unary_function("digamma", [](const auto& p) { return stan::math::digamma(p); });
      one_unary_function("erf", [](const auto& p) { return stan::math::erf(p); });
      one_unary_function("erfc", [](const auto& p) { return stan::math::erfc(p); });
      one_unary_function("exp", [](const auto& p) { return stan::math::exp(p); });
      one_unary_function("exp2", [](const auto& p) { return stan::math::exp2(p); });
      one_unary_function("expm1", [](const auto& p) { return stan::math::expm1(p); });
      one_unary_function("inv_cloglog", [](const auto& p) { return stan::math::inv_cloglog(p); });
      one_unary_function("inv_logit", [](const auto& p) { return stan::math::inv_logit(p); });
      one_unary_function("lgamma", [](const auto& p) { return stan::math::lgamma(p); });
      one_unary_function("log1m", [](const auto& p) { return stan::math::log1m(p); });
      one_unary_function("log1m_inv_logit", [](const auto& p) { return stan::math::log1m_inv_logit(p); });
      one_unary_function("log1p", [](const auto& p) { return stan::math::log1p(p); });
      one_unary_function("log1p_exp", [](const auto& p) { return stan::math::log1p_exp(p); });
      one_unary_function("log_inv_logit", [](const auto& p) { return stan::math::log_inv_logit(p); });
      one_unary_function("Phi", [](const auto& p) { return stan::math::Phi(p); });
      one_unary_function("Phi_approx", [](const auto& p) { return stan::math::Phi_approx(p); });
      one_unary_function("sin", [](const auto& p) { return stan::math::sin(p); });
      one_unary_function("sinh", [](const auto& p) { return stan::math::sinh(p); });
      one_unary_function("square", [](const auto& p) { return stan::math::square(p); });
      one_unary_function("tan", [](const auto& p) { return stan::math::tan(p); });
      one_unary_function("tanh", [](const auto& p) { return stan::math::tanh(p); });
      one_unary_function("tgamma", [](const auto& p) { return stan::math::tgamma(p); });
      //// (every binary function of Stan Math, one case each: Stan's own vectorised call on the two halves of the
      ////  parameter vars, v = p[0, n) and w = p[n, 2n), seen in place through maps (no copy), then summed; a function
      ////  defined only for positive arguments takes exp() of the half, and one that needs its first argument larger
      ////  takes v + 1, so every case is inside its domain)
      auto one_binary_function = [&](const char* name_of_the_function, auto&& the_function) {
            const int f = check_a_case(name_of_the_function, number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> v(p.data(), n);
                      const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> w(p.data() + n, n);
                      return stan::math::var_value<double>(stan::math::sum(the_function(v, w)));
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", name_of_the_function);
      };
      one_binary_function("fmax", [](const auto& v, const auto& w) { return stan::math::fmax(v, w); });
      one_binary_function("fmin", [](const auto& v, const auto& w) { return stan::math::fmin(v, w); });
      one_binary_function("atan2", [](const auto& v, const auto& w) { return stan::math::atan2(v, w); });
      one_binary_function("hypot", [](const auto& v, const auto& w) { return stan::math::hypot(v, w); });
      one_binary_function("fdim", [](const auto& v, const auto& w) { return stan::math::fdim(v, w); });
      one_binary_function("fmod", [](const auto& v, const auto& w) { return stan::math::fmod(v, stan::math::exp(w)); });
      one_binary_function("pow", [](const auto& v, const auto& w) { return stan::math::pow(stan::math::exp(v), w); });
      one_binary_function("log_diff_exp", [](const auto& v, const auto& w) { return stan::math::log_diff_exp(stan::math::add(v, 1.0), w); });
      one_binary_function("log_inv_logit_diff", [](const auto& v, const auto& w) { return stan::math::log_inv_logit_diff(stan::math::add(v, 1.0), w); });
      one_binary_function("lbeta", [](const auto& v, const auto& w) { return stan::math::lbeta(stan::math::exp(v), stan::math::exp(w)); });
      one_binary_function("beta", [](const auto& v, const auto& w) { return stan::math::beta(stan::math::exp(v), stan::math::exp(w)); });
      one_binary_function("owens_t", [](const auto& v, const auto& w) { return stan::math::owens_t(v, w); });
      one_binary_function("gamma_p", [](const auto& v, const auto& w) { return stan::math::gamma_p(stan::math::exp(v), stan::math::exp(w)); });
      one_binary_function("gamma_q", [](const auto& v, const auto& w) { return stan::math::gamma_q(stan::math::exp(v), stan::math::exp(w)); });
      one_binary_function("log_falling_factorial", [](const auto& v, const auto& w) { return stan::math::log_falling_factorial(stan::math::add(stan::math::exp(v), 2.0), stan::math::exp(w)); });
      one_binary_function("log_rising_factorial", [](const auto& v, const auto& w) { return stan::math::log_rising_factorial(stan::math::exp(v), stan::math::exp(w)); });
      one_binary_function("lmultiply", [](const auto& v, const auto& w) { return stan::math::lmultiply(stan::math::exp(v), w); });
      one_binary_function("multiply_log", [](const auto& v, const auto& w) { return stan::math::multiply_log(stan::math::exp(v), w); });
      {
            //// (normal_id_glm_lpdf: y and x data, alpha, 5 betas and sigma vars, the first 7 parameters; x is n rows of
            ////  5 predictors seen in place over the numbers of theta, column j starting at theta[j], nothing made)
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_of_the_glm(
                theta.data(), n, 5, Eigen::OuterStride<>(1));
            const int f = check_a_case("normal_id_glm_lpdf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      const Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>> beta(p.data() + 1, 5);
                      return stan::math::var_value<double>(
                          stan::math::normal_id_glm_lpdf(xd, x_of_the_glm, p[0], beta, stan::math::exp(p[6])));
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", "normal_id_glm_lpdf");
      }
      //// (the densities of agent 1, one case each: the data xd and the parameter vars seen in place through maps, no
      ////  copy; a scalar var operand is p[n] or p[n + 1] made positive where its density needs it, so a vector
      ////  partial per row and a scalar partial added up across the chunks are both checked; every value is chosen
      ////  to stay well inside the range of a double at n = 10000, so the values compared are not 0 or infinite)
      //// (the plain form: the vector is p itself, the harness's std::vector of the 2n parameter vars, made before the
      ////  case (a plain operand: nothing made here); the other operands one var each, p[0] and p[1] made positive
      ////  where the density needs it, so a vector partial per row and a scalar partial added up are both checked)
      auto one_density_of_agent_1 = [&](const char* name_of_the_case, auto&& the_density) {
            const int f = check_a_case(name_of_the_case, number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      return stan::math::var_value<double>(the_density(p));
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", name_of_the_case);
      };
      //// (the read form: the vector read through the deserializer as a model reads its parameters (NicoStan's
      ////  nuisance block in the chunked build); the block holds n values, so the other operands are numbers)
      auto one_density_of_agent_1_read = [&](const char* name_of_the_case, auto&& the_density) {
            const int f = check_a_case(name_of_the_case, number_of_rows, theta,
                [&](deserializer_of_vars& in) {
                      return stan::math::var_value<double>(the_density(
                          in.template read<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(n)));
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", name_of_the_case);
      };
      //// (normal_lpdf: y one number, mu the 2n vars, sigma one var)
      one_density_of_agent_1("agent_1_normal_lpdf", [&](const auto& p) {
            return stan::math::normal_lpdf(0.4, p, stan::math::exp(p[0]));
      });
      //// (normal_cdf: y the 2n vars, mu one var 6 below them, sigma 1.5; each cdf is near 1 - 3e-5)
      one_density_of_agent_1("agent_1_normal_cdf", [&](const auto& p) {
            return stan::math::normal_cdf(p, p[0] - 6.0, 1.5);
      });
      //// (normal_lccdf and normal_lcdf: y one number, mu the 2n vars, sigma one var)
      one_density_of_agent_1("agent_1_normal_lccdf", [&](const auto& p) {
            return stan::math::normal_lccdf(0.4, p, stan::math::exp(p[0]));
      });
      one_density_of_agent_1("agent_1_normal_lcdf", [&](const auto& p) {
            return stan::math::normal_lcdf(0.4, p, stan::math::exp(p[0]));
      });
      //// (pareto_cdf: y the data xd (at least 0.1), y_min one var (at most 0.068), alpha one var near 20, so each Pn
      ////  is near 1; no vector of vars, as one read from the parameters would be negative)
      one_density_of_agent_1("agent_1_pareto_cdf", [&](const auto& p) {
            return stan::math::pareto_cdf(xd, 0.05 * stan::math::exp(p[0]), 20.0 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1_read("agent_1_normal_lpdf_read", [&](const auto& v) {
            return stan::math::normal_lpdf(xd, v, 1.5);
      });
      one_density_of_agent_1_read("agent_1_normal_cdf_read", [&](const auto& v) {
            return stan::math::normal_cdf(v, -6.0, 1.5);
      });
      one_density_of_agent_1_read("agent_1_normal_lccdf_read", [&](const auto& v) {
            return stan::math::normal_lccdf(xd, v, 1.5);
      });
      one_density_of_agent_1_read("agent_1_normal_lcdf_read", [&](const auto& v) {
            return stan::math::normal_lcdf(xd, v, 1.5);
      });
      //// (files 6-10. pareto_lccdf: y the data xd, y_min and alpha one var each, as pareto_cdf)
      one_density_of_agent_1("agent_1_pareto_lccdf", [&](const auto& p) {
            return stan::math::pareto_lccdf(xd, 0.05 * stan::math::exp(p[0]), 20.0 * stan::math::exp(p[1]));
      });
      //// (neg_binomial_2_lpmf and neg_binomial_lpmf: the counts ns (n of them, 0 to 4), the two positive parameters
      ////  one var each; a vector of vars read from the parameters would not be positive)
      one_density_of_agent_1("agent_1_neg_binomial_2_lpmf", [&](const auto& p) {
            return stan::math::neg_binomial_2_lpmf(ns, 2.0 * stan::math::exp(p[0]), 3.0 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_lpmf", [&](const auto& p) {
            return stan::math::neg_binomial_lpmf(ns, 2.0 * stan::math::exp(p[0]), 1.5 * stan::math::exp(p[1]));
      });
      //// (neg_binomial_2_log_lpmf: one count, eta the 2n vars, phi one var; and eta read as a model reads it)
      one_density_of_agent_1("agent_1_neg_binomial_2_log_lpmf", [&](const auto& p) {
            return stan::math::neg_binomial_2_log_lpmf(3, p, 2.0 * stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_log_lpmf_read", [&](const auto& v) {
            return stan::math::neg_binomial_2_log_lpmf(ns, v, 2.0);
      });
      //// (prod: the 2n vars as they are, and a vector read as a model reads it; every value here lies in (-0.3, 0.3), so
      ////  the product of n or more underflows to 0 in both builds: these cases show the route, not the partials)
      one_density_of_agent_1("agent_1_prod", [&](const auto& p) {
            return stan::math::prod(p);
      });
      one_density_of_agent_1_read("agent_1_prod_read", [&](const auto& v) {
            return stan::math::prod(v);
      });
      //// (neg_binomial_2_cdf: the counts ts (n of them, each 6), mu one var near 0.5 and phi one var, so each cdf is
      ////  near 1 and the product of n stays well inside a double)
      one_density_of_agent_1("agent_1_neg_binomial_2_cdf", [&](const auto& p) {
            return stan::math::neg_binomial_2_cdf(ts, 0.5 * stan::math::exp(p[0]), 3.0 * stan::math::exp(p[1]));
      });
      //// (files 11-15, the counted cdfs of the negative binomials, three cases each. "_scalars": the counts ns (ts for
      ////  the cdf, whose product of n rows must stay inside a double), the two positive parameters one var each, so a
      ////  scalar partial added up across the chunks checks every row's maths. "_throws": one count and the first
      ////  parameter the 2n parameter vars as they are (a plain vector of vars, half of them negative), so the column
      ////  is filled chunk by chunk and Stan's own check throws its own message, row and value named. "_read_throws":
      ////  the same with the first parameter read as a model reads it, its rows read from the nuisance block)
      one_density_of_agent_1("agent_1_neg_binomial_2_lccdf_scalars", [&](const auto& p) {
            return stan::math::neg_binomial_2_lccdf(ns, 2.0 * stan::math::exp(p[0]), 3.0 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_2_lccdf_throws", [&](const auto& p) {
            return stan::math::neg_binomial_2_lccdf(3, p, 3.0 * stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_lccdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_2_lccdf(ns, v, 3.0);
      });
      //// (the throw paths of agent 1's ten files, each with a read whose negative rows fail Stan's check, so Stan's
      ////  message is made from a row of the read, where value_of was refused before)
      one_density_of_agent_1_read("agent_1_normal_lpdf_read_throws", [&](const auto& v) {
            return stan::math::normal_lpdf(0.4, 0.0, v);
      });
      one_density_of_agent_1_read("agent_1_normal_cdf_read_throws", [&](const auto& v) {
            return stan::math::normal_cdf(0.4, 0.0, v);
      });
      one_density_of_agent_1_read("agent_1_normal_lcdf_read_throws", [&](const auto& v) {
            return stan::math::normal_lcdf(0.4, 0.0, v);
      });
      one_density_of_agent_1_read("agent_1_normal_lccdf_read_throws", [&](const auto& v) {
            return stan::math::normal_lccdf(0.4, 0.0, v);
      });
      one_density_of_agent_1_read("agent_1_pareto_cdf_read_throws", [&](const auto& v) {
            return stan::math::pareto_cdf(v, 0.5, 2.0);
      });
      one_density_of_agent_1_read("agent_1_pareto_lccdf_read_throws", [&](const auto& v) {
            return stan::math::pareto_lccdf(v, 0.5, 2.0);
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_lpmf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_2_lpmf(ns, v, 3.0);
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_log_lpmf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_2_log_lpmf(ns, 0.3, v);
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_lpmf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_lpmf(ns, v, 1.5);
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_cdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_2_cdf(ns, v, 3.0);
      });
      one_density_of_agent_1("agent_1_neg_binomial_2_lcdf_scalars", [&](const auto& p) {
            return stan::math::neg_binomial_2_lcdf(ns, 2.0 * stan::math::exp(p[0]), 3.0 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_2_lcdf_throws", [&](const auto& p) {
            return stan::math::neg_binomial_2_lcdf(3, p, 3.0 * stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_lcdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_2_lcdf(ns, v, 3.0);
      });
      one_density_of_agent_1("agent_1_neg_binomial_cdf_scalars", [&](const auto& p) {
            return stan::math::neg_binomial_cdf(ts, 3.0 * stan::math::exp(p[0]), 6.0 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_cdf_throws", [&](const auto& p) {
            return stan::math::neg_binomial_cdf(3, p, 6.0 * stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_cdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_cdf(ts, v, 6.0);
      });
      one_density_of_agent_1("agent_1_neg_binomial_lccdf_scalars", [&](const auto& p) {
            return stan::math::neg_binomial_lccdf(ns, 2.0 * stan::math::exp(p[0]), 1.5 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_lccdf_throws", [&](const auto& p) {
            return stan::math::neg_binomial_lccdf(3, 2.0 * stan::math::exp(p[0]), p);
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_lccdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_lccdf(ns, 2.0, v);
      });
      one_density_of_agent_1("agent_1_neg_binomial_lcdf_scalars", [&](const auto& p) {
            return stan::math::neg_binomial_lcdf(ns, 2.0 * stan::math::exp(p[0]), 1.5 * stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_neg_binomial_lcdf_throws", [&](const auto& p) {
            return stan::math::neg_binomial_lcdf(3, p, 1.5 * stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_lcdf_read_throws", [&](const auto& v) {
            return stan::math::neg_binomial_lcdf(ns, 2.0, v);
      });
      //// (files 16-19. normal_sufficient_lpdf: y_bar the 2n vars with mu and sigma one var each; mu the 2n vars; and mu
      ////  read as a model reads it, the counts ts)
      one_density_of_agent_1("agent_1_normal_sufficient_lpdf_y", [&](const auto& p) {
            return stan::math::normal_sufficient_lpdf(p, 0.5, 4, 0.1 * p[0], stan::math::exp(p[1]));
      });
      one_density_of_agent_1("agent_1_normal_sufficient_lpdf_mu", [&](const auto& p) {
            return stan::math::normal_sufficient_lpdf(0.1, 0.5, 4, p, stan::math::exp(p[0]));
      });
      one_density_of_agent_1_read("agent_1_normal_sufficient_lpdf_read", [&](const auto& v) {
            return stan::math::normal_sufficient_lpdf(xd, 0.5, ts, v, 1.3);
      });
      //// (multinomial_lpmf: the counts ns over n categories, theta Stan's softmax of the first n parameter vars; and
      ////  theta read as a model reads it, not a simplex, so Stan's own simplex message is thrown)
      one_density_of_agent_1("agent_1_multinomial_lpmf_softmax", [&](const auto& p) {
            return stan::math::multinomial_lpmf(
                ns, stan::math::softmax(Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, -1, 1>>(p.data(), n)));
      });
      one_density_of_agent_1_read("agent_1_multinomial_lpmf_read_throws", [&](const auto& v) {
            return stan::math::multinomial_lpmf(ns, v);
      });
      //// (ordered_logistic_lpmf and ordered_probit_lpmf, K = 4: the categories ks (1 to 4) with the locations read as
      ////  a model reads them and the data cuts; the data xd as locations with three cutpoint vars (a column of a size
      ////  fixed at 3); and one category for the 2n parameter vars as locations with the three cutpoint vars, the two
      ////  lengths)
      using three_vars = Eigen::Matrix<stan::math::var_value<double>, 3, 1>;
      one_density_of_agent_1_read("agent_1_ordered_logistic_lpmf_read", [&](const auto& v) {
            return stan::math::ordered_logistic_lpmf(ks, v, cuts);
      });
      one_density_of_agent_1("agent_1_ordered_logistic_lpmf_cut_vars", [&](const auto& p) {
            return stan::math::ordered_logistic_lpmf(ks, xd, (three_vars() << p[0] - 1.0, p[1], p[2] + 1.0).finished());
      });
      one_density_of_agent_1("agent_1_ordered_logistic_lpmf_both", [&](const auto& p) {
            return stan::math::ordered_logistic_lpmf(2, p, (three_vars() << p[0] - 1.0, p[1], p[2] + 1.0).finished());
      });
      one_density_of_agent_1_read("agent_1_ordered_probit_lpmf_read", [&](const auto& v) {
            return stan::math::ordered_probit_lpmf(ks, v, cuts);
      });
      one_density_of_agent_1("agent_1_ordered_probit_lpmf_cut_vars", [&](const auto& p) {
            return stan::math::ordered_probit_lpmf(ks, xd, (three_vars() << p[0] - 1.0, p[1], p[2] + 1.0).finished());
      });
      one_density_of_agent_1("agent_1_ordered_probit_lpmf_both", [&](const auto& p) {
            return stan::math::ordered_probit_lpmf(2, p, (three_vars() << p[0] - 1.0, p[1], p[2] + 1.0).finished());
      });
      //// (the two GLMs: x is n rows of 5 predictors seen in place over the numbers of theta, as normal_id_glm_lpdf's
      ////  case sees them; beta five vars (a column of a size fixed at 5) or five numbers. neg_binomial_2_log_glm_lpmf:
      ////  the counts ns, alpha and phi one var each with beta's vars; and alpha read as a model reads it with beta's
      ////  numbers and phi 3. ordered_logistic_glm_lpmf: the categories ks with beta's vars and three cutpoint vars)
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_of_the_glms(
          theta.data(), n, 5, Eigen::OuterStride<>(1));
      using five_vars = Eigen::Matrix<stan::math::var_value<double>, 5, 1>;
      const Eigen::Matrix<double, 5, 1> five_numbers = (Eigen::Matrix<double, 5, 1>() << 0.1, -0.2, 0.3, -0.1, 0.2).finished();
      one_density_of_agent_1("agent_1_neg_binomial_2_log_glm_lpmf", [&](const auto& p) {
            return stan::math::neg_binomial_2_log_glm_lpmf(
                ns, x_of_the_glms, p[0], (five_vars() << p[1], p[2], p[3], p[4], p[5]).finished(),
                2.0 * stan::math::exp(p[6]));
      });
      one_density_of_agent_1_read("agent_1_neg_binomial_2_log_glm_lpmf_read", [&](const auto& v) {
            return stan::math::neg_binomial_2_log_glm_lpmf(ns, x_of_the_glms, v, five_numbers, 3.0);
      });
      //// (multi_normal_cholesky_lpdf, K = 3, every operand read as a model reads its parameters: "_read" y and mu each an
      ////  array of N = (n - 6) / 6 vectors of three vars, L lower triangular from six scalar vars, its diagonal exp of
      ////  three of them; "_one_mu" y an array of N = (n - 9) / 3 vectors with one mu of three vars and the same L)
      using three_by_three_vars = Eigen::Matrix<stan::math::var_value<double>, 3, 3>;
      failures += check_a_case("agent_1_multi_normal_cholesky_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 6) / 6;
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto a = in.template read<stan::math::vector_v>(6);
                const three_by_three_vars L = (three_by_three_vars() << stan::math::exp(a.coeff(0)), 0, 0, a.coeff(1),
                                               stan::math::exp(a.coeff(2)), 0, a.coeff(3), a.coeff(4),
                                               stan::math::exp(a.coeff(5))).finished();
                return stan::math::var_value<double>(stan::math::multi_normal_cholesky_lpdf(y, mu, L));
          });
      failures += check_a_case("agent_1_multi_normal_cholesky_lpdf_one_mu", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 9) / 3;
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<stan::math::vector_v>(3);
                const auto a = in.template read<stan::math::vector_v>(6);
                const three_by_three_vars L = (three_by_three_vars() << stan::math::exp(a.coeff(0)), 0, 0, a.coeff(1),
                                               stan::math::exp(a.coeff(2)), 0, a.coeff(3), a.coeff(4),
                                               stan::math::exp(a.coeff(5))).finished();
                return stan::math::var_value<double>(stan::math::multi_normal_cholesky_lpdf(y, mu, L));
          });
      //// (the densities taking a K x K covariance or precision: a 3 x 3 lower factor L from 6 reads, as above, and the
      ////  matrix L L', made element by element so it is exactly symmetric)
      auto factor_of_three_reads = [&](const auto& a) {
            return (three_by_three_vars() << stan::math::exp(a.coeff(0)), 0, 0, a.coeff(1), stan::math::exp(a.coeff(2)), 0,
                    a.coeff(3), a.coeff(4), stan::math::exp(a.coeff(5))).finished();
      };
      auto lower_times_its_transpose = [&](const three_by_three_vars& L) {
            three_by_three_vars S;
            for (int r = 0; r < 3; r++) {
                  for (int c = 0; c < 3; c++) {
                        stan::math::var_value<double> s = 0.0;
                        for (int k = 0; k <= std::min(r, c); k++) s += L.coeff(r, k) * L.coeff(c, k);
                        S.coeffRef(r, c) = s;
                  }
            }
            return S;
      };
      failures += check_a_case("agent_1_multi_normal_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 6) / 6;
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const three_by_three_vars Sigma = lower_times_its_transpose(factor_of_three_reads(in.template read<stan::math::vector_v>(6)));
                return stan::math::var_value<double>(stan::math::multi_normal_lpdf(y, mu, Sigma));
          });
      failures += check_a_case("agent_1_multi_normal_lpdf_one_mu", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 9) / 3;
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<stan::math::vector_v>(3);
                const three_by_three_vars Sigma = lower_times_its_transpose(factor_of_three_reads(in.template read<stan::math::vector_v>(6)));
                return stan::math::var_value<double>(stan::math::multi_normal_lpdf(y, mu, Sigma));
          });
      failures += check_a_case("agent_1_multi_normal_prec_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                //// (the 3 x 3 precision is Stan's multiply_lower_tri_self_transpose of a 3 x 3 read, 9 vars: stock Stan's
                ////  LDLT of a fixed 3 x 3 recurses without end in Eigen's evalTo, so the matrix is the read's own size)
                const int N_obs = (n - 9) / 6;
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto Omega = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(3, 3))));
                return stan::math::var_value<double>(stan::math::multi_normal_prec_lpdf(y, mu, Omega));
          });
      failures += check_a_case("agent_1_multi_student_t_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 10) / 6;
                const stan::math::var_value<double> nu = 2.0 + stan::math::exp(in.template read<stan::math::var_value<double>>());
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto Sigma = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(3, 3))));
                return stan::math::var_value<double>(stan::math::multi_student_t_lpdf(y, nu, mu, Sigma));
          });
      failures += check_a_case("agent_1_multi_student_t_lpdf_one_mu", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 13) / 3;
                const stan::math::var_value<double> nu = 2.0 + stan::math::exp(in.template read<stan::math::var_value<double>>());
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<stan::math::vector_v>(3);
                const auto Sigma = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(3, 3))));
                return stan::math::var_value<double>(stan::math::multi_student_t_lpdf(y, nu, mu, Sigma));
          });
      failures += check_a_case("agent_1_multi_student_t_cholesky_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int N_obs = (n - 7) / 6;
                const stan::math::var_value<double> nu = 2.0 + stan::math::exp(in.template read<stan::math::var_value<double>>());
                const auto y = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const auto mu = in.template read<std::vector<stan::math::vector_v>>(N_obs, 3);
                const three_by_three_vars L = factor_of_three_reads(in.template read<stan::math::vector_v>(6));
                return stan::math::var_value<double>(stan::math::multi_student_t_cholesky_lpdf(y, nu, mu, L));
          });
      //// (the matrix densities: N_gp = floor(sqrt(n)) columns, an N_gp x N_gp Cholesky factor from Stan's own
      ////  cholesky_factor_cov read (N_gp (N_gp + 1) / 2 reads), 2 rows of y, w two vars)
      const int N_gp = static_cast<int>(std::floor(std::sqrt(static_cast<double>(n))));
#ifdef NICOSTAN_CASES_OF_ROWS_OUTSIDE_OPEN_ROWS_BATCH_2
      //// (open rows batch 2: multi_gp_cholesky_lpdf, multi_gp_lpdf and matrix_normal_prec_lpdf are not rows of this
      ////  batch and their headers in open_rows_tree_2 do not compile with these cases (to_ref.hpp:32 inside
      ////  multi_gp_lpdf.hpp:56); left here, never defined, so never compiled)
      failures += check_a_case("agent_1_multi_gp_cholesky_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                stan::math::var_value<double> lp_of_the_reads = 0.0;
                const auto y = stan::math::eval(in.template read<stan::math::matrix_v>(2, N_gp));
                //// (Stan's eval of each read, as a model's assignment makes it: a plain matrix, never an expression over a
                ////  temporary)
                const auto L = stan::math::eval(
                    in.template read_constrain_cholesky_factor_cov<stan::math::matrix_v, false>(lp_of_the_reads, N_gp,
                                                                                               N_gp));
                //// (w two numbers: stock Stan's sum(log(w)) of a fixed 2 x 1 of vars keeps a pointer into a temporary and
                ////  crashes)
                const Eigen::Matrix<double, 2, 1> w = (Eigen::Matrix<double, 2, 1>() << 1.5, 0.7).finished();
                return stan::math::var_value<double>(stan::math::multi_gp_cholesky_lpdf(y, L, w));
          });
      failures += check_a_case("agent_1_multi_gp_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                stan::math::var_value<double> lp_of_the_reads = 0.0;
                const auto y = stan::math::eval(in.template read<stan::math::matrix_v>(2, N_gp));
                //// (the kernel Stan's own cov_matrix read of N_gp + N_gp (N_gp - 1) / 2 values: the engine refuses
                ////  multiply_lower_tri_self_transpose of an N_gp x N_gp matrix of vars)
                const auto Sigma = stan::math::eval(
                    in.template read_constrain_cov_matrix<stan::math::matrix_v, false>(lp_of_the_reads, N_gp));
                const Eigen::Matrix<double, 2, 1> w = (Eigen::Matrix<double, 2, 1>() << 1.5, 0.7).finished();
                return stan::math::var_value<double>(stan::math::multi_gp_lpdf(y, Sigma, w));
          });
      //// (multi_gp_lpdf with a 7 x 7 kernel of vars, 49 elements, which the engine makes with Stan's
      ////  multiply_lower_tri_self_transpose, (n - 49) / 8 rows of y, and w Stan's exp of as many reads)
      failures += check_a_case("agent_1_multi_gp_lpdf_small_kernel", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const int K_rows = (n - 49) / 8;
                const auto y = stan::math::eval(in.template read<stan::math::matrix_v>(K_rows, 7));
                const auto Sigma = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(7, 7))));
                const auto w = stan::math::eval(stan::math::exp(in.template read<stan::math::vector_v>(K_rows)));
                return stan::math::var_value<double>(stan::math::multi_gp_lpdf(y, Sigma, w));
          });
      failures += check_a_case("agent_1_matrix_normal_prec_lpdf_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                stan::math::var_value<double> lp_of_the_reads = 0.0;
                const auto y = stan::math::eval(in.template read<stan::math::matrix_v>(N_gp, 3));
                const auto Mu = stan::math::eval(in.template read<stan::math::matrix_v>(N_gp, 3));
                //// (the kernel Stan's own cov_matrix read of N_gp + N_gp (N_gp - 1) / 2 values: the engine refuses
                ////  multiply_lower_tri_self_transpose of an N_gp x N_gp matrix of vars)
                const auto Sigma = stan::math::eval(
                    in.template read_constrain_cov_matrix<stan::math::matrix_v, false>(lp_of_the_reads, N_gp));
                const auto D = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(3, 3))));
                return stan::math::var_value<double>(stan::math::matrix_normal_prec_lpdf(y, Mu, Sigma, D));
          });
#endif
      //// (multinomial_lpmf on a valid simplex of n, Stan's own simplex read of n - 1 values, and the n counts ns)
      failures += check_a_case("agent_1_multinomial_lpmf_simplex_read", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                stan::math::var_value<double> lp_of_the_reads = 0.0;
                const auto simplex = stan::math::eval(
                    in.template read_constrain_simplex<stan::math::vector_v, false>(lp_of_the_reads, n));
                return stan::math::var_value<double>(stan::math::multinomial_lpmf(ns, simplex));
          });
      //// ---- open rows batch 2 (25 Nov): cases whose columns of vars pass Stan's checks (agent 1 had the throw cases
      ////  and the scalar cases for these files: here the parameters are read shifted to [1.7, 2.3]), the multivariate
      ////  densities on one observation (the route taken by the call's total element count, 2 K + K K = 80 for
      ////  K = 8), normal_id_glm_lpdf, ordered_logistic_lpmf (its header wired in this tree), and the rngs (their
      ////  draws from one seed, summed i + 1 times draw i into the value; the gradient is zero). No input is made here
      ////  but the reads.
      one_density_of_agent_1_read("b2_neg_binomial_2_lccdf_read_positive", [&](const auto& v) {
            return stan::math::neg_binomial_2_lccdf(ns, v, v);
      });
      one_density_of_agent_1_read("b2_neg_binomial_2_lcdf_read_positive", [&](const auto& v) {
            return stan::math::neg_binomial_2_lcdf(ns, v, v);
      });
      one_density_of_agent_1_read("b2_neg_binomial_cdf_read_positive", [&](const auto& v) {
            return stan::math::neg_binomial_cdf(ts, v, v);
      });
      one_density_of_agent_1_read("b2_neg_binomial_lccdf_read_positive", [&](const auto& v) {
            return stan::math::neg_binomial_lccdf(ns, v, v);
      });
      one_density_of_agent_1_read("b2_neg_binomial_lcdf_read_positive", [&](const auto& v) {
            return stan::math::neg_binomial_lcdf(ns, v, v);
      });
      one_density_of_agent_1_read("b2_ordered_logistic_lpmf_read", [&](const auto& v) {
            return stan::math::ordered_logistic_lpmf(ks, v, cuts);
      });
      one_density_of_agent_1("b2_normal_id_glm_lpdf", [&](const auto& p) {
            return stan::math::normal_id_glm_lpdf(xd, x_of_the_glms, p[0],
                                                  (five_vars() << p[1], p[2], p[3], p[4], p[5]).finished(),
                                                  stan::math::exp(p[6]));
      });
      one_density_of_agent_1_read("b2_normal_id_glm_lpdf_read", [&](const auto& v) {
            return stan::math::normal_id_glm_lpdf(xd, x_of_the_glms, v, five_numbers, 1.3);
      });
      failures += check_a_case("b2_multi_normal_prec_lpdf_one_observation", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                //// (K = 7, so the input's multiply_lower_tri_self_transpose is 49 elements, under min(50, chunk_size):
                ////  at K = 8 its 64 elements stopped the input with its own named error before the density ran; the
                ////  density's total element count 2 K + K K = 63 still takes the route)
                const auto y = in.template read<stan::math::vector_v>(7);
                const auto mu = in.template read<stan::math::vector_v>(7);
                const auto Omega = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(7, 7))));
                return stan::math::var_value<double>(stan::math::multi_normal_prec_lpdf(y, mu, Omega));
          });
      failures += check_a_case("b2_multi_student_t_lpdf_one_observation", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                const stan::math::var_value<double> nu = 2.0 + stan::math::exp(in.template read<stan::math::var_value<double>>());
                //// (K = 7, as the case above)
                const auto y = in.template read<stan::math::vector_v>(7);
                const auto mu = in.template read<stan::math::vector_v>(7);
                const auto Sigma = stan::math::eval(
                    stan::math::multiply_lower_tri_self_transpose(stan::math::eval(in.template read<stan::math::matrix_v>(7, 7))));
                return stan::math::var_value<double>(stan::math::multi_student_t_lpdf(y, nu, mu, Sigma));
          });
      failures += check_a_case("b2_multi_student_t_cholesky_lpdf_one_observation", number_of_rows, theta,
          [&](deserializer_of_vars& in) {
                stan::math::var_value<double> lp_of_the_reads = 0.0;
                const stan::math::var_value<double> nu = 2.0 + stan::math::exp(in.template read<stan::math::var_value<double>>());
                const auto y = in.template read<stan::math::vector_v>(8);
                const auto mu = in.template read<stan::math::vector_v>(8);
                const auto L = stan::math::eval(
                    in.template read_constrain_cholesky_factor_cov<stan::math::matrix_v, false>(lp_of_the_reads, 8, 8));
                return stan::math::var_value<double>(stan::math::multi_student_t_cholesky_lpdf(y, nu, mu, L));
          });
      auto draws_summed = [](const auto& draws) {
            double s = 0.0;
            for (std::size_t i = 0; i < draws.size(); i++) s += static_cast<double>(i + 1) * static_cast<double>(draws[i]);
            return s;
      };
      auto one_rng_of_batch_2 = [&](const char* name_of_the_case, auto&& the_draws) {
            failures += check_a_case(name_of_the_case, number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      boost::ecuyer1988 rng(1234);
                      return stan::math::var_value<double>(0.0 * p[0] + the_draws(rng));
                });
      };
      one_rng_of_batch_2("b2_normal_rng", [&](auto& rng) { return draws_summed(stan::math::normal_rng(xd, 1.3, rng)); });
      one_rng_of_batch_2("b2_neg_binomial_rng",
                         [&](auto& rng) { return draws_summed(stan::math::neg_binomial_rng(xd, 1.5, rng)); });
      one_rng_of_batch_2("b2_neg_binomial_2_rng",
                         [&](auto& rng) { return draws_summed(stan::math::neg_binomial_2_rng(xd, 3.0, rng)); });
      one_rng_of_batch_2("b2_neg_binomial_2_log_rng",
                         [&](auto& rng) { return draws_summed(stan::math::neg_binomial_2_log_rng(xd, 3.0, rng)); });
      one_rng_of_batch_2("b2_multinomial_rng", [&](auto& rng) {
            return draws_summed(stan::math::multinomial_rng(stan::math::softmax(xd), 10 * n, rng));
      });
      one_rng_of_batch_2("b2_multinomial_logit_rng",
                         [&](auto& rng) { return draws_summed(stan::math::multinomial_logit_rng(xd, 10 * n, rng)); });
      one_rng_of_batch_2("b2_ordered_logistic_rng", [&](auto& rng) {
            double s = 0.0;
            for (int i = 0; i < n; i++) s += static_cast<double>(i + 1) * stan::math::ordered_logistic_rng(xd.coeff(i), cuts, rng);
            return s;
      });
      one_density_of_agent_1("agent_1_ordered_logistic_glm_lpmf", [&](const auto& p) {
            return stan::math::ordered_logistic_glm_lpmf(
                ks, x_of_the_glms, (five_vars() << p[1], p[2], p[3], p[4], p[5]).finished(),
                (three_vars() << p[0] - 1.0, p[6], p[7] + 1.0).finished());
      });
      //// (the functions with an integer argument, which Stan does not vectorise: Stan's own scalar call on each of the
      ////  first n parameter vars, added into one var)
      auto one_function_with_an_integer = [&](const char* name_of_the_function, auto&& the_function) {
            const int f = check_a_case(name_of_the_function, number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      stan::math::var_value<double> total = 0.0;
                      for (int i = 0; i < n; i++) {
                            total += the_function(p[i]);
                      }
                      return total;
                });
            failures += f;
            if (f) std::printf("FAILED_FUNCTION\t%s\n", name_of_the_function);
      };
      one_function_with_an_integer("ldexp", [](const auto& x) { return stan::math::ldexp(x, 3); });
      one_function_with_an_integer("rising_factorial", [](const auto& x) { return stan::math::rising_factorial(stan::math::exp(x) + 1.0, 3); });
      one_function_with_an_integer("lmgamma", [](const auto& x) { return stan::math::lmgamma(3, stan::math::exp(x) + 2.0); });
      one_function_with_an_integer("modified_bessel_first_kind", [](const auto& x) { return stan::math::modified_bessel_first_kind(1, stan::math::exp(x)); });
      one_function_with_an_integer("modified_bessel_second_kind", [](const auto& x) { return stan::math::modified_bessel_second_kind(1, stan::math::exp(x)); });
      one_binary_function("log_modified_bessel_first_kind",[](const auto& v, const auto& w) { return stan::math::log_modified_bessel_first_kind(stan::math::exp(v), stan::math::exp(w)); });
      {
            const int f = check_a_case("sort_asc_then_dot", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(stan::math::sort_asc(v), xd));
                });
            failures += f;
            if (f) failed.push_back("sort_asc_then_dot");
      }
      {
            const int f = check_a_case("sort_desc_then_dot", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(stan::math::sort_desc(v), xd));
                });
            failures += f;
            if (f) failed.push_back("sort_desc_then_dot");
      }
      {
            const int f = check_a_case("reverse_then_dot", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(stan::math::reverse(v), xd));
                });
            failures += f;
            if (f) failed.push_back("reverse_then_dot");
      }
      {
            const int f = check_a_case("head_then_sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::head(v, 100)));
                });
            failures += f;
            if (f) failed.push_back("head_then_sum");
      }
      {
            const int f = check_a_case("segment_then_sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::segment(v, 5, 100)));
                });
            failures += f;
            if (f) failed.push_back("segment_then_sum");
      }
      {
            const int f = check_a_case("append_row_then_sum", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::append_row(v, w)));
                });
            failures += f;
            if (f) failed.push_back("append_row_then_sum");
      }
      {
            const int f = check_a_case("normal_lpdf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::normal_lpdf(xd, v, 1.5));
                });
            failures += f;
            if (f) failed.push_back("normal_lpdf");
      }
      {
            const int f = check_a_case("student_t_lpdf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::student_t_lpdf(xd, 4.0, v, 1.5));
                });
            failures += f;
            if (f) failed.push_back("student_t_lpdf");
      }
      {
            const int f = check_a_case("dirichlet_lpdf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dirichlet_lpdf(stan::math::softmax(xd), stan::math::exp(stan::math::multiply(0.1, v))));
                });
            failures += f;
            if (f) failed.push_back("dirichlet_lpdf");
      }
      {
            const int f = check_a_case("multinomial_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      return stan::math::var_value<double>(stan::math::multinomial_lpmf(
                          ns,
                          stan::math::softmax(stan::math::head(stan::math::to_vector(p), n))));
                });
            failures += f;
      }
      {
            const int f = check_a_case("dirichlet_multinomial_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      return stan::math::var_value<double>(stan::math::dirichlet_multinomial_lpmf(
                          ns,
                          stan::math::exp(stan::math::multiply(0.1, stan::math::head(stan::math::to_vector(p), n)))));
                });
            failures += f;
      }
      {
            const int f = check_a_case("categorical_logit_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::categorical_logit_lpmf(3, v));
                });
            failures += f;
            if (f) failed.push_back("categorical_logit_lpmf");
      }
      {
            const int f = check_a_case("categorical_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::categorical_lpmf(3, stan::math::softmax(v)));
                });
            failures += f;
            if (f) failed.push_back("categorical_lpmf");
      }
      {
            const int f = check_a_case("multinomial_logit_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::multinomial_logit_lpmf(ns, v));
                });
            failures += f;
            if (f) failed.push_back("multinomial_logit_lpmf");
      }
      {
            const int f = check_a_case("poisson_log_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::poisson_log_lpmf(ns, v));
                });
            failures += f;
            if (f) failed.push_back("poisson_log_lpmf");
      }
      {
            const int f = check_a_case("bernoulli_logit_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::bernoulli_logit_lpmf(bs, v));
                });
            failures += f;
            if (f) failed.push_back("bernoulli_logit_lpmf");
      }
      {
            const int f = check_a_case("binomial_logit_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::binomial_logit_lpmf(ns, ts, v));
                });
            failures += f;
            if (f) failed.push_back("binomial_logit_lpmf");
      }
      {
            const int f = check_a_case("ordered_logistic_lpmf", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::ordered_logistic_lpmf(ks, v, cuts));
                });
            failures += f;
            if (f) failed.push_back("ordered_logistic_lpmf");
      }
      {
            const int f = check_a_case("simplex_constrain_then_sum_log", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::log(stan::math::simplex_constrain(stan::math::head(v, 119)))));
                });
            failures += f;
            if (f) failed.push_back("simplex_constrain_then_sum_log");
      }
      {
            const int f = check_a_case("ordered_constrain_then_dot", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::dot_product(stan::math::ordered_constrain(v), xd));
                });
            failures += f;
            if (f) failed.push_back("ordered_constrain_then_dot");
      }
      {
            const int f = check_a_case("quad_form_diag_like_columns_dot_self", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::columns_dot_self(stan::math::to_matrix(v, 12, 10))));
                });
            failures += f;
            if (f) failed.push_back("quad_form_diag_like_columns_dot_self");
      }
      {
            const int f = check_a_case("rows_dot_product", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::sum(stan::math::rows_dot_product(stan::math::to_matrix(v, 12, 10), stan::math::to_matrix(w, 12, 10))));
                });
            failures += f;
            if (f) failed.push_back("rows_dot_product");
      }
      {
            const int f = check_a_case("log_mix_vector", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::log_mix(stan::math::softmax(xd), v));
                });
            failures += f;
            if (f) failed.push_back("log_mix_vector");
      }
      {
            const int f = check_a_case("inv_logit_then_poisson_binomial", number_of_rows, theta,
                [&](const std::vector<stan::math::var_value<double>>& p) {
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> v(n);
                      Eigen::Matrix<stan::math::var_value<double>, -1, 1> w(n);
                      for (int i = 0; i < n; i++) { v.coeffRef(i) = p[i]; w.coeffRef(i) = p[n + i]; }
                      return stan::math::var_value<double>(stan::math::poisson_binomial_lpmf(60, stan::math::inv_logit(v)));
                });
            failures += f;
            if (f) failed.push_back("inv_logit_then_poisson_binomial");
      }
      (void)failures;
      return 0;
}
