<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
# NicoStan
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->

[What is NicoStan?](#what-is-nicostan) ·
[Why chunking: the CPU caches](#why-chunking-the-cpu-caches) ·
[How is NicoStan different to Stan?](#how-is-nicostan-different-to-stan) ·
[Installation](#installation) ·
[Compatibility across devices](#compatibility-across-devices) ·
[A first example](#a-first-example) ·
[Use of AI](#use-of-ai)


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## What is NicoStan?
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan is an R package for efficiently fitting Bayesian models written in the probabilistic programming language
[Stan](https://mc-stan.org/).


NicoStan accesses Stan's log posterior and its gradient through
[BridgeStan](https://roualdes.us/bridgestan/latest/) ([Roualdes et al., 2023](https://doi.org/10.21105/joss.05236));
more specifically, NicoStan's C++ sampler calls the compiled Stan model directly through BridgeStan's C/C++ interface.
NicoStan itself handles the burnin, the sampling and the posterior summaries.


NicoStan grew out of our work on efficient sampling for multivariate probit (MVP) models,
specifically their latent class extensions (e.g., the LC-MVP), which are used for the evaluation
of diagnostic/screening test accuracy without a perfect gold standard
(see e.g., [Xu et al., 2013](https://doi.org/10.1002/sim.5695); [Xu and Craig, 2009](https://doi.org/10.1111/j.1541-0420.2008.01194.x);
[Uebersax, 1999](https://doi.org/10.1177/01466219922031400); and Cerullo et al., 2025,
[Latent class multivariate probit and latent trait models for evaluating test accuracy without a gold standard: A simulation study](https://arxiv.org/abs/2509.18489)).


Also, NicoStan is named after a cat, who provided great stress-relief whilst I was making NicoStan,
and made waiting 10+ minutes for C++ code to recompile tolerable.


NicoStan was formerly called "BayesMVP" (since we have mainly been working with multivariate probit [MVP] models);
however, it is now split into 3 R packages:
NicoStan, the general Stan interface (which relies heavily on [BridgeStan](https://github.com/roualdes/bridgestan));
[NicoSIMD](#nicosimd-the-simd-functions-on-every-device), which holds every AVX2 / AVX-512 function
and is installed with NicoStan;
and [BayesMVP](https://github.com/CerulloE1996/BayesMVP), which is now an extension to NicoStan,
rather than a standalone R package.


The [BayesMVP R package extension](https://github.com/CerulloE1996/BayesMVP) to NicoStan adds highly optimised,
specialised implementations of these models, with manually implemented gradients
(see the [BayesMVP](#bayesmvp-multivariate-probit-models) section below).
For instance, we used BayesMVP to fit the models in our simulation study
([Cerullo et al., 2025](https://arxiv.org/abs/2509.18489)),
which compared the LC-MVP and latent trait ([Qu et al., 1996](https://pubmed.ncbi.nlm.nih.gov/8805757/)) models.


To summarise, the NicoStan R package provides:
<!-- ----------------------------------------------------------------------------------------- -->
- **A general Stan interface**, so that existing Stan models can be fitted via NicoStan
(directly, using existing `.stan` model files).
<!-- ----------------------------------------------------------------------------------------- -->
- **Auto-chunking:** the log density and its gradient are evaluated chunk by chunk, inside Stan's autodiff system,
on the unchanged Stan model, with the number of chunks chosen from the L2 and L3 caches of the computer, so that
each chunk's working set stays in the CPU's caches rather than spilling into main RAM
(see [Auto-chunking](#auto-chunking)).
<!-- ----------------------------------------------------------------------------------------- -->
- **nico_reduce_sum and nico_map_rect:** NicoStan's versions of Stan's
[`reduce_sum`](https://mc-stan.org/docs/stan-users-guide/parallelization.html) and `map_rect`,
which move `reduce_sum`'s bookkeeping inside the chunks;
furthermore, the nuisance blocks are held by NicoStan inside the chunks,
so that the main autodiff tape holds no node per nuisance value.
NicoStan also chooses the number of threads per chain and the number of chunks,
separately for the burnin and for the sampling,
based on the tape-chunking method of
"Cache-aware chunking dramatically improves parallel scaling for HMC: Application to multivariate probit model"
(in preparation).
See [nico_reduce_sum and nico_map_rect](#nico_reduce_sum-and-nico_map_rect) for more information.
<!-- ----------------------------------------------------------------------------------------- -->
- **Hybrid diffusion-pathspace HMC** for models with suitable Gaussian latent/nuisance blocks,
based on [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003),
and [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001).
See [Models with nuisance parameters](#models-with-nuisance-parameters-and-diffusion-pathspace-hmc).
<!-- ----------------------------------------------------------------------------------------- -->
- **Between-chain adaptation during burnin:** all chains share the same step size ε, trajectory length τ and
metric M; at each burnin iteration, the gradients which Adam ([Kingma and Ba, 2015](https://arxiv.org/abs/1412.6980))
uses to adapt ε and τ are averaged across the chains, and M is estimated from all of the chains,
so that each burnin iteration gives as much information for the adaptation as N_chains iterations of one chain
([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html)).
<!-- ----------------------------------------------------------------------------------------- -->
- **ChEES, ChEES-R and SNAPER-HMC trajectory-length adaptation during burnin**,
based on [Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html),
and [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3),
as well as our blended criteria (geometric means of ESJD, ChEES-R and SNAPER).
See [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc) and
[Blended trajectory-length criteria](#blended-trajectory-length-criteria-geometric-means-of-esjd-chees-r-and-snaper)
for more information.
<!-- ----------------------------------------------------------------------------------------- -->
- **Custom AVX2 and AVX-512 maths functions**, supplied by
[NicoSIMD](#nicosimd-the-simd-functions-on-every-device) (installed with NicoStan),
and available to general Stan models
(on 64-bit ARM CPUs, through [SIMDe](https://github.com/simd-everywhere/simde));
however, note that the `.stan` model file needs to be re-written to declare the custom functions
(e.g. `vector nico_Phi(vector x);`, with no body), and to replace standard Stan math functions (e.g. `Phi()`)
with their nico_ counterparts (e.g. `nico_Phi()`),
with NicoSIMD's C++ `.hpp` header file supplied when compiling (via `Stan_cpp_user_header`).
See [Custom AVX2 and AVX-512 functions](#custom-avx2-and-avx-512-functions).
<!-- ----------------------------------------------------------------------------------------- -->
- **Partially-dense metric:**
NicoStan allows a dense HMC mass matrix (M) to be set for the main model parameters
(`metric_shape_main = "dense"`),
combined with a diagonal M for the high-dimensional nuisance parameters.
In other words, the main and nuisance metrics can be chosen separately.
This is useful, because it is often intractable to fit a dense M on the entire parameter set,
and a dense M for the main model parameters often leads to better sampling than a diagonal M,
since it takes posterior correlations into account.
Furthermore, users can set either an empirical M or a Hessian-based M
(the Hessian computed by central differences of the gradient) for the main model parameters
(`metric_type_main = "Empirical"` or `"Hessian"`).
<!-- ----------------------------------------------------------------------------------------- -->


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Why chunking: the CPU caches
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


When fitting a Bayesian model to a large dataset (i.e., with a large number of observations, $N$), standard Stan
processes all $N$ observations in one single pass. More specifically, at every step of the sampler it builds one
large list in memory - the "autodiff tape", which records every calculation needed to compute the gradient - and
then sweeps back through that entire list from start to finish. For small datasets, this works well; however, as
$N$ grows, that single list becomes too large to fit inside the CPU's fast built-in memory (the CPU caches), and
instead spills over into main RAM.

Main RAM is much larger than the CPU caches, but it is also far slower (typically 10-50x slower) to read from and
write to. Furthermore, all of the cores on a CPU share the same connection to main RAM; hence, when many chains run
in parallel and every chain is constantly reading from and writing to main RAM, they all end up queuing for the
same memory-bandwidth. In other words, the CPU spends most of its time waiting for data rather than doing
arithmetic - a situation known as being memory-bandwidth-bound.

Cache-aware chunking avoids this bottleneck by splitting the $N$ observations into smaller groups ("chunks"), and
processing one chunk at a time inside a single reusable workspace that is small enough to stay inside the CPU's
fast L2 or L3 caches. Because that workspace is allocated once before sampling and reused in place for every chunk,
the amount of active memory stays small even when $N$ is very large; hence, the chains no longer spill into main
RAM, and running more chains in parallel continues to scale cleanly.

Note that the specific cache sizes shown in the first figure below are for our own workstation CPU - an
**AMD EPYC 9654** (96 cores / 192 threads; 32 KB L1 data cache per core, 1 MB L2 cache per core, 32 MB L3 cache per
8-core group for 384 MB total, and 384 GB main RAM) - with our **AMD Ryzen 7 5800H** laptop (8 cores / 16 threads;
512 KB L2 per core, 16 MB L3 total) also noted. Every modern CPU has the same L1/L2/L3/RAM structure, just with
different sizes, and NicoStan detects each computer's own cache sizes automatically. See
[Auto-chunking](#auto-chunking) for the full explanation and measured scaling results on both CPUs.


![Memory levels on the AMD EPYC 9654 CPU and the time per gradient evaluation versus number of chunks](docs/assets/fig_chunking_cache_hierarchy.svg)

Definitions:

- **CPU core**: one independent processing unit inside the CPU; each parallel MCMC chain normally runs on one core
  (one thread).
- **MCMC chain**: one independent simulation run of the sampler exploring the posterior distribution; multiple
  chains are run in parallel to check convergence and collect samples faster.
- **Gradient evaluation**: computing the log posterior density and its derivatives with respect to every parameter
  (done at every leapfrog step of HMC).
- **L1, L2 and L3 caches**: three levels of fast memory built directly into the CPU, from smallest and fastest
  (L1) to largest and slowest (L3). L1 and L2 are private to one core, whereas L3 is shared across a group of cores.
- **Main RAM**: the computer's main memory (much larger than the CPU caches, but 10-50x slower to access).
- **Memory-bandwidth**: how much data (in GB/sec) can be transferred between memory and the CPU; all cores share
  the same memory-bandwidth to main RAM.
- **Memory-bandwidth-bound**: the sampler spends most of its time waiting for data to arrive from main RAM rather
  than doing calculations.
- **Chunk** and **workspace**: a chunk is one subset of the $N$ observations; the workspace is the single block of
  memory holding the values and derivatives of one chunk, allocated once before sampling and reused for every chunk.
- $M_{\text{grad}}$: the total memory needed for one gradient evaluation without chunking; $N_{\text{chunks}}$: the
  number of chunks; $M_{\text{chunk}} = M_{\text{grad}} / N_{\text{chunks}}$: the memory of one chunk.
- $S_{\text{L3}}$: the size of the L3 cache shared by a group of cores; $N_{\text{active}}$: the number of active
  threads sharing that L3 cache; $S_{\text{target}} = S_{\text{L3}} / N_{\text{active}}$: each thread's share of
  that L3 cache.
- $N_{\text{chunks}}^{*}$: the number of chunks that gives the fastest gradient evaluation (the bottom of the
  U-curve).
- **CPU vectorisation (SIMD)**: the CPU applying one mathematical instruction to 4 or 8 numbers at once, which
  requires chunks to remain large enough for long inner loops.


![Active memory of standard Stan versus cache-aware chunking from small to very large N](docs/assets/fig_chunking_N_scaling.svg)

Definitions:

- **Standard Stan (no chunking)**: running the model in a single pass over all $N$ observations, i.e., with
  $N_{\text{chunks}} = 1$.
- **Active memory**: the memory that a chain actively reads from and writes to during one gradient evaluation
  (including the autodiff tape and temporary intermediate arrays).
- **Autodiff tape**: the list in memory recording every mathematical operation during the forward pass of a Stan
  model, which automatic differentiation then reads backwards to compute the gradient.
- **L2 cache**, **L3 share** ($S_{\text{L3}} / N_{\text{active}}$) and **Main RAM**: the three memory levels
  relevant to a chunk workspace; $S_{\text{L2}}$ is the size of one core's private L2 cache.
- **Cache thrashing**: data repeatedly being evicted from the fast CPU caches and having to be re-read from slower
  main RAM.
- **Memory-bandwidth wall**: the point at which all parallel chains saturate the shared connection to main RAM, so
  adding more chains no longer speeds up sampling.
- **Multi-chain scaling**: how much faster total sampling becomes as more chains are run in parallel across the CPU.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## How is NicoStan different to Stan?
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


For the burnin (or "warmup") phase, [Stan](https://mc-stan.org/) uses the No-U-Turn sampler
(NUTS-HMC; see [Hoffman and Gelman, 2014](https://www.jmlr.org/papers/v15/hoffman14a.html)),
which sets the HMC path length ($\tau$) automatically, within each chain.

On the other hand, NicoStan tunes $\tau$ with recent between-chain adaptation algorithms,
such as SNAPER-HMC ([Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)),
ChEES-HMC ([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html))
and ChEES-R-HMC ([Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)),
which is NicoStan's default (`burnin_algorithm = "CHESSR"`).
NicoStan also offers geometric means of these criteria with the ESJD criterion
(`burnin_algorithm = "ESJD_CHESSR"`, `"ESJD_SNAPER"`, `"ESJD_CHESSR_SNAPER"` and `"ESJD_w50_CHESSR_w25_SNAPER_w25"`).
See [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc) for more details on NicoStan's burnin algorithms.


This difference in burnin adaptation algorithm makes NicoStan more efficient than Stan for most models
(see the [Benchmarks](#benchmarks) section below).

In our testing, NicoStan also performs well with a very short burnin
(i.e., 100-125 iterations with 4 chains; we are currently testing shorter burnins).

Furthermore, since NicoStan uses between-chain adaptation
(as opposed to within-chain adaptation, like Stan's NUTS-HMC algorithm),
all chains finish the sampling phase at approximately the same time.
This avoids the common issue of "stuck chains",
which is often seen with complex models when using Stan directly
(e.g., via [cmdstanr](https://mc-stan.org/cmdstanr/) or [rstan](https://mc-stan.org/rstan/)).


Furthermore, for models with high-dimensional nuisance parameters
(see [Models with nuisance parameters](#models-with-nuisance-parameters-and-diffusion-pathspace-hmc) for examples of such models),
NicoStan offers a hybrid diffusion-pathspace HMC sampling algorithm
(based on [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003)
and [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)),
which can greatly increase efficiency, especially for large N.

Furthermore, NicoStan comes with its own version of the Stan maths library, in which both its core (autodiff) engine
and its functions are rewritten, so that the log density and its gradient are evaluated chunk by chunk, with the
number of chunks set by the CPU's L2 and L3 caches
(see [Why chunking: the CPU caches](#why-chunking-the-cpu-caches) and [Auto-chunking](#auto-chunking));
this needs no change to the `.stan` file, and, together with NicoStan's sampler, it makes NicoStan up to 100-fold
faster than Stan at large N, even without NicoSIMD's functions (see [Benchmarks](#benchmarks)).

Furthermore, as we mentioned above (see [What is NicoStan?](#what-is-nicostan)), unlike Stan,
NicoStan allows a dense HMC mass matrix ($\mathbf{M}$) to be set for the main model parameters
(`metric_shape_main = "dense"`),
combined with a diagonal $\mathbf{M}$ for the high-dimensional nuisance parameters (`metric_shape_nuisance = "diag"`).


Note that NicoStan can also fit any Stan model (i.e., any `.stan` model file);
the gains of diffusion-pathspace HMC are for models with high-dimensional nuisance parameters, whereas the gains of
chunking apply to any model whose computation grows with N - e.g., even without NicoSIMD, NicoStan is around 10-fold
faster than Stan at large N for the robust Student-t regression and the Weibull survival models, neither of which has
a nuisance block (see [Benchmarks](#benchmarks)).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Installation
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->

Note that these R packages (NicoStan, NicoSIMD and BayesMVP) have not been tested on Windows in over 12 months,
and have never been tested on macOS; almost all of the testing and development has been done on Linux
(with x86 AMD CPUs); hence, please report any issues to enzo.cerullo@bath.edu.


NicoStan requires:


- An [R](https://www.r-project.org/) installation, a C++17 compiler (the build uses
[GCC](https://gcc.gnu.org/)'s `g++` with `-std=gnu++17`) and [GNU make](https://www.gnu.org/software/make/).
- The [cmdstanr](https://mc-stan.org/cmdstanr/) R interface and the [CmdStan](https://mc-stan.org/users/interfaces/cmdstan)
C++ source tree. See the [cmdstanr installation guide](https://mc-stan.org/cmdstanr/articles/cmdstanr.html).
- The [BridgeStan](https://github.com/roualdes/bridgestan) R interface and its matching C++ source tree.
See the [BridgeStan installation guide](https://roualdes.us/bridgestan/latest/languages/r.html).


NicoStan compiles against the [Stan math library](https://github.com/stan-dev/math) of the CmdStan source tree,
including the copies of [Eigen](https://eigen.tuxfamily.org/) (3.4.0) and [TBB](https://github.com/uxlfoundation/oneTBB)
that come with it.

The NicoSIMD package (the header-only C++ of the nico_ AVX2 / AVX-512 functions, with NEON on 64-bit ARM CPUs through
[SIMDe](https://github.com/simd-everywhere/simde)) is bundled with NicoStan;
`install_NicoStan()` installs it first, before NicoStan itself, so it needs no separate installation.


The current development build uses CmdStan 2.36.0 and BridgeStan 2.6.2.
NicoStan uses `~/.cmdstan/cmdstan-2.36.0` when that folder exists (otherwise the CmdStan path of cmdstanr),
and the newest `~/.bridgestan/bridgestan-*` folder.

We have tested NicoStan mostly on Linux, using R 4.3.3 and R 4.4.0 with GCC 11.4,
with the C++ source trees at `~/.cmdstan/cmdstan-2.36.0` and `~/.bridgestan/bridgestan-2.6.2`.


The compiler flags are set by the installer itself, for the CPU it is built on:
`-O3 -march=native -mtune=native`, plus `-mfma` when the CPU has FMA, and then:

- On a CPU with AVX-512: `-mavx -mavx2 -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl`;
- On a CPU with AVX2 (but not AVX-512): `-mavx -mavx2`;
- On a 64-bit ARM CPU: `-O3 -mcpu=native` instead.

These can be overridden with the `CUSTOM_FLAGS` argument of `install_NicoStan()`
(a named list; the accepted names include `CXX_COMPILER`, `CXX_STD`, `CPU_BASE_FLAGS`, `FMA_FLAGS` and `AVX_FLAGS`).


Please report any installation issues (e.g., C++ compiler errors) or bugs to enzo.cerullo@bath.edu, or open an issue on [GitHub](https://github.com/CerulloE1996/NicoStan/issues).

### Installation from local source files

With the NicoStan source files on the computer, source the administrator installer in `inst/examples`
([`NicoStan_admin_install.R`](inst/examples/NicoStan_admin_install.R)):


```r
source("path/to/NicoStan/inst/examples/NicoStan_admin_install.R")
```

The whole build runs in a clean R process, so that nothing is loaded or unloaded in the R session it is called from.

Restart R after the installation, then load `library(NicoStan)`.

The example source files are in `inst/examples`, and
the installation copies them into the compiled package
(after installation, they are in the folder given by `system.file("examples", package = "NicoStan")`).


### Installation from GitHub

For installation from GitHub, start with a fresh R session and a writable package library,
and install [remotes](https://remotes.r-lib.org/) (or [devtools](https://devtools.r-lib.org/)) first:

```r
install.packages("remotes")
remotes::install_github(repo = "CerulloE1996/NicoStan",
                        upgrade = "never")
NicoStan::install_NicoStan()
```

Restart R, then load `library(NicoStan)`.

Note that `remotes::install_github()` installs the outer R package and its installer;
`install_NicoStan()` then installs NicoSIMD and compiles and installs the sampler itself.

Note that R should also be restarted before switching between the installed and development copies.

### Installing the BayesMVP extension

The built-in multivariate probit and ordinal probit models (with manual gradients) and their examples also require
the [BayesMVP](https://github.com/CerulloE1996/BayesMVP) extension to NicoStan
(the nico_ AVX functions themselves come from NicoSIMD, which is installed with NicoStan).

After installing NicoStan, run the following in a fresh R session:

```r
remotes::install_github(repo = "CerulloE1996/BayesMVP",
                        ref = "main",
                        upgrade = "never")
BayesMVP::install_BayesMVP()
```

Restart R before loading the compiled BayesMVP package.

`install_BayesMVP()` stops if NicoStan (version 0.1.9000 or later) is not installed.

Note that this command installs the
[main branch](https://github.com/CerulloE1996/BayesMVP/tree/main) of [BayesMVP](https://github.com/CerulloE1996/BayesMVP).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Compatibility across devices
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


Note that these R packages (NicoStan, NicoSIMD and BayesMVP) have not been tested on Windows in over 12 months,
and have never been tested on macOS; almost all of the testing and development has been done on Linux
(with x86-64 AMD CPUs); hence, please report any issues to enzo.cerullo@bath.edu.


This section applies to all three packages:

- **NicoStan** (the sampler): written to compile on any 64-bit CPU with a C++17 compiler
(i.e., x86-64 and 64-bit ARM CPUs, on Linux, Windows and macOS).
- **NicoSIMD** (the SIMD functions, installed with NicoStan): which SIMD functions are used is decided when the
model is compiled, from the instruction sets the compiler is told to use (`-march=native` on x86-64,
`-mcpu=native` on 64-bit ARM), not whilst the model runs:
the AVX-512 functions (8 doubles per operation) when the model is compiled with AVX-512F, AVX-512VL and AVX-512DQ;
otherwise the AVX2 functions (4 doubles per operation) when it is compiled with AVX2;
on a 64-bit ARM CPU the same AVX2 functions, translated into NEON instructions by
[SIMDe](https://github.com/simd-everywhere/simde) (each 256-bit AVX2 operation becomes two 128-bit NEON operations);
on any other CPU, no SIMD functions, and the model runs on Stan::math
(see [NicoSIMD: the SIMD functions on every device](#nicosimd-the-simd-functions-on-every-device)).
- **[BayesMVP](https://github.com/CerulloE1996/BayesMVP)** (the built-in, manual-gradient models; see
[BayesMVP: multivariate probit models](#bayesmvp-multivariate-probit-models)): uses the AVX-512 or AVX2
functions on x86-64 CPUs, and scalar C++ (one double per operation; i.e., no NEON version yet) on ARM CPUs.


| Device / operating system | SIMD functions used | Notes |
|---|---|---|
| Linux, Intel / AMD CPU | AVX-512 (if the CPU has AVX-512F, AVX-512VL and AVX-512DQ), else AVX2 (with FMA) | tested (AMD EPYC 9654, Zen 4; AMD Ryzen 7 5800H, Zen 3) |
| Windows, Intel / AMD CPU | AVX-512 or AVX2 | requires the Clang compiler of [Rtools](https://cran.r-project.org/bin/windows/Rtools/) (`clang64`); with GCC, the AVX functions are switched off |
| macOS, Intel CPU | AVX2 (or AVX-512 on some Mac Pro and iMac Pro models) | not yet tested |
| macOS, Apple Silicon (M1-M4) | the AVX2 functions as NEON instructions (via SIMDe) | not yet tested; NicoStan runs its chains and their within-chain threads with [OpenMP](https://www.openmp.org), which Apple's compiler does not include by default ([libomp](https://formulae.brew.sh/formula/libomp) may need to be installed, e.g., via Homebrew) |
| Windows on ARM (e.g., Snapdragon X) | the AVX2 functions as NEON instructions (via SIMDe) | not yet tested |
| Any other CPU (e.g., an x86-64 CPU without AVX2) | none: Stan::math (and [Eigen](https://eigen.tuxfamily.org)) | |


Note that the automatic AVX version of a Stan model (`Stan_model_math_functions = "NicoSIMD_AVX512"`,
`"NicoSIMD_AVX2"` or `"NicoSIMD_AVX512_if_supported_else_AVX2"` in `Nico_model$new()`) currently reads the
instruction sets of the CPU from `/proc/cpuinfo`, so it works on Linux with an x86-64 CPU only;
on Windows, macOS and ARM CPUs it stops with an error saying so.


Note that we have not yet tested NicoStan, BayesMVP or the SIMD functions on any ARM CPU
(i.e., neither on Apple Silicon Macs nor on Snapdragon CPUs), nor on macOS;
hence, bug reports are very welcome
(please email me, see the [Installation](#installation) section for my email address,
or open an issue on [GitHub](https://github.com/CerulloE1996/NicoStan/issues)).
Furthermore, our benchmarks were run on an AMD EPYC 9654 (Zen 4) and an AMD Ryzen 7 5800H (Zen 3).
Note that the speed-ups of chunking do not depend on AVX2 or AVX-512: chunking runs Stan's own maths functions chunk
by chunk (i.e., without NicoSIMD's hand-written SIMD functions), and its speed-ups come from keeping each chunk in the
CPU's caches; hence, even without NicoSIMD, NicoStan is up to 100-fold faster than Stan at large N
(see [Benchmarks](#benchmarks)).
Only the speed-ups of NicoSIMD's own functions may be smaller with NEON (on ARM CPUs) than with AVX2 and AVX-512.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## A first example
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


This example fits a hierarchical logistic regression, i.e., a logistic regression whose intercept and slope vary
between $K$ groups (e.g., hospitals or schools):

$$
y_i \sim \text{Bernoulli}(\text{logit}^{-1}(\beta_{g_i, 1} + \beta_{g_i, 2} \, x_i)),
\qquad \beta_{k, j} = \mu_j + \sigma_j \, \tilde{\beta}_{k, j},
\qquad \tilde{\beta}_{k, j} \sim N(0, 1),
$$

where $g_i$ is the group of observation $i$.
The group effects $\tilde{\beta}$ (`beta_raw`, $K \times 2$ values, i.e., one intercept and one slope per group)
are the nuisance block, and the population means and SDs $\mu$ and $\sigma$ are the main parameters.
The Stan model ([hierarchical_logistic_regression.stan](inst/examples/models/hierarchical_logistic_regression.stan)) is:


```stan
// hierarchical_logistic_regression.stan

data {
    int<lower=0> N;                    // number of observations  
    int<lower=1> K;                    // number of groups
    array[N] int<lower=1, upper=K> group; // group indicator for each observation
    vector[N] x;                       // predictor variable
    array[N] int<lower=0, upper=1> y;  // binary outcome
}


parameters {
    matrix[K, 2] beta_raw;             // standard normal nuisance block (named with nuisance_params)
    vector[2] mu;                      // population means for [intercept, slope]
    vector<lower=0>[2] sigma;          // population standard deviations
}

transformed parameters {
    matrix[K, 2] beta;                 // group-specific intercepts and slopes
    for (i in 1:2) {
      beta[, i] = mu[i] + sigma[i] * beta_raw[, i];
    }
}

model {
    // Priors
    mu ~ normal(0, 2);
    sigma ~ normal(0, 2);
    
    // Equivalent non-centred form of beta[, i] ~ normal(mu[i], sigma[i]).
    to_vector(beta_raw) ~ std_normal();
    
    // Likelihood
    y ~ bernoulli_logit(beta[group, 1] + beta[group, 2] .* x);
}


generated quantities {
    vector[N] log_lik;
    vector[N] y_rep;
    
    for (n in 1:N) {
      real eta = beta[group[n], 1] + beta[group[n], 2] * x[n];
      log_lik[n] = bernoulli_logit_lpmf(y[n] | eta);
      y_rep[n] = bernoulli_rng(inv_logit(eta));
    }
}
```


The nuisance block is named with `nuisance_params`, so that NicoStan samples it with diffusion-pathspace HMC and the
main parameters with standard HMC; note that NicoStan never guesses which parameters are nuisance parameters, so a
model with a nuisance block always names it (any number of blocks, in any order).
The maths functions are chosen with `Stan_model_math_functions`: `"Stan_math"` (the default) uses Stan's own
functions, whereas `"NicoSIMD_AVX512_if_supported_else_AVX2"` makes NicoStan write the nico::math (AVX) version of
the same model itself (i.e., the `.stan` file is not changed by hand) and compile it with NicoSIMD's AVX-512 or AVX2
functions, whichever the CPU supports:


```r
## ---- the Stan model, copied into a writable folder
##      (NicoStan writes its own version of the model next to it)
model_file <-  file.path(tempdir(), "hierarchical_logistic_regression.stan")
file.copy(from = system.file("examples", "models",
                             "hierarchical_logistic_regression.stan",
                             package = "NicoStan"),
          to = model_file,
          overwrite = TRUE)
##
## ---- the data: N = 5000 observations in K = 500 groups
set.seed(2026)
N <-  5000
K <-  500
group <-  rep(seq_len(K), length.out = N)
x <-  rnorm(N)
beta <-  cbind(rnorm(K, -0.3, 0.6), rnorm(K, 0.7, 0.4))
y <-  rbinom(N, size = 1, prob = plogis(beta[group, 1] + beta[group, 2] * x))
stan_data <-  list(N = N, K = K, group = group, x = x, y = y)
##
## ---- the initial values of each of the 4 burn-in chains
##      (the nuisance block in its own shape)
initial_values <-  rep(list(list(beta_raw = matrix(0, nrow = K, ncol = 2),
                                 mu = c(0, 0),
                                 sigma = c(0.5, 0.5))), 4)
##
## ---- the model, with Stan's own maths functions (Stan::math)
model_Stan <-  NicoStan::Nico_model$new(Model_type                 = "Stan",
                                        Stan_data_list             = stan_data,
                                        Stan_model_file_path       = model_file,
                                        nuisance_params            = "beta_raw",
                                        sample_nuisance            = TRUE,
                                        Stan_model_math_functions  = "Stan_math")
##
## ---- the same model, with NicoSIMD's AVX-512 / AVX2 functions (nico::math):
##      only Stan_model_math_functions changes
model_nico <-  NicoStan::Nico_model$new(Model_type                 = "Stan",
                                        Stan_data_list             = stan_data,
                                        Stan_model_file_path       = model_file,
                                        nuisance_params            = "beta_raw",
                                        sample_nuisance            = TRUE,
                                        Stan_model_math_functions  =
                                              "NicoSIMD_AVX512_if_supported_else_AVX2")
##
## ---- the fit (the same call for either model)
model_nico$sample(n_burnin              = 250,
                  n_iter                = 500,
                  n_chains_burnin       = 4,
                  init_lists_per_chain  = initial_values,
                  burnin_algorithm      = "CHESSR",
                  diffusion_HMC         = TRUE,
                  partitioned_HMC       = FALSE,
                  seed                  = 2026)
fit_summary <-  model_nico$summary(save_log_lik_trace = FALSE)
fit_summary$get_summary_main()
```


Since this model has no `reduce_sum`, each chain runs on one thread, and NicoStan runs one sampling chain per CPU;
with `auto_chunking = TRUE` in `$new()` (in the development version of NicoStan), the same unchanged model is
evaluated chunk by chunk, with $N_{\text{chunks}}$ chosen from the L2 and L3 caches of the computer
(see [Auto-chunking](#auto-chunking)).
More examples (several nuisance blocks, the multivariate ordered probit model with NicoSIMD's fused GHK function,
and the network meta-analysis of test accuracy), and the example models, are in [Examples](#examples).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Examples
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->

The general examples are grouped by their parameterisation:


- **Hybrid/joint HMC with nuisance diffusion:** Cox shared frailty, hierarchical logistic regression,
joint longitudinal-survival modelling, a discrete-time AR(1) stochastic-volatility model
([stochastic_volatility_AR1.stan](inst/examples/models/stochastic_volatility_AR1.stan))
and a latent-diffusion survival model (its nuisance block: standard normal Brownian increments).
Continuous-time SV can introduce the additional path-discretisation difficulties described
[below](#models-with-nuisance-parameters-and-diffusion-pathspace-hmc).
- **Standard HMC:** Weibull survival regression, robust Student-t regression and marginal Gaussian process (GP)
regression (the latent GP integrated out, so these three models have no nuisance block).


The logistic random-intercept example gives a short introduction to the API:


```r
source(system.file("examples", "logistic_reg_rand_intercepts.R", package = "NicoStan"))
fit <-  run_logistic_reg_rand_intercepts(burnin_algorithm = "CHESSR")
diagnostics <-  fit$summary(save_log_lik_trace = FALSE)
fit$model_fit_object$summaries$summary_tibbles$summary_tibble_main_params

## Other trajectory-length adaptation options (burnin_algorithm), e.g.:
## "SNAPER", "ChEES", "ESJD_CHESSR", "ESJD_CHESSR_SNAPER", "ESJD_w50_CHESSR_w25_SNAPER_w25"
```


The trajectory-length criteria that `burnin_algorithm` accepts (the default is `"CHESSR"`, i.e., ChEES-R;
the names are not case-sensitive, e.g., `"CHEESR"` is also accepted):

- `"CHESSR"` (the default): ChEES-R, the ChEES criterion ([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html)) per unit trajectory length
(see [Efficient burnin algorithms (SNAPER-HMC and ChEES-R-HMC)](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc)).
- `"ChEES"`: the original ChEES criterion ([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html)).
- `"CHESSR_log"`: a smoothed log-rate variant of ChEES-R.
- `"SNAPER"`: the SNAPER criterion ([Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)).
- `"CHESSR_time"` and `"SNAPER_time"`: the time-to-target-ESS variants of ChEES-R and SNAPER (joint sampler only;
settings in `time_criterion_settings`).
- `"ESJD"`: the expected squared jumped distance ([Pasarica and Gelman, 2010](https://doi.org/10.2139/ssrn.1010403)) per unit trajectory length.
- `"ESJD_CHESSR"`: the equally weighted geometric mean of the ESJD and ChEES-R criteria.
- `"ESJD_SNAPER"`: the equally weighted geometric mean of the ESJD and SNAPER criteria.
- `"ESJD_CHESSR_SNAPER"`: the equally weighted geometric mean of the ESJD, ChEES-R and SNAPER criteria.
- `"ESJD_w50_CHESSR_w25_SNAPER_w25"`: the same, with the weights 0.50, 0.25 and 0.25.

The four blended criteria are described in
[Blended trajectory-length criteria](#blended-trajectory-length-criteria-geometric-means-of-esjd-chees-r-and-snaper).


The summary tibbles report, for each parameter, the posterior mean, SD and quantiles,
the bulk and tail ESS (`n_eff` and `n_eff_tail`; [Vehtari et al., 2021](https://doi.org/10.1214/20-BA1221)),
the ESS of the centred squared draws (`n_eff_sd`, i.e., the ESS for estimating the posterior SD),
and the R-hat and nested R-hat ([Margossian et al., 2024](https://arxiv.org/abs/2110.13017v6))
convergence diagnostics (`Rhat` and `n_Rhat`).


This example simulates data with 20 groups and 200 observations, with a standard normal latent vector
(i.e., the non-centred random intercepts) as the nuisance block, named with `nuisance_params = "z"`.
See the complete [R example](inst/examples/logistic_reg_rand_intercepts.R) and [Stan model](inst/examples/logistic_reg_rand_intercepts.stan)
for the full parameterisation and settings.
Note that the [R6](https://r6.r-lib.org) class is called `NicoStan::Nico_model` (`NicoStan::MVP_model` also still
works, for compatibility reasons);
`Model_type = "Stan"` must be selected when using a `.stan` model file; the other `Model_type` options require the
[BayesMVP R package extension](https://github.com/CerulloE1996/BayesMVP) to be installed
(see [BayesMVP: multivariate probit models](#bayesmvp-multivariate-probit-models)).


The wider comparison examples are available through:


```r
source(system.file("examples", "NicoStan_examples.R", package = "NicoStan"))
result <-  run_NicoStan_example(model = "hierarchical_logistic",
                                engine = "NicoStan",
                                math_backend = "Stan")
```


To select the version that runs:


- Use `engine = "cmdstanr"` for [Stan](https://mc-stan.org)'s NUTS ([Hoffman and Gelman, 2014](https://www.jmlr.org/papers/v15/hoffman14a.html)),
through [cmdstanr](https://mc-stan.org/cmdstanr/).
- Use `engine = "NicoStan", math_backend = "Stan"` for NicoStan with Stan::math.
- Use `engine = "NicoStan", math_backend = "AVX2"` for NicoStan with nico::math (AVX2).
- Use `engine = "NicoStan", math_backend = "AVX512"` for NicoStan with nico::math (AVX-512).

The `"AVX2"` and `"AVX512"` options select the prepared AVX versions of the supplied example models
(the `*_avx.stan` files); they require the
[BayesMVP extension](https://github.com/CerulloE1996/BayesMVP) and a CPU supporting the selected instruction set.
For a `.stan` model of one's own, either call the nico_ functions in the model and supply their C++ header,
or let NicoStan write the AVX version with `Stan_model_math_functions` in `Nico_model$new()`
(see [Custom AVX2 and AVX-512 functions](#custom-avx2-and-avx-512-functions)).


### Preparing a Stan model for NicoStan

When preparing a model for NicoStan:

- Name every nuisance block with `nuisance_params = c(...)` in `Nico_model$new()`, in any order
(e.g., `nuisance_params = c("z_intercept", "z_slope")`); the blocks can be declared anywhere in the
`parameters` block.
NicoStan never chooses the nuisance blocks itself: with `sample_nuisance = TRUE` and no `nuisance_params`,
it stops with an error saying so.
- Set `sample_nuisance = TRUE` (or `FALSE` for a model without a nuisance block, i.e., every parameter is main).
- Note that NicoStan then writes a version of the model, in the file NicoStan writes next to the model, whose
nuisance blocks are held by NicoStan rather than declared as Stan parameters
(each declaration is kept as a comment, and the model reads the values where it uses them).
- For the nuisance blocks to be held by NicoStan inside the chunks, the model's
[reduce_sum](https://mc-stan.org/docs/stan-users-guide/parallelization.html) (or `reduce_sum_static`) must slice
the nuisance block; any other use of a block reads its values on the main tape
(see [Example 2](#example-2-several-nuisance-blocks) and
[nico_reduce_sum and nico_map_rect](#nico_reduce_sum-and-nico_map_rect)).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Worked examples
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


The files of Examples 1, 3 and 4 are in NicoStan's `inst/examples` folder
(i.e., `system.file("examples", package = "NicoStan")` once NicoStan is installed):
each has its Stan model and an R script which simulates or loads the data and fits the model.
Example 2 is a sketch in the text only, with no file of its own.


### Example 1: a logistic regression with random intercepts, i.e., one nuisance block


The nuisance parameters (here, the standardised random intercepts `z`) are named with `nuisance_params = "z"`.
With `diffusion_HMC = TRUE` and `partitioned_HMC = FALSE`, NicoStan samples the main and the nuisance parameters
jointly, within the same trajectory and with one Metropolis-Hastings step:
the nuisance block moves with diffusion-pathspace dynamics
([Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)) and the main parameters with standard HMC dynamics,
with the kick-flow-kick integrator of [Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051).

Note that NicoStan never chooses the nuisance blocks itself:
with `sample_nuisance = TRUE` they are always named, wherever they are declared in the `parameters` block,
and a Stan model with `sample_nuisance = TRUE` and no named block stops with an error saying so.

The Stan model ([logistic_reg_rand_intercepts.stan](inst/examples/logistic_reg_rand_intercepts.stan)) is:

```stan
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> group;
  vector[N] x;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[J] z;
  real alpha;
  real beta;
  real<lower=0> sigma;
}
transformed parameters {
  vector[J] group_effect = sigma * z;
}
model {
  z ~ std_normal();
  alpha ~ normal(0, 1.5);
  beta ~ normal(0, 1);
  sigma ~ normal(0, 1);
  y ~ bernoulli_logit(alpha + beta * x + group_effect[group]);
}
generated quantities {
  real mean_probability = mean(inv_logit(alpha + beta * x + group_effect[group]));
}
```

Here `z` (one value per group, $J = 20$) is the nuisance block, and `alpha`, `beta` and `sigma` are the main
parameters; `group_effect = sigma * z` are the non-centred random intercepts.

It is fitted as in [logistic_reg_rand_intercepts.R](inst/examples/logistic_reg_rand_intercepts.R), which gives every sampler setting
explicitly. The model is first copied into a writable temporary folder, because NicoStan writes its version of the
model (and BridgeStan compiles it) next to the model file, which cannot be done inside the installed package:

```r
model_directory <-  tempfile(pattern = "nicostan_logistic_reg_rand_intercepts_")
dir.create(path = model_directory)
model_file <-  file.path(model_directory, "logistic_reg_rand_intercepts.stan")
stopifnot(file.copy(from = system.file("examples", "logistic_reg_rand_intercepts.stan", package = "NicoStan"),
                    to = model_file))
##
## ---- the data (N = 200 observations in J = 20 groups):
##
set.seed(seed = 2026)
n_groups <-  20
n_observations <-  200
group <-  rep(x = seq_len(n_groups), each = n_observations / n_groups)
x <-  rnorm(n = n_observations)
group_effect <-  rnorm(n = n_groups, sd = 0.6)
probability <-  plogis(q = -0.4 + 0.8 * x + group_effect[group])
stan_data <-  list(N = n_observations, J = n_groups, group = group, x = x,
                   y = rbinom(n = n_observations, size = 1, prob = probability))
##
## ---- the model, with its nuisance block named:
##
model <-  NicoStan::Nico_model$new(Model_type = "Stan",
                                    Stan_data_list = stan_data,
                                    Stan_model_file_path = model_file,
                                    nuisance_params = "z",
                                    sample_nuisance = TRUE)
##
## ---- fixed initial values of each of the 4 burn-in chains (the nuisance block z by name, in its own shape):
##
initial_values <-  lapply(X = seq_len(4), FUN = function(chain) {

        list(z = rep(x = 0, times = n_groups), alpha = 0.1 * (chain - 2.5), beta = 0, sigma = 0.6)

})
##
## ---- the fit:
##
model$sample(n_burnin = 125,
             n_iter = 250,
             n_chains_burnin = 4,
             n_chains_sampling = 4,
             n_superchains = 2,
             init_lists_per_chain = initial_values,
             burnin_algorithm = "CHESSR",
             diffusion_HMC = TRUE,
             partitioned_HMC = FALSE,
             metric_type_main = "Empirical",
             metric_shape_main = "diag",
             metric_type_nuisance = "uniform_diag",
             M_decay_type = "inverse",
             M_decay_power = 0.5,
             M_decay_scale = 1.13,
             ratio_M_main = 0.9,
             ratio_M_nuisance = 0.9,
             learning_rate = 0.05,
             learning_rate_initial = 0.1,
             n_threads_WCP_burnin = 1,
             n_threads_WCP_sampling = 1,
             adapt_delta = 0.80,
             n_refresh = 25,
             seed = 2026,
             stream = 2026,
             reorder_cols_MVP = FALSE)
##
## ---- the summaries:
##
fit_summary <-  model$summary(save_log_lik_trace = FALSE)
```

`NicoStan::Nico_model` and `NicoStan::MVP_model` are the same class (the script uses `MVP_model`).
`burnin_algorithm = "CHESSR"` is the ChEES-R criterion of
[Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3),
and `n_superchains = 2` gives the nested R-hat of [Margossian et al., 2024](https://arxiv.org/abs/2110.13017v6).

This model has no `reduce_sum()`, so each chain runs on one thread, with no chunks.
For a model that uses [`reduce_sum()`](https://mc-stan.org/docs/stan-users-guide/parallelization.html#reduce-sum)
(with the data `N` and `chunk_size`), NicoStan finds the optimal within-chain threads (WCP) and
$N_{\text{chunks}}$ of the burn-in and of the sampling itself, from the L2 and L3 caches of the computer,
either on their own before the fit or inside `$sample()` (when `n_threads_WCP_burnin`, `num_chunks_burnin`,
`n_threads_WCP_sampling` and `num_chunks_sampling` are not given); see step (d) of
[Example 3](#example-3-the-multivariate-ordered-probit-model-with-the-fused-ghk-function-and-with-bayesmvp).


### Example 2: several nuisance blocks


A model may have any number of nuisance blocks, declared anywhere in the `parameters` block;
they are given by name with `nuisance_params`, e.g., for random intercepts and random slopes
(with the `data` block of Example 1):

```stan
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma_intercept;
  real<lower=0> sigma_slope;
  vector[J] z_intercept;        // nuisance block 1
  vector[J] z_slope;            // nuisance block 2
}
model {
  z_intercept ~ std_normal();
  z_slope ~ std_normal();
  alpha ~ normal(0, 1.5);
  beta ~ normal(0, 1);
  sigma_intercept ~ normal(0, 1);
  sigma_slope ~ normal(0, 1);
  y ~ bernoulli_logit(alpha + sigma_intercept * z_intercept[group]
                      + (beta + sigma_slope * z_slope[group]) .* x);
}
```

```r
model <-  NicoStan::Nico_model$new(Model_type = "Stan",
                                    Stan_data_list = stan_data,
                                    Stan_model_file_path = "random_intercepts_and_slopes.stan",
                                    nuisance_params = c("z_intercept", "z_slope"),
                                    sample_nuisance = TRUE)
```

Note that the nuisance blocks of `nuisance_params` are sampled by NicoStan, so `sample_nuisance` must be `TRUE`.

The initial values of each block are given by name, in its own shape (e.g., `z_intercept = rep(0, J)`; for an
`array[E] vector[K]` block, a matrix with one row per term, $E \times K$, or a list of its $E$ vectors);
the initial values of a constrained block are given on its own, constrained scale, as for Stan;
a block left out of the initial values starts at 0 on its unconstrained scale.
Example 3 shows every step of a full fit (the priors, the nuisance blocks, the initial values, the optimal layouts
and the summaries).

With `nuisance_params`, NicoStan writes its `nico_reduce_sum` version of the model (and its C++ user header) next to
the model file. In it, the nuisance blocks are held by NicoStan, rather than declared as Stan parameters
(the blocks one after the other, each in Stan's own order of its values),
and every use of a block reads NicoStan's values where it is used; the rest of the model's code is kept as it is.
When the model uses `reduce_sum`, a nuisance block which is its sliced argument is then held by NicoStan inside the
chunks (see [nico_reduce_sum](#nico_reduce_sum-and-nico_map_rect) for what this gives).
Note that:

- **How many blocks:** any number (each one named in `nuisance_params`).
- **Which shapes:** `vector[E]`, `row_vector[E]`, `array[E] real`, `array[E] vector[K]`, `array[E] row_vector[K]`,
`matrix[R, C]` and `array[A] matrix[R, C]` blocks, and tuples of these (see below).
- **Constraints:** each of these may have the constraint `<lower = a>`, `<upper = b>`, `<lower = a, upper = b>`,
`<offset = a>`, `<multiplier = b>` or `<offset = a, multiplier = b>`, whose bounds do not use a nuisance block:
NicoStan then holds the block's unconstrained values, as Stan's own sampler does,
every value the model reads is constrained with Stan math's own transform,
and the log-Jacobian of the transform is added to the target.
Any other block (e.g., an array of tuples, or an array of more dimensions) stops with an error saying so.
- **Slicing:** Stan's `reduce_sum` slices arrays only, so a nuisance block which is the sliced argument of
`reduce_sum` must be an array (e.g., `array[N] real`, `array[N] vector[K]` or `array[N] row_vector[K]`).
- **Tuples:** a nuisance block may also be a
[tuple](https://mc-stan.org/docs/reference-manual/types.html#tuple-data-type),
so that blocks of different containers can be declared (and named in `nuisance_params`) at once, e.g.:

```stan
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma_intercept;
  real<lower=0> sigma_slope;
  tuple(vector[J], vector[J]) z;   // z.1: random intercepts, z.2: random slopes
}
model {
  z.1 ~ std_normal();
  z.2 ~ std_normal();
  ...
}
```

with `nuisance_params = c("z")`. Each component of the tuple (including those of any tuple inside it) is then held
as a nuisance block of its own, in the tuple's own order (which is also Stan's order of its values);
its initial values are given as the tuple, by its name, as a list with one element per component.
Note that an array of tuples (e.g., `array[N] tuple(real, vector[K])`) is not supported;
declare it as a tuple of arrays instead (e.g., `tuple(array[N] real, array[N] vector[K])`).
### Example 3: the multivariate ordered probit model, with the fused GHK function and with BayesMVP


The multivariate ordered probit (MVOP) model - i.e., a truncated multivariate normal for each subject, whose
truncation region is set by the subject's binary and ordinal results - can be written in Stan with one of
NicoSIMD's fused functions, `nico_LC_MVP_MVOP_GHK_log_lik`, which
computes the [GHK](https://doi.org/10.1016/0304-4076%2894%2901716-6) log likelihood of a chunk of subjects, and
its gradient, in one autodiff node.

It runs on any CPU with AVX-512 or AVX2, and on 64-bit ARM CPUs (e.g., Apple Silicon Macs), where NicoSIMD's
functions run with NEON instructions (through [SIMDe](https://github.com/simd-everywhere/simde)). On any other
CPU, NicoSIMD gives no user header, so a Stan model that calls the function cannot be built there.

The same function also takes 2 or 4 latent classes (i.e., the LC-MVP and the LC-MVOP), binary, ordinal and mixed
outcomes, each outcome's own covariates, missing results (coded -1, handled by the GHK method) and
interval-censored ordinal results.


This example fits a one-class MVOP to the real NHANES data (the 9575 people of the NHANES data in the
[hexbin](https://cran.r-project.org/package=hexbin) R package), with four outcomes, each with its own covariates:
iron deficiency, low albumin and cancer (binary), and anaemia (ordinal: the WHO categories of haemoglobin for each
sex, i.e., none / mild / moderate / severe).

The function is declared in the `functions` block without a body, and the nuisance block `u_raw` (one GHK value
for each subject and outcome) is the sliced argument of
[`reduce_sum_static`](https://mc-stan.org/docs/stan-users-guide/parallelization.html), so that everything whose
size grows with N is inside the chunks.

The priors are those of [BayesMVP](https://github.com/CerulloE1996/BayesMVP)'s MVOP model: normal priors on the
coefficients, an [LKJ](https://doi.org/10.1016/j.jmva.2009.04.008) prior on the correlation matrix and an [induced
Dirichlet](https://betanalpha.github.io/assets/case_studies/ordinal_regression.html) prior on the cutpoints of
each ordinal outcome.

The key parts of the Stan model (`inst/examples/models/one_class_MVOP_with_the_fused_GHK_log_likelihood.stan`)
are:

```stan
functions {
      ////
      //// ---- NicoSIMD's fused GHK log likelihood, declared without a body (its 20 arguments: the full file)
      ////
      real nico_LC_MVP_MVOP_GHK_log_lik( ... );
      ////
      //// ---- the partial sum of reduce_sum_static: the log likelihood of the subjects start, ..., end
      ////
      real partial_sum_of_the_GHK_log_likelihood_lpdf( array[] row_vector u_raw_slice, int start, int end,
                                                       ... ) {
            matrix[end - start + 1, 1] log_class_probability = rep_matrix(0.0, end - start + 1, 1);
            return nico_LC_MVP_MVOP_GHK_log_lik(
                         u_raw_slice, 1, intercept, coefficients, set_of_class_and_test,
                         covariates[:, :, start:end], n_covariates, cutpoints, set_of_class_and_test,
                         position_of_first_cutpoint_of_test, L_Omega, log_class_probability,
                         y[start:end], y[start:end], test_is_binary, n_categories_of_test, test_at_GHK_position,
                         Phi_type, overflow_threshold, underflow_threshold);
      }
}
parameters {
      array[N] row_vector[n_tests] u_raw;     //// the nuisance block (given with nuisance_params)
      vector[n_coefficients_total] beta_vec;  //// the coefficients of each outcome (its intercept first)
      cholesky_factor_corr[n_tests] L_Omega;
      vector<lower=C_raw_lower, upper=C_raw_upper>[n_cutpoints_total] C_raw;   //// first cutpoint, then log gaps
}
model {
      ...   //// the priors, including the induced Dirichlet prior on the cutpoints
      target += reduce_sum_static( partial_sum_of_the_GHK_log_likelihood_lpdf, u_raw, chunk_size, ... );
}
generated quantities {
      matrix[n_tests, n_tests] Omega = multiply_lower_tri_self_transpose(L_Omega);
}
```

NicoSIMD gives the user header and the build arguments for the CPU in use, so that the same R code runs on every
device.

The full R script (`inst/examples/Run_one_class_MVOP_with_the_fused_GHK_log_likelihood_and_BayesMVP.R`) builds the
NHANES outcomes and covariates (`y`, `X_of_each_outcome`, `n_covariates_of_test`), and then fits the model in five
steps: (a) the priors; (b) the nuisance parameters; (c) the initial values; (d) the optimal layouts of the burn-in
and of the sampling; and (e) the fit and its summaries.


(a) The priors: these are set in the Stan model's `model` block, and their values are passed to it as
data, so that they can be changed without editing the model (to change the form of a prior, edit the `model`
block):

```r
## ---- The priors (the same for NicoStan and BayesMVP, hence the same posterior):
prior_LKJ_eta                       <-  2     ## L_Omega ~ lkj_corr_cholesky(prior_LKJ_eta)
prior_mean_of_each_coefficient      <-  0     ## beta_vec ~ normal(prior_beta_mean_vec, prior_beta_sd_vec)
prior_SD_of_each_intercept          <-  2.5
prior_SD_of_each_other_coefficient  <-  1
prior_Dirichlet_alpha               <-  1     ## the induced Dirichlet prior on the cutpoints of each ordinal test
C_raw_lower                         <-  -10   ## the bounds of the first cutpoint and of the logs of the gaps
C_raw_upper                         <-  2.5
##
## ---- The priors of the coefficients as matrices (covariates x outcomes; the intercepts in the first row):
prior_beta_mean <-  matrix(prior_mean_of_each_coefficient, nrow = n_covariates_max, ncol = n_tests)
prior_beta_sd <-  matrix(prior_SD_of_each_other_coefficient, nrow = n_covariates_max, ncol = n_tests)
prior_beta_sd[1, ] <-  prior_SD_of_each_intercept
##
Stan_data_list <-  list(N                      = N,
                        n_tests                = n_tests,
                        test_is_binary         = c(1, 1, 1, 0),
                        n_categories_of_test   = c(2, 2, 2, 4),
                        y                      = y,
                        n_covariates_max       = n_covariates_max,
                        n_covariates_of_test   = n_covariates_of_test,
                        X                      = X_of_each_outcome,
                        ## (the priors' values)
                        prior_beta_mean        = prior_beta_mean,
                        prior_beta_sd          = prior_beta_sd,
                        prior_LKJ_eta          = prior_LKJ_eta,
                        prior_Dirichlet_alpha  = prior_Dirichlet_alpha,
                        C_raw_lower            = C_raw_lower,
                        C_raw_upper            = C_raw_upper,
                        ## (Phi_type 1: the exact normal CDF; the bounds of the log-scale tails)
                        Phi_type               = 1,
                        overflow_threshold     = 7.5,
                        underflow_threshold    = -7.5,
                        ## (NicoStan's reduce_sum data: N and chunk_size, which NicoStan sets for each layout)
                        chunk_size             = N)
```


(b) The nuisance parameters: the nuisance block `u_raw` (declared in the `parameters` block as `array[N]
row_vector[n_tests] u_raw;`) is given to NicoStan by name with `nuisance_params`; any number of nuisance blocks
can be given this way (e.g., `nuisance_params = c("z_intercept", "z_slope")`, see [Example
2](#example-2-several-nuisance-blocks)).

NicoStan then samples the nuisance blocks with [diffusion-pathspace
HMC](https://doi.org/10.1016/j.spa.2012.12.001) (`diffusion_HMC = TRUE` in `$sample()`), and the main parameters
with standard HMC.

Since `u_raw` is the sliced argument of `reduce_sum_static`, its values are held by NicoStan inside the chunks
(`nico_reduce_sum`), i.e., off Stan's main autodiff tape.

Note that NicoStan never chooses the nuisance blocks itself, so they are always named, as here:

```r
NicoSIMD_build <-  NicoSIMD::fn_include_folder_Stan_user_header_and_build_arguments_of_NicoSIMD_for_this_CPU()
model_NicoStan <-  NicoStan::Nico_model$new(Model_type            = "Stan",
                                            Stan_data_list        = Stan_data_list,
                                            Stan_model_file_path  = Stan_model_file_path,
                                            Stan_cpp_user_header  = NicoSIMD_build$Stan_user_header,
                                            make_args             = NicoSIMD_build$make_args,
                                            nuisance_params       = "u_raw",
                                            sample_nuisance       = TRUE)
```


(c) The initial values of each burn-in chain are given as a list, by parameter name, on each parameter's own
(constrained) scale, as for Stan; a nuisance block is given in its own shape (here, `u_raw` as an N x n_tests
matrix, one row per subject), and a block left out starts at 0 on the unconstrained scale:

```r
n_chains_burnin <-  4
C_raw_initial <-  c(1.0, log(0.5), log(1.5))   ## the first cutpoint of anaemia, then the logs of its 2 gaps
initial_values_NicoStan <-  rep(list(list(u_raw     = matrix(0, nrow = N, ncol = n_tests),
                                          beta_vec  = rep(0, sum(n_covariates_of_test)),
                                          L_Omega   = diag(n_tests),
                                          C_raw     = C_raw_initial)), n_chains_burnin)
```


(d) The optimal layouts of the burn-in and of the sampling: NicoStan finds the optimal number of within-chain
threads (WCP) and the optimal $N_{\text{chunks}}$, separately for the burn-in and for the sampling (and the number
of sampling chains, so that every CPU is used), from the equations of *Cache-aware chunking dramatically improves
parallel scaling for HMC: Application to multivariate probit model* (in preparation), which use the L2 and L3
caches of the computer it runs on.

It then checks them by timing a few layouts around them, all within at most max(0.5 s, 2000 x the model's own
seconds per gradient call). Nothing is chosen by hand.

The layouts can be found on their own, before the fit (`kind_of_tape = "nico_math"`, since the model calls a nico_
function; `"Stan_math"` for a model that does not):

```r
layouts_NicoStan <-
      NicoStan::fn_compute_burnin_and_sampling_layouts_of_Stan_model_within_a_budget_of_lp_grad_calls(
            model_so_file    = model_NicoStan$init_object$model_so_file,
            Stan_data_list   = Stan_data_list,
            init_object      = model_NicoStan$init_object,
            kind_of_tape     = "nico_math",
            n_chains_burnin  = n_chains_burnin)
## (layouts_NicoStan$n_threads_WCP_burnin, $num_chunks_burnin, $n_chains_sampling, $n_threads_WCP_sampling,
##  $num_chunks_sampling, and $seconds_spent_choosing_the_burnin_and_sampling_layouts)
```


(e) The fit, with these layouts carried over into `$sample()`, and its summaries (the sampler: ChEES-R,
`burnin_algorithm = "CHESSR"`, of [Hoffman et al. (2021)](https://proceedings.mlr.press/v130/hoffman21a.html)):

```r
model_NicoStan$sample(init_lists_per_chain     = initial_values_NicoStan,
                      n_burnin                 = 500,
                      n_iter                   = 500,
                      n_chains_burnin          = n_chains_burnin,
                      burnin_algorithm         = "CHESSR",
                      diffusion_HMC            = TRUE,
                      partitioned_HMC          = FALSE,
                      n_threads_WCP_burnin     = layouts_NicoStan$n_threads_WCP_burnin,
                      num_chunks_burnin        = layouts_NicoStan$num_chunks_burnin,
                      n_chains_sampling        = layouts_NicoStan$n_chains_sampling,
                      n_threads_WCP_sampling   = layouts_NicoStan$n_threads_WCP_sampling,
                      num_chunks_sampling      = layouts_NicoStan$num_chunks_sampling,
                      seed                     = 123)
fit_summary_NicoStan <-  model_NicoStan$summary(save_log_lik_trace = FALSE)
fit_summary_NicoStan$get_summary_main()                   ## the main parameters
fit_summary_NicoStan$get_summary_transformed()            ## the transformed parameters (beta and the cutpoints)
fit_summary_NicoStan$get_summary_generated_quantities()   ## the generated quantities (the correlation matrix)
```

Note that when these are left out (or set to `NULL`), NicoStan finds them itself, with the same function and within
the same time limit, as long as the model uses `reduce_sum` or `reduce_sum_static` (with `N` and `chunk_size` in its
data) or is a built-in BayesMVP model.


The same model with BayesMVP, i.e., with manual gradients: BayesMVP's built-in MVOP model has the same likelihood and
priors, but its gradients are derived by hand (rather than by autodiff). With the BayesMVP extension installed,
the same five steps are:

```r
## ---- (a) The priors, in model_args_list (each a list with one element per latent class; one class here), with
##      the same values as above:
model_args_list <-  list(y                             = y,
                         n_cat_per_ord_test            = 4,
                         X                             = list(X_of_each_outcome),
                         n_covariates_per_outcome_mat  = matrix(n_covariates_of_test, nrow = 1),
                         prior_coeffs_mean_mat         = list(prior_beta_mean),
                         prior_coeffs_sd_mat           = list(prior_beta_sd),
                         lkj_cholesky_eta              = matrix(prior_LKJ_eta, nrow = 1, ncol = 1),
                         prior_dirichlet_alpha         = list(matrix(prior_Dirichlet_alpha, nrow = 4, ncol = 1)),
                         C_raw_lower                   = C_raw_lower,
                         C_raw_upper                   = C_raw_upper,
                         Phi_type                      = "Phi")
##
## ---- (b) The nuisance parameters are built in (u_raw); sample_nuisance = TRUE samples them with
##      diffusion-pathspace HMC:
model_BayesMVP <-  BayesMVP::MVP_model$new(Model_type       = "MVOP",
                                           model_args_list  = model_args_list,
                                           sample_nuisance  = TRUE)
##
## ---- (c) The same initial values (BayesMVP's cutpoints are unconstrained by tanh, between the bounds):
C_unc_initial <-  atanh(2 * (C_raw_initial - C_raw_lower) / (C_raw_upper - C_raw_lower) - 1)
initial_values_BayesMVP <-  rep(list(list(u_raw                    = matrix(0, nrow = N, ncol = n_tests),
                                          beta                     = list(prior_beta_mean),
                                          Omega_unconstrained_vec  = list(rep(0, choose(n_tests, 2))),
                                          C_unc_vec                = list(C_unc_initial))), n_chains_burnin)
##
## ---- (d) The optimal layouts of the burn-in and of the sampling, found by BayesMVP from the same equations
##      (for a manual gradient), then checked by timing a few layouts around them:
burnin_layout_BayesMVP <-  BayesMVP::fn_compute_burnin_n_threads_WCP_and_num_chunks_for_BayesMVP_model(
                                 Model_type       = "MVOP",
                                 init_object      = model_BayesMVP$init_object,
                            n_chains_burnin  = n_chains_burnin)
sampling_layout_BayesMVP <-
      BayesMVP::fn_compute_sampling_n_chains_n_threads_WCP_and_num_chunks_for_BayesMVP_model(
            Model_type   = "MVOP",
            init_object  = model_BayesMVP$init_object)
## (burnin_layout_BayesMVP$n_threads_WCP_burnin, $num_chunks_burnin, $seconds_spent_choosing;
##  sampling_layout_BayesMVP$n_chains_sampling, $n_threads_WCP_sampling, $num_chunks_sampling,
##  $seconds_spent_choosing)
##
## ---- (e) The fit, with these layouts carried over into $sample(), and its summaries:
model_BayesMVP$sample(init_lists_per_chain     = initial_values_BayesMVP,
                      n_burnin                 = 500,
                      n_iter                   = 500,
                      n_chains_burnin          = n_chains_burnin,
                      burnin_algorithm         = "CHESSR",
                      diffusion_HMC            = TRUE,
                      partitioned_HMC          = FALSE,
                      n_threads_WCP_burnin     = burnin_layout_BayesMVP$n_threads_WCP_burnin,
                      num_chunks_burnin        = burnin_layout_BayesMVP$num_chunks_burnin,
                      n_chains_sampling        = sampling_layout_BayesMVP$n_chains_sampling,
                      n_threads_WCP_sampling   = sampling_layout_BayesMVP$n_threads_WCP_sampling,
                      num_chunks_sampling      = sampling_layout_BayesMVP$num_chunks_sampling,
                      seed                     = 123,
                      reorder_cols_MVP         = FALSE)
fit_summary_BayesMVP <-  model_BayesMVP$summary(save_log_lik_trace = FALSE)
fit_summary_BayesMVP$get_summary_main()
```

Here too, when the layouts are left out (or set to `NULL`), BayesMVP finds them itself.

The R script prints the posterior means of the correlation matrix from both fits, side by side (they should agree
within MCMC error).


### Example 4: network meta-analysis of test accuracy with multiple thresholds, with MetaOrdDTA's ordinal-bivariate model


[MetaOrdDTA](https://github.com/CerulloE1996/MetaOrdDTA)'s network meta-analysis (NMA) model of diagnostic test
accuracy, i.e., the NMA extension of the ordinal-bivariate model
([Cerullo et al, 2025](https://arxiv.org/abs/2505.23393)) with fixed-effects cutpoints,
which uses the arm-based NMA structure of Nyaga et al.
([ANOVA model for network meta-analysis of diagnostic test accuracy data](https://doi.org/10.1177/0962280216669182)),
is a [Stan](https://mc-stan.org/) model which NicoStan fits unchanged.
The model and MetaOrdDTA are described in
[Ordinal regression for meta-analysis of test accuracy: a flexible approach for utilizing all threshold data](https://arxiv.org/abs/2505.23393).
In this model, each test has one set of cutpoints per disease class, shared by every study.


Each study reports, for each of its tests, the number of non-diseased and of diseased patients above each of the
test's thresholds.
The thresholds a study did not report are coded -1: these are the "missing thresholds" the model is made for.


This example fits the model to simulated data: 4 ordinal anxiety screening tests (GAD-2, GAD-7, HADS and BAI) in
80 studies, each study with 1 to 3 of the tests (136 study-test pairs in all).
The data were simulated with MetaOrdDTA's own simulator (`R_fn_sim_NMA_data_with_covariates_varying()`), with a
design (which tests each study has, and the proportion of missing thresholds of each test) taken from a real NMA.


MetaOrdDTA prepares the data and the priors exactly as it gives them to Stan
(`MetaOrd_model$new(..., compile = FALSE)`: nothing is compiled or fitted by MetaOrdDTA here).
NicoStan then fits MetaOrdDTA's Stan model, `DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan`
([on GitHub](https://github.com/CerulloE1996/MetaOrdDTA/blob/main/inst/stan_models/stan_models_NMA/DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan)),
with its `#include` files from MetaOrdDTA's `stan_functions` folder.
The full R script,
`inst/examples/Run_network_meta_analysis_of_test_accuracy_ord_biv_fixed_cutpoints_with_MetaOrdDTA_and_NicoStan.R`,
reads the data and then fits the model in five steps: (a) the priors; (b) the nuisance parameters; (c) the
initial values; (d) the layouts; and (e) the fit and its summaries.

```r
simulated_NMA_data <-  readRDS(system.file("examples", "data",
                                           paste0("simulated_network_meta_analysis_of_four_ordinal_screening_",
                                                  "tests_with_missing_thresholds.rds"),
                                           package = "NicoStan"))
## (x[[t]][[c]]: test t, class c (1 = non-diseased, 2 = diseased), one row per study; its first column is the
##  number of patients of the class, the others the number above each threshold, -1 when it was not reported)
x <-  lapply(simulated_NMA_data$x, unname)
indicator_index_test_in_study <-  simulated_NMA_data$indicator_index_test_in_study
n_studies <-  simulated_NMA_data$n_studies
##
model_MetaOrdDTA <-  MetaOrdDTA::MetaOrd_model$new(x                              = x,
                                                   indicator_index_test_in_study  = indicator_index_test_in_study,
                                                   intercept_only                 = TRUE,
                                                   network                        = TRUE,
                                                   model_parameterisation         = "ord_biv",
                                                   random_thresholds              = FALSE,
                                                   Dirichlet_random_effects_type  = "fixed",
                                                   n_chains                       = 4,
                                                   compile                        = FALSE)
```


(a) The priors: these are set in the `model` block of the Stan model, and their values are passed to it as data.
The values below are MetaOrdDTA's defaults for this model (with its default probit link), written out so that
they can be changed; to change the form of a prior, edit the `model` block.
The cutpoints have an induced Dirichlet prior
([Betancourt, ordinal regression](https://betanalpha.github.io/assets/case_studies/ordinal_regression.html)),
and the between-study correlation an LKJ prior
([Stan's `lkj_corr_cholesky`](https://mc-stan.org/docs/functions-reference/correlation_matrix_distributions.html)):

```r
## ---- The priors (MetaOrdDTA's defaults for this model):
## (beta_mu[t][c, ] ~ normal(prior_beta_mu_mean[t][c, ], prior_beta_mu_SD[t][c, ]))
prior_mean_of_each_beta_mu    <-  0
prior_SD_of_each_beta_mu      <-  1
## (beta_sigma[c] ~ normal(0, prior_beta_sigma_SD[c]): half-normal, as beta_sigma >= 0)
prior_SD_of_each_beta_sigma   <-  1
## (to_vector(beta_tau_raw) ~ normal(0, to_vector(prior_beta_tau_SD)): half-normal, as beta_tau_raw >= 0)
prior_SD_of_each_beta_tau     <-  1
## (beta_L_Omega ~ lkj_corr_cholesky(prior_beta_corr_LKJ), beta_L_Omega made from beta_corr)
prior_LKJ_eta_of_beta_corr    <-  2
## (Ind_Dir_ord_prob ~ induced_dirichlet_given_C(C_vec_t, prior_dirichlet_alpha[c][t, ], ...): every alpha 1)
prior_Dirichlet_alpha         <-  1
##
priors <-  model_MetaOrdDTA$priors
for (t in seq_along(priors$prior_beta_mu_mean)) {
      priors$prior_beta_mu_mean[[t]][] <-  prior_mean_of_each_beta_mu
      priors$prior_beta_mu_SD[[t]][] <-  prior_SD_of_each_beta_mu
}
priors$prior_beta_sigma_SD[] <-  prior_SD_of_each_beta_sigma
priors$prior_beta_tau_SD[] <-  prior_SD_of_each_beta_tau
priors$prior_beta_corr_LKJ <-  prior_LKJ_eta_of_beta_corr
## (one matrix per class, tests x categories, as the Stan model declares it)
n_thr_max <-  model_MetaOrdDTA$internal_obj$outs_data$stan_data_list$n_thr_max
alpha_of_each_class <-  matrix(prior_Dirichlet_alpha, nrow = length(x), ncol = n_thr_max + 1)
priors$prior_dirichlet_alpha <-  list(alpha_of_each_class, alpha_of_each_class)
##
## ---- The data list, then the priors (names given twice kept once, as MetaOrdDTA does), with the model's
##      0 / 1 switches as numbers:
Stan_data_list <-  MetaOrdDTA:::R_fn_remove_duplicates_from_list(c(model_MetaOrdDTA$internal_obj$outs_data$
                                                                       stan_data_list,
                                                                   priors))
for (name_of_switch in c("softplus", "hetero_sigma", "compound_symmetry")) {
      Stan_data_list[[name_of_switch]] <-  as.integer(Stan_data_list[[name_of_switch]])
}
```


(b) The nuisance parameters: the model has two nuisance blocks, both of standard-normal between-study values (the z blocks):

```stan
parameters {
  matrix[2, n_studies] beta_eta_z;                 // each study's effect in each class
  array[2] vector[n_total_obs] beta_delta_z_vec;   // each study-test pair's effect in each class
  ...
}
```

with `n_total_obs` the number of study-test pairs.
They are given to NicoStan by name, with `nuisance_params = c("beta_eta_z", "beta_delta_z_vec")`.
The raw cutpoints `C_raw_vec` are a main parameter here, not a nuisance one: in this fixed-cutpoint model they do
not grow with the number of studies (the cutpoints are nuisance only in MetaOrdDTA's random-cutpoint models).
NicoStan samples the two nuisance blocks with diffusion-pathspace HMC
([Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001); `diffusion_HMC = TRUE` in `$sample()`), and the
main parameters with standard HMC.


NicoStan writes the version of the model with these two blocks held by NicoStan
(`DTA_NMA_Nyaga_ord_biv_FIXEDthr_nico_reduce_sum.stan`, next to the model; the rest of the model is unchanged), and
the `#include` files are found with `stanc_args`:

```r
Stan_model_file_path <-  file.path(tempdir(), "DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan")
file.copy(from = system.file("stan_models", "stan_models_NMA", "DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan",
                             package = "MetaOrdDTA"),
          to = Stan_model_file_path, overwrite = TRUE)
Stan_functions_folder <-  system.file("stan_functions", package = "MetaOrdDTA")
n_total_obs <-  sum(indicator_index_test_in_study)
model_NicoStan <-  NicoStan::Nico_model$new(Model_type            = "Stan",
                                            Stan_data_list        = Stan_data_list,
                                            Stan_model_file_path  = Stan_model_file_path,
                                            stanc_args            = list(paste0("--include-paths=",
                                                                                Stan_functions_folder)),
                                            nuisance_params       = c("beta_eta_z", "beta_delta_z_vec"),
                                            sample_nuisance       = TRUE)
```

Here this gives 432 nuisance parameters (2 x 80 studies + 2 x 136 study-test pairs) and 241 main parameters
(`beta_mu`: 8; `C_raw_vec`: 2 x 111 cutpoints, i.e., 6 + 21 + 21 + 63 thresholds of the 4 tests; `beta_sigma`: 2;
`beta_tau_raw`: 8; `beta_corr`: 1).


(c) The initial values of the burn-in chains are given by name: the nuisance blocks at 0 (i.e., every study at the
average), the raw cutpoints at 0, and the between-study SDs and the correlation small:

```r
n_index_tests <-  length(x)
initial_values_NicoStan <-  rep(list(list(beta_eta_z        = matrix(0, nrow = 2, ncol = n_studies),
                                          beta_delta_z_vec  = list(rep(0, n_total_obs), rep(0, n_total_obs)),
                                          beta_mu           = rep(list(matrix(0, nrow = 2, ncol = 1)),
                                                                  n_index_tests),
                                          C_raw_vec         = list(rep(0, sum(Stan_data_list$n_thr)),
                                                                   rep(0, sum(Stan_data_list$n_thr))),
                                          beta_sigma        = c(0.25, 0.25),
                                          beta_tau_raw      = matrix(0.25, nrow = n_index_tests, ncol = 2),
                                          beta_corr         = 0)),
                                4)
```


(d) The layouts: this model has no [`reduce_sum()`](https://mc-stan.org/docs/stan-users-guide/parallelization.html) (its N is the
number of studies, which is small), so every chain runs on one thread, without chunks, and NicoStan runs one chain
per CPU in the sampling.
For a model whose likelihood is in `reduce_sum()` chunks, see
[Example 3](#example-3-the-multivariate-ordered-probit-model-with-the-fused-ghk-function-and-with-bayesmvp), where
NicoStan finds the optimal number of within-chain threads (WCP) and the optimal $N_{\text{chunks}}$ of the burn-in
and of the sampling by itself, from the L2 and L3 caches of the computer.


(e) The fit and its summaries:

```r
model_NicoStan$sample(init_lists_per_chain     = initial_values_NicoStan,
                      n_burnin                 = 500,
                      n_iter                   = 500,
                      n_chains_burnin          = 4,
                      burnin_algorithm         = "CHESSR",
                      diffusion_HMC            = TRUE,
                      partitioned_HMC          = FALSE,
                      seed                     = 123)
fit_summary <-  model_NicoStan$summary(save_log_lik_trace = FALSE)
fit_summary$get_summary_main()
```

Note that when the layouts are left out (or set to `NULL`), NicoStan finds them itself, as long as the model uses
`reduce_sum()` or is a built-in BayesMVP model.


MetaOrdDTA also has its own NicoStan option, `model_MetaOrdDTA$sample(algorithm = "NicoStan", NicoStan_args =
list(...))`, which names the nuisance blocks of its own models by itself and fits the nico::math (AVX) version of
the model with the fused nico_ functions (`DTA_NMA_Nyaga_ord_biv_FIXEDthr_NicoStan_fused_AVX.stan`).
This example calls NicoStan directly instead, so that every step is shown.

### The example models


Every example below is in [inst/examples/](https://github.com/CerulloE1996/NicoStan/tree/main/inst/examples);
the Stan models are in [inst/examples/models/](https://github.com/CerulloE1996/NicoStan/tree/main/inst/examples/models).
Each model has a [Stan](https://mc-stan.org) file for Stan::math and, where it exists, a nico::math (AVX) file
(the `_avx.stan` file: the same model, with each Stan function swapped for its nico_ copy from NicoSIMD).
Each R script fits its model at the three sample sizes given at its top (`N_values`), which can be edited.

In every script, the nuisance blocks of the model (where it has any) are named with `nuisance_params`, in any
order and any number, as in the worked examples above; NicoStan never chooses them itself.


| Model | Nuisance block(s) | Stan::math | nico::math (AVX) | nico::math (AVX) with fused nico_ functions | R script (N) |
|---|---|---|---|---|---|
| Logistic regression with random intercepts | `z[J]` | [logistic_reg_rand_intercepts.stan](inst/examples/logistic_reg_rand_intercepts.stan) | - | - | [logistic_reg_rand_intercepts.R](inst/examples/logistic_reg_rand_intercepts.R) (N = 200, J = 20) |
| Stochastic volatility (discrete-time AR(1)) | `h_std[T]` | [stochastic_volatility_AR1.stan](inst/examples/models/stochastic_volatility_AR1.stan) | [stochastic_volatility_AR1_avx.stan](inst/examples/models/stochastic_volatility_AR1_avx.stan) (`nico_exp`) | - | [Run_stochastic_volatility_AR1.R](inst/examples/Run_stochastic_volatility_AR1.R) (T = 250, 1000, 4000) |
| Shared-frailty Cox survival | `log_frailty_raw[J]` | [Frailty_surv_shared_frailty_Cox.stan](inst/examples/models/Frailty_surv_shared_frailty_Cox.stan) | [Frailty_surv_shared_frailty_Cox_avx.stan](inst/examples/models/Frailty_surv_shared_frailty_Cox_avx.stan) (`nico_exp`) | - | [Run_Frailty_surv_shared_Cox.R](inst/examples/Run_Frailty_surv_shared_Cox.R) (N = 100, 250, 500) |
| Latent diffusion survival | `w[M]` | [Latent_diffusion_survival.stan](inst/examples/models/Latent_diffusion_survival.stan) | [Latent_diffusion_survival_avx.stan](inst/examples/models/Latent_diffusion_survival_avx.stan) (`nico_log`) | - | [Run_Latent_diffusion_survival.R](inst/examples/Run_Latent_diffusion_survival.R) (N = 100, 200, 800) |
| Joint longitudinal and survival | `b_raw[2, N_subj]` | [Joint_longitudinal_surv.stan](inst/examples/models/Joint_longitudinal_surv.stan) | [Joint_longitudinal_surv_avx.stan](inst/examples/models/Joint_longitudinal_surv_avx.stan) (`nico_exp`) | - | [Run_joint_longitudinal.R](inst/examples/Run_joint_longitudinal.R) (N = 25, 75, 200) |
| Hierarchical logistic regression | `beta_raw[K, 2]` | [hierarchical_logistic_regression.stan](inst/examples/models/hierarchical_logistic_regression.stan) | [hierarchical_logistic_regression_avx.stan](inst/examples/models/hierarchical_logistic_regression_avx.stan) (`nico_log1p_exp`) | - | [Run_hierarchical_logistic_regression.R](inst/examples/Run_hierarchical_logistic_regression.R) (N = 300, 1200, 4000) |
| Weibull survival | none | [standard_surv_Weibull.stan](inst/examples/models/standard_surv_Weibull.stan) | [standard_surv_Weibull_avx.stan](inst/examples/models/standard_surv_Weibull_avx.stan) (`nico_exp`) | - | [Run_standard_surv_Weibull.R](inst/examples/Run_standard_surv_Weibull.R) (N = 100, 250, 500) |
| Robust Student-t regression | none | [robust_regression_t4.stan](inst/examples/models/robust_regression_t4.stan) | [robust_regression_t4_avx.stan](inst/examples/models/robust_regression_t4_avx.stan) (`nico_log1p`) | - | [Run_robust_t4_regression.R](inst/examples/Run_robust_t4_regression.R) (N = 250, 1000, 3000) |
| Gaussian process regression (marginal) | none (the latent GP is integrated out) | [Gaussian_process.stan](inst/examples/models/Gaussian_process.stan) | [Gaussian_process_avx.stan](inst/examples/models/Gaussian_process_avx.stan) (`nico_exp`) | - | [Run_Gaussian_process.R](inst/examples/Run_Gaussian_process.R) (N = 40, 80, 160) |
| One-class multivariate ordered probit (the real NHANES data of the [hexbin](https://cran.r-project.org/package=hexbin) package) | `u_raw[N]` (row vectors) | - | - | `one_class_MVOP_with_the_fused_GHK_log_likelihood.stan` (NicoSIMD's fused GHK function) | `Run_one_class_MVOP_with_the_fused_GHK_log_likelihood_and_BayesMVP.R` (N = 9575) |
| Network meta-analysis of test accuracy, ordinal-bivariate model ([Cerullo et al, 2025](https://arxiv.org/abs/2505.23393)) with fixed-effects cutpoints ([MetaOrdDTA](https://github.com/CerulloE1996/MetaOrdDTA)) | `beta_eta_z`, `beta_delta_z_vec` | [DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan](https://github.com/CerulloE1996/MetaOrdDTA/blob/main/inst/stan_models/stan_models_NMA/DTA_NMA_Nyaga_ord_biv_FIXEDthr.stan) (in MetaOrdDTA) | - | [DTA_NMA_Nyaga_ord_biv_FIXEDthr_NicoStan_fused_AVX.stan](https://github.com/CerulloE1996/MetaOrdDTA/blob/main/inst/stan_models/stan_models_NMA/DTA_NMA_Nyaga_ord_biv_FIXEDthr_NicoStan_fused_AVX.stan) (in MetaOrdDTA) | `Run_network_meta_analysis_of_test_accuracy_ord_biv_fixed_cutpoints_with_MetaOrdDTA_and_NicoStan.R` (simulated data, 80 studies) |


The one-class multivariate ordered probit has no Stan::math version, because Stan has no fused GHK function;
its R script also fits the same model with BayesMVP's built-in MVOP model (manual gradients), with the same priors.
The network meta-analysis script fits the Stan::math version.

The model definitions, priors and nuisance blocks of each are described in
[MODEL_NOTES.md](inst/examples/MODEL_NOTES.md).
The full code of every example model and R script (each file a click away, with a Copy button) is on
[one page of the website](https://cerulloe1996.github.io/NicoStan/example_models_full_code.html).


### The BayesMVP models


With the [BayesMVP](https://github.com/CerulloE1996/BayesMVP) extension installed, each of its built-in
(manual-gradient) models has an R script, which fits it at N = 48, 150 and 500 (`N_values`, which can be edited):
[Run_MVP.R](inst/examples/Run_MVP.R), [Run_2LC_MVP.R](inst/examples/Run_2LC_MVP.R),
[Run_MVOP.R](inst/examples/Run_MVOP.R), [Run_2LC_MVOP.R](inst/examples/Run_2LC_MVOP.R) and
[Run_latent_trait.R](inst/examples/Run_latent_trait.R).

Furthermore, the quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP), which extends the LC-MVOP to two conditions at once
(i.e., its latent classes are the 2 x 2 combinations of the two conditions),
is in [four_class/](https://github.com/CerulloE1996/NicoStan/tree/main/inst/examples/four_class), with synthetic data
at N = 24, 48 and 96 ([Run_4LC_MVOP.R](inst/examples/Run_4LC_MVOP.R)).
Its Stan models are in [four_class/models/](https://github.com/CerulloE1996/NicoStan/tree/main/inst/examples/four_class/models):
the Stan::math version; the nico::math (AVX) version (`four_class_avx.stan`);
and the nico::math (AVX) version with the fused nico_ functions (`four_class_avx_fused.stan`, e.g.
`nico_normal_binary`, `nico_normal_interval` and `nico_truncated_normal_quantile_and_log_mass`).

The BayesMVP R package also has two example data sets:
binary data for the LC-MVP, simulated from real, publicly available COVID-19 data;
and ordinal data for the LC-MVOP, based on a real South African depression data set
(with the PHQ-9 and the CES-D-10 as the two ordinal index tests, and the MINI as the binary reference test).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## BayesMVP: multivariate probit models
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


The [BayesMVP R package extension](https://github.com/CerulloE1996/BayesMVP) to NicoStan provides specialised
implementations, with manually derived likelihood gradients hand-coded in C++, of some particularly difficult-to-sample
models; more specifically, it provides the following models:

- **MVP:** multivariate probit, using `Model_type = "MVP"`.
- **2LC-MVP:** 2-class multivariate probit, using `Model_type = "LC_MVP"`.
- **MVOP:** multivariate ordinal probit (which also supports mixed binary and ordinal outcomes), using `Model_type = "MVOP"`.
- **2LC-MVOP:** 2-class multivariate ordinal probit, using `Model_type = "LC_MVOP"`.
- **Latent trait:** the 2-class implementation, using `Model_type = "latent_trait"`.


These models handle correlated binary and/or ordinal outcomes, and their latent class extensions (LC-MVP, LC-MVOP) allow
diagnostic/screening test accuracy to be estimated when a perfect reference/gold standard is unavailable.

The correlation matrices use the flexible Cholesky parameterisation of [Sean Pinkney](https://github.com/spinkney)
([Pinkney, 2024](https://arxiv.org/abs/2405.07286)), which also allows the correlations to be constrained to be positive
(`corr_force_positive = TRUE`), as well as custom element-specific bounds (via the `lb_corr` and `ub_corr` arguments, with one
matrix per latent class).

Furthermore, any of the correlations can be fixed to known values, via the `known_values_indicator_list`
argument (which indicates which correlations are known) and the `known_values_list` argument (their values).


BayesMVP's models work through the subjects in chunks: the forward pass and the (manual) gradients of each chunk
are finished before the next chunk starts, in one workspace which is reused for every chunk
(one workspace per thread, with within-chain parallelisation, i.e., WCP),
so that, with the number of chunks chosen as below, each chunk's buffers stay in the CPU's L2 cache.

Similarly to the Stan models, the number of chunks and of within-chain threads of the burn-in and of the sampling
are found by BayesMVP itself, from the L2 and L3 caches of the computer, followed by a short timed check of the
layouts around them
(`BayesMVP::fn_compute_burnin_n_threads_WCP_and_num_chunks_for_BayesMVP_model()` and
`BayesMVP::fn_compute_sampling_n_chains_n_threads_WCP_and_num_chunks_for_BayesMVP_model()`, see
[Example 3](#example-3-the-multivariate-ordered-probit-model-with-the-fused-ghk-function-and-with-bayesmvp)),
or by `$sample()` when they are left out.

The log density and its gradient do not depend on the number of chunks: in the evaluation the sampler uses,
the largest relative difference from one chunk was 1.1e-14 (LC-MVP and LC-MVOP, with and without missing results,
with nico::math (AVX-512) and with Stan::math, at 2 to 64 chunks against 1 chunk; the check is
`inst/BayesMVP/tests/check_that_the_BayesMVP_manual_gradient_models_give_the_same_log_density_and_gradient_at_every_number_of_chunks.R`
in BayesMVP).


The ordinal latent class model is described in
[Meta-analysis of dichotomous and ordinal tests with an imperfect gold standard](https://doi.org/10.1002/jrsm.1567)
(Cerullo et al., 2022).
Furthermore, in
[Latent class multivariate probit and latent trait models for evaluating test accuracy without a gold standard: A simulation study](https://arxiv.org/abs/2509.18489)
(Cerullo et al., 2025), we compared the LC-MVP and latent trait models in a comprehensive simulation study,
in which the models were fitted using [BayesMVP](https://github.com/CerulloE1996/BayesMVP).


<!-- The **4LC-MVOP** model handles two related latent conditions. -->
<!-- It has a Stan implementation and a partial-manual-gradient/fused-function version. -->
<!-- Its partial-manual-gradient implementation runs through Stan/NicoStan, -->
<!-- whilst the five models above also have native BayesMVP implementations.  -->
<!-- Development and applications of 4LC-MVOP are covered in separate papers,  -->
<!-- whilst the model also provides a larger example for the general NicoStan sampler. -->


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Dynamic column reordering
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


For the built-in multivariate probit models (`MVP`, `MVOP`, `LC_MVP`, `LC_MVOP` and `CLC_MVOP`), BayesMVP chooses
the order of the outcomes/tests (i.e., the columns of `y`) dynamically before the main burn-in.
This is enabled by default in the R6 `$sample()` method (`reorder_cols_MVP = NULL` resolves to `TRUE` for these
models, and also for a user-supplied Stan model whose data list includes a `latent_test_order` field; set
`reorder_cols_MVP = FALSE` to keep the original column order).

The statistical model itself is completely invariant to the order of the outcomes: permuting the columns of `y`
(together with the corresponding priors, covariates, correlation bounds, known correlations and cutpoints) simply
relabels the outcomes and leaves the posterior distribution over the constrained parameters mathematically unchanged.
However, the **unconstrained parameterisation** which [HMC](https://arxiv.org/abs/1206.1901) actually explores is
strongly asymmetric in the column order - and hence so is the sampling efficiency of HMC.

Importantly, dynamic column reordering provides an **algorithmic (statistical-geometry) gain** in effective sample
size per gradient evaluation (ESS/grad), rather than a raw computational speed-up per gradient evaluation.
Each log-posterior and gradient evaluation performs the same floating-point work in any column order; by putting the
unconstrained posterior into a much better-conditioned geometry, HMC mixes far more efficiently per gradient, so
this speed-up multiplies directly on top of BayesMVP's computational speed-ups (hand-coded gradients, cache-aware
chunking and SIMD vectorisation).


### How it works

Before the main burn-in begins, `$sample()` runs a short fixed-trajectory pre-burn-in (by default
`pre_burnin_n_iter = 50` iterations, with `pre_burnin_L = 10` leapfrog steps per iteration) on the data in the
original column order. Its sole purpose is to obtain rough estimates of the within-class correlation matrices
$\hat{\Omega}_c$ and, for the built-in models, the probit linear predictors and ordinal cutpoints.

Using those rough pre-burn-in estimates, BayesMVP chooses a permutation of the outcome columns according to
`test_order_rule_for_reorder_cols_MVP`:

- **Binary models (`LC_MVP`, `MVP`):** the default rule
  (`"most_nearly_deterministic_test_last_then_greedy_correlation_order"`) scores each outcome by its tail
  extremeness - the sum over classes of the mean absolute probit linear predictor - and places the most nearly
  deterministic outcome **last**. The remaining outcomes are ordered by a greedy pair-first correlation rule
  (adapted from the C-vine selection heuristic of Dissmann et al., 2013): taking the class with the largest
  maximum absolute correlation, it places the most strongly correlated pair first, and then iteratively appends
  whichever remaining outcome has the largest sum of squared correlations with the outcomes already placed.
- **Ordinal and mixed binary/ordinal models (`LC_MVOP`, `MVOP`, `CLC_MVOP`):** the default rule
  (`"test_with_largest_tail_category_distance_from_latent_mean_last_then_greedy_correlation_order"`) generalises
  the binary measure to mixed binary and ordinal outcomes on a common scale. For each outcome, class and subject,
  it computes the probability-weighted distance from the class-conditional latent mean to any tail categories
  (categories whose cutpoint interval does not contain that latent mean), places the outcome with the largest
  such distance **last**, and orders the remaining outcomes by the greedy correlation rule (for a binary outcome,
  this reduces identically to the binary rule).
- **Other rules and overrides:** the pure greedy correlation rule is available via
  `test_order_rule_for_reorder_cols_MVP = "greedy_correlation_order"` (which is also the default for
  user-supplied Stan models without `latent_test_order`), whilst for Stan models declaring `latent_test_order`
  the default rule (`"tests_missing_for_most_people_last_then_greedy_correlation_order"`) places outcomes missing
  for more than half of the subjects last and applies the greedy correlation order within each group. A manual
  order can also be supplied via `test_perm_override`, and `eps_reinit_after_pre_burnin` controls whether the
  step size is re-initialised after reordering.

Once the permutation is chosen, BayesMVP automatically re-lays out every test-indexed input (`y`, covariates `X`,
coefficient priors, correlation bounds `lb_corr` / `ub_corr`, correlation priors, known-correlation entries, ordinal
metadata/cutpoints and chain initial values, including mapping `u_raw` and `Omega_unconstrained_vec` into the
fitted order) before running the main burn-in and sampling.
After sampling finishes, all posterior summaries and traces (coefficients, cutpoints, correlation matrices,
sensitivities, specificities and generated quantities) are mapped back into the **original** outcome order
automatically (whilst the chosen permutation and its inverse are stored in `test_perm` and `test_inv_perm`).


### Why column order has such a large effect on HMC efficiency

In a multivariate probit model with $T$ outcomes, each subject's latent Gaussian vector satisfies
$z_n = \mu_{n, c} + L_c \eta_n \sim N(\mu_{n, c}, \Omega_c)$ in class $c$, where $L_c$ is the lower-triangular
Cholesky factor of $\Omega_c$ ($\Omega_c = L_c L_c^\top$) and $\eta_n \sim N(0, I_T)$.
To sample the model with HMC without discontinuous truncation constraints, BayesMVP uses the
[GHK](https://en.wikipedia.org/wiki/GHK_algorithm) transformation, which maps an $N \times T$ matrix of
unconstrained standard-normal nuisance parameters (`u_raw`) to $u_{n, t} \in (0, 1)$ and constructs the truncated
latent variables $\eta_{n, 1}, \dots, \eta_{n, T}$ sequentially from column $1$ to column $T$.
For outcome $1$, the conditional mean is $\mu_{n, c, 1}$ and the conditional standard deviation is $L_{c, 11} = 1$;
for each subsequent outcome $t = 2, \dots, T$, its conditional mean depends on all preceding latent variables
$\eta_{n, 1}, \dots, \eta_{n, t - 1}$,

$$
m_{n, c, t} = \mu_{n, c, t} + \sum_{j = 1}^{t - 1} L_{c, t j}\,\eta_{n, j},
\qquad L_{c, t t} = \sqrt{1 - \sum_{j = 1}^{t - 1} L_{c, t j}^2},
$$

so its standardised truncation bounds for $\eta_{n, t}$ are $(a_{n, c, t} - m_{n, c, t}) / L_{c, t t}$ and
$(b_{n, c, t} - m_{n, c, t}) / L_{c, t t}$.

The unconstrained geometry that HMC samples therefore depends strongly on the column order through two coupled
mechanisms:

- **Firstly, sequential conditioning and tail-curvature propagation in GHK:**
  When the most strongly correlated outcomes sit at the start of the GHK sequence, the main shared latent variation
  is absorbed immediately in the leading columns, where the conditional standard deviations $L_{c, t t}$ remain
  close to $1$ and the truncation bounds are not yet distorted by earlier weakly related outcomes. Conversely,
  placing strongly correlated pairs late forces their dependence through smaller residual standard deviations
  $L_{c, t t}$ on top of accumulated earlier latent values, amplifying posterior coupling and curvature between the
  $N \times T$ nuisance parameters and the main parameters.
  At the same time, for an outcome which is nearly deterministic in one or both classes (e.g., a binary test with
  sensitivity or specificity close to $1$, or an outcome whose tail categories lie far from the latent mean), each
  rare discordant observation has a truncation interval deep in the tail (small probability $p$). Evaluating the
  inverse normal CDF $\Phi^{-1}$ in that deep tail produces a steep, strongly non-linear function of both `u_raw`
  and the main parameters. If such an outcome sits early in the GHK sequence, its steep, high-curvature latent
  value $\eta_{n, t}$ propagates through $L_{c, k t}\,\eta_{n, t}$ into the truncation bounds of every later
  outcome $k > t$ across all $N$ subjects; placed **last**, no other outcome conditions on it, cutting off that
  propagation completely.
- **Secondly, the triangular structure of the Cholesky correlation parameterisation:**
  The column order simultaneously determines the ordering of the lower-triangular factor $L_c$ in Sean Pinkney's
  flexible bounded Cholesky correlation parameterisation ([Pinkney, 2024](https://arxiv.org/abs/2405.07286)).
  Because the unconstrained correlation parameters build $L_c$ sequentially entry by entry along the lower triangle
  - each off-diagonal entry being parameterised conditionally on the entries before it - placing the most strongly
  correlated outcomes first allows the largest dependencies to be carried directly by the leading entries of $L_c$
  (for instance, $L_{c, 21} = \Omega_{c, 21}$ directly), rather than indirectly through chains of conditional
  partial correlations and shrunken residual standard deviations $L_{c, t t}$. This markedly reduces non-linear
  ridges and funnels in the unconstrained correlation space, allowing HMC to use larger step sizes and/or shorter
  trajectories with much lower autocorrelation.


### What determines the size of the gain

At least three factors determine how dramatic the ESS/grad improvement from dynamic column reordering is:

- **Sample size ($N$):** because $N \times T$ nuisance variables are coupled to the main parameters through the GHK
  recursion, larger $N$ concentrates the likelihood more tightly and amplifies order-induced curvature across more
  subjects; hence, the bigger $N$ is, the larger the gains.
- **Number of outcomes ($T$):** with $T$ outcomes, the GHK conditioning chain has depth $T - 1$ and there are
  $T(T - 1) / 2$ correlations per class, so a suboptimal column order compounds over more sequential steps; hence,
  the more outcomes there are, the more dramatic the gains.
- **Strength of the correlations:** when the outcomes are nearly independent ($\Omega_c \approx I$), the
  off-diagonal Cholesky entries $L_{c, t j}$ are close to zero and column order makes little difference; the
  stronger the within-class correlations are, the tighter the sequential coupling in both GHK and $L_c$, and the
  more dramatic the gains.

Even with only 3 outcomes, the gains can already be substantial:

- **2LC-MVOP (3 outcomes: 2 ordinal and 1 binary, $N = 5000$):** dynamic column reordering gives a
  **~1.5x** (approximately 50% faster) gain in ESS per gradient evaluation.
- **Binary 2LC-MVP (COVID-19 dataset, 6 binary outcomes, $N = 10,000$):** dynamic column reordering gives a
  **~5-10x** (approximately 5- to 10-fold) gain in ESS per gradient evaluation.

See the [BayesMVP README](https://github.com/CerulloE1996/BayesMVP#automatic-test-column-reordering)
for further details.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Benchmarks
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


### NicoStan vs Stan at large N: up to 100-fold faster, and up to 250-fold faster with NicoSIMD


The tables below give NicoStan's speed-up over Stan (NUTS) in the sampling time per effective sample, at three N of
each model, on both machines (local-HPC: AMD EPYC 9654, 96 cores and 192 threads; laptop: AMD Ryzen 7 5800H).
At large N, even with Stan's own maths functions (i.e., without NicoSIMD; table (4)), NicoStan is up to 100-fold
faster than Stan (e.g., the hierarchical logistic regression and the graded response IRT model), and with NicoSIMD's
fused functions (table (1)) up to 250-fold faster (the 4LC-MVOP).
The speed-ups grow with N, since chunking keeps each chain's working set in the CPU's caches, whereas the working set
of the standard (non-chunked) Stan model grows with N and spills into main RAM
(see [Why chunking: the CPU caches](#why-chunking-the-cpu-caches)).


The first four tables below are an estimate, made without new runs, of NicoStan's speed-up over Stan (NUTS) in
the sampling time per effective sample (the burn-in, which is shorter for NicoStan, is left out), at three N of each
model, on each machine.
Each value is NicoStan's speed-up per gradient over the standard (i.e., non-chunked) Stan model, times NicoStan's minimum ESS per gradient
over Stan's (i.e., the best NicoStan configuration over the best Stan configuration, over every warm-up / burn-in
length).
The speed-up per gradient is that of the faster of NicoStan's two chunking methods, auto-chunking and
`nico_reduce_sum` (see
[Auto-chunking over the standard (i.e., non-chunked) Stan model](#auto-chunking-over-the-standard-non-chunked-stan-model) and
[nico_reduce_sum over the standard (i.e., non-chunked) Stan model](#nico_reduce_sum-over-the-standard-non-chunked-stan-model)), from the same saved
timings.
The versions with fused functions (the nico::math model with the fused nico_ functions, and the Stan::math model
with Stan's fused functions) are compared with the standard (i.e., non-chunked) Stan model with Stan's fused functions, and the versions
without fused functions with the standard (i.e., non-chunked) Stan model without them.

NicoStan's minimum ESS per gradient over Stan's is:

- For the models with a nuisance block (Shared-frailty Cox survival, Hierarchical logistic regression, Graded
response IRT and 4LC-MVOP), which NicoStan samples with diffusion HMC: that of the binary latent class multivariate
probit (LC-MVP) model, from the benchmark of
*Cache-aware chunking dramatically improves parallel scaling for HMC: Application to multivariate probit model*
(in preparation), with diffusion HMC, at the largest N measured up to the N of the column (local-HPC: 3.68x at
N = 500, 2.54x at N = 2500, from 3 of its 24 configurations, and 11.21x at N = 10,000; laptop: 4.43x, 3.96x and
7.43x), except at N = 500 for the Shared-frailty Cox survival and Hierarchical logistic regression models, which use
their own (1.68x and 1.66x, measured in the benchmark below); with diffusion HMC the gain over Stan grows with N,
hence the values at the larger N (which use those of N = 10,000) are likely to be underestimates.
- For the models without one (Robust Student-t regression and Weibull survival), which NicoStan samples with standard
HMC: their own (2.04x and 1.53x, measured in the benchmark below), at every N; note that NicoStan's minimum ESS per
gradient is higher than Stan's even with standard HMC, since its burn-in algorithms (ESJD-rate, ChEES-R and SNAPER;
see [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc)) are more efficient
than that of NUTS.

**Bold**: 10x or more.

(1) nico::math with the fused nico_ functions, over the standard (i.e., non-chunked) Stan model with Stan's fused functions:

| Model | local-HPC, N = 500 | local-HPC, middle N | local-HPC, larger N | laptop, N = 500 | laptop, middle N | laptop, larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox<br><sub>N = 500 / 10,000 / 100,000</sub> | 3.2x | **15.4x** | **25.4x** | 2.3x | 6.3x | **11.5x** |
| Robust Student-t<br><sub>N = 500 / 10,000 / 100,000</sub> | **11.0x** | **15.8x** | **60.3x** | **11.0x** | **10.7x** | **36.8x** |
| Weibull survival<br><sub>N = 500 / 10,000 / 100,000</sub> | 6.3x | 9.1x | **36.0x** | 5.9x | 5.6x | **21.0x** |
| Hierarchical logistic<br><sub>N = 500 / 10,000 / 100,000</sub> | 3.6x | **20.1x** | **120.8x** | 4.4x | **14.7x** | **50.8x** |
| Graded response IRT<br><sub>N = 500 / 5000 / 50,000</sub> | **19.6x** | **17.6x** | **130.6x** | **19.9x** | **20.5x** | **54.6x** |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP)<br><sub>N = 500 / 5000 / 50,000</sub> | **45.9x** | **44.9x** | **277.2x** | **37.3x** | **41.2x** | **126.2x** |

(2) nico::math without fused functions, over the standard (i.e., non-chunked) Stan model without fused functions:

| Model | local-HPC, N = 500 | local-HPC, middle N | local-HPC, larger N | laptop, N = 500 | laptop, middle N | laptop, larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.1x | **18.3x** | **34.0x** | 3.0x | **10.6x** | **15.2x** |
| Robust Student-t<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.8x | 5.9x | **14.6x** | 3.5x | 6.9x | **10.5x** |
| Weibull survival<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.9x | 5.0x | **12.2x** | 2.1x | 4.1x | 8.6x |
| Hierarchical logistic<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.6x | **80.0x** | **113.6x** | 2.9x | **31.5x** | **54.0x** |
| Graded response IRT<br><sub>N = 500 / 5000 / 50,000</sub> | **10.6x** | **15.5x** | **115.2x** | **12.7x** | **12.9x** | **50.8x** |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP)<br><sub>N = 500 / 5000 / 50,000</sub> | **11.0x** | **10.1x** | **55.7x** | 9.2x | 8.9x | **22.7x** |

(3) Stan::math with Stan's fused functions, over the standard (i.e., non-chunked) Stan model with Stan's fused functions:

| Model | local-HPC, N = 500 | local-HPC, middle N | local-HPC, larger N | laptop, N = 500 | laptop, middle N | laptop, larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.3x | 5.2x | **20.1x** | 1.2x | 4.6x | 9.1x |
| Robust Student-t<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.5x | 2.6x | 9.3x | 2.6x | 2.6x | 8.1x |
| Weibull survival<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.6x | 1.6x | 6.2x | 1.8x | 1.6x | 5.5x |
| Hierarchical logistic<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.6x | **10.6x** | **44.6x** | 1.9x | 7.2x | **21.5x** |
| Graded response IRT<br><sub>N = 500 / 5000 / 50,000</sub> | 3.5x | 2.6x | **20.8x** | 4.4x | 4.1x | **11.1x** |

(4) Stan::math without fused functions, over the standard (i.e., non-chunked) Stan model without fused functions:

| Model | local-HPC, N = 500 | local-HPC, middle N | local-HPC, larger N | laptop, N = 500 | laptop, middle N | laptop, larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.8x | **16.7x** | **32.6x** | 2.4x | **10.2x** | **15.1x** |
| Robust Student-t<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.5x | 5.2x | **11.9x** | 3.3x | 6.0x | 9.1x |
| Weibull survival<br><sub>N = 500 / 10,000 / 100,000</sub> | 1.7x | 4.8x | **11.4x** | 2.0x | 4.0x | 8.1x |
| Hierarchical logistic<br><sub>N = 500 / 10,000 / 100,000</sub> | 2.3x | **72.0x** | **104.7x** | 2.7x | **31.9x** | **50.3x** |
| Graded response IRT<br><sub>N = 500 / 5000 / 50,000</sub> | 9.4x | **14.4x** | **98.1x** | **11.6x** | **10.7x** | **45.9x** |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP)<br><sub>N = 500 / 5000 / 50,000</sub> | 9.8x | 9.4x | **46.5x** | 8.5x | 8.2x | **21.1x** |

The 4LC-MVOP has only the standard (i.e., non-chunked) Stan model without fused functions, hence in table (1) it is compared with that
model; it is not in table (3), since none of its versions uses Stan's fused functions.
The Stochastic volatility, Latent diffusion survival, Joint longitudinal and survival and Gaussian process
regression models are not in the auto-chunking and `nico_reduce_sum` tables, hence they have no estimate at these N.


### Earlier results: the latent class models of BayesMVP


In our initial tests, NicoStan, combined with the [BayesMVP extension](https://github.com/CerulloE1996/BayesMVP),
was **over 150x faster than [Stan](https://mc-stan.org/)**, and around **50x more efficient than [Mplus](https://www.statmodel.com/)**.
These numbers are for the latent class multivariate probit model (LC-MVP),
using an N = 10,000 simulated binary dataset with 6 binary tests in total (hence a total of 60,000 observations),
which is based on real, publicly available COVID-19 data.
These models (LC-MVP) are used in both human and veterinary medicine for estimating diagnostic and screening test accuracy
without a perfect gold standard.


For our ordinal example dataset (using the LC-MVOP model),
which is based on a real dataset on three tests to screen for and/or diagnose depression
(more specifically, the MINI as the imperfect gold standard, and the PHQ-9 and CES-D-10 as the two ordinal tests),
for N = 5000 (hence 15,000 observations in total, since there are 3 tests), we found that NicoStan with BayesMVP
(using the LC-MVOP model) was **over 50x more efficient than Stan** and **over 1000x more efficient than Mplus**.
The latter is because, despite being very efficient for the binary LC-MVP,
the Gibbs-based algorithm of Mplus struggles greatly with ordinal outcomes,
and Mplus does not allow ordinal outcomes with more than 10 categories;
hence, we had to group categories together just to attempt to measure its efficiency.
Note that this is not ideal: we would never recommend grouping categories in real-life data analysis,
nor would we suggest assuming continuity just because there are a lot of categories
(especially for single studies and for latent class models).


Furthermore, even when using NicoStan **without** BayesMVP
(i.e., using the `.stan` model file directly, without the hand-coded C++ gradients and the AVX functions),
we still found that NicoStan was **over 10x more efficient than Stan** (via [cmdstanr](https://mc-stan.org/cmdstanr/)),
for both the LC-MVP and the LC-MVOP examples described above.
These fits use Stan::math (i.e., Stan's own C++ maths library), so the gains come from the sampler and its burn-in adaptation.
The nico::math (AVX) versions, i.e., the same models with the AVX2 / AVX-512 nico_ functions of NicoSIMD
(which BayesMVP uses), give a further route to speeding things up.


The fuller benchmarks of the NicoStan paper (in preparation) compare:


- Stan (NUTS, via cmdstanr),
fitted using the default NUTS-HMC algorithm ([Hoffman and Gelman, 2014](https://www.jmlr.org/papers/v15/hoffman14a.html)).
- NicoStan, using the same Stan model with Stan::math.
- NicoStan, using the same Stan model with nico::math (AVX2 and/or AVX-512, on CPUs that support them).


All of these comparisons use the same data, priors and initial values.
The results will report sampling efficiency in terms of effective sample size (ESS); more specifically:
(i) sampling ESS/sec;
(ii) the time taken to reach a minimum ESS of 100, 1000 and 10,000; and
(iii) sampling ESS per gradient evaluation (ESS/grad).
Furthermore, we will report the warm-up (Stan) and burn-in (NicoStan) costs,
as well as convergence diagnostics (e.g., R-hat and nested R-hat [nR-hat]; [Margossian et al., 2024](https://arxiv.org/abs/2110.13017v6)),
alongside the computational settings.



### Stan vs NicoStan, with diffusion HMC and with standard HMC, on eight general models


We compared NicoStan with Stan (i.e., NUTS, via cmdstanr) in terms of wall-clock time on eight models,
using the same Stan model files, data and initial values
(from the NicoStan paper, *NicoStan: between-chain adaptive hybrid diffusion-pathspace HMC for general Stan models*, in preparation).
Five of these models have a nuisance block:

- A stochastic volatility model (`stochastic_volatility`, T = 1000; SV;
example model file [stochastic_volatility_AR1.stan](inst/examples/models/stochastic_volatility_AR1.stan));
- A shared-frailty Cox model (`shared_frailty_Cox_survival`, N = 250; COX;
example model file [Frailty_surv_shared_frailty_Cox.stan](inst/examples/models/Frailty_surv_shared_frailty_Cox.stan));
- A latent diffusion survival model (`latent_diffusion_survival`, N = 200; LDS;
example model file [Latent_diffusion_survival.stan](inst/examples/models/Latent_diffusion_survival.stan));
- A joint longitudinal and survival model (`joint_longitudinal_survival`, N = 75; JLS;
example model file [Joint_longitudinal_surv.stan](inst/examples/models/Joint_longitudinal_surv.stan));
- A hierarchical logistic regression (`hierarchical_logistic_regression`, N = 1200; HLR;
example model file [hierarchical_logistic_regression.stan](inst/examples/models/hierarchical_logistic_regression.stan)).

The other three do not:

- A Gaussian process regression (`Gaussian_process_regression`, N = 80; GP;
example model file [Gaussian_process.stan](inst/examples/models/Gaussian_process.stan));
- A Weibull survival model (`Weibull_survival`, N = 250; WEI;
example model file [standard_surv_Weibull.stan](inst/examples/models/standard_surv_Weibull.stan));
- A robust regression with t₄ errors (`robust_Student_t_regression`, N = 1000; RT4;
example model file [robust_regression_t4.stan](inst/examples/models/robust_regression_t4.stan)).


For the models with a nuisance block, NicoStan sampled the nuisance block using either diffusion HMC
(i.e., hybrid HMC; NicoStan's default; see [Models with nuisance parameters](#models-with-nuisance-parameters-and-diffusion-pathspace-hmc))
or standard HMC;
for the models without one, NicoStan sampled all of the parameters using standard HMC.
NicoStan used its default trajectory-length criterion, ChEES-R
(see [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc)).


Both samplers used 4 chains for the warm-up (Stan) or burn-in (NicoStan), followed by 180 sampling chains of 100 iterations each
(45 sampling chains starting from the final state of each warm-up / burn-in chain),
one fit at a time on a 96-core (192-thread) machine, with 5 seeds per configuration.
Stan ran in two stages: the warm-up with 4 chains, then the sampling with 180 chains, each using the step size,
metric and final state of its warm-up chain (adaptation off); adapt_delta = 0.8, maximum tree depth 10,
and 250, 500 or 1000 warm-up iterations (vs. NicoStan's 125, 250 or 500 burn-in iterations,
since we found Stan's warm-up to be unreliable with only 125 iterations).


For the shared-frailty Cox survival model, both samplers evaluated the log-likelihood in 3 chunks
(using [reduce_sum_static](https://mc-stan.org/docs/stan-users-guide/parallelization.html)),
as given by NicoStan's cache-based chunking rule (`fn_compute_initial_N_chunks()`) for 180 chains;
for the other seven models, the rule gave 1 chunk.


The table below gives NicoStan's minimum ESS per 1000 sampling gradient evaluations over Stan's, measured in the
benchmark above (at the N of each model), at each warm-up / burn-in length.
The quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP) was not part of this benchmark:
its rows are those of the latent class multivariate ordinal probit (LC-MVOP) model, from the benchmark of
*Cache-aware chunking dramatically improves parallel scaling for HMC: Application to multivariate probit model*
(in preparation; N = 250, laptop; every NicoStan run of this model in it used diffusion HMC and 125 or 250
burn-in iterations).
**Bold**: the higher of the two NicoStan columns of the row (and any within 1% of it).


The minimum ESS per 1000 sampling gradient evaluations of NicoStan over that of Stan (NUTS), as measured (higher is better):

| Model | Stan warm-up iterations | NicoStan burn-in iterations | NicoStan, ChEES-R, diffusion HMC | NicoStan, ChEES-R, standard HMC |
|---|---:|---:|---:|---:|
| Stochastic volatility | 250 | 125 | **1.6x** | 1.1x |
| Stochastic volatility | 500 | 250 | **1.9x** | 1.4x |
| Stochastic volatility | 1000 | 500 | **1.8x** | 1.1x |
| Shared-frailty Cox survival | 250 | 125 | **1.2x** | 0.8x |
| Shared-frailty Cox survival | 500 | 250 | 1.3x | **1.4x** |
| Shared-frailty Cox survival | 1000 | 500 | **1.7x** | 1.1x |
| Latent diffusion survival | 250 | 125 | 2.6x | **2.7x** |
| Latent diffusion survival | 500 | 250 | **2.6x** | 2.3x |
| Latent diffusion survival | 1000 | 500 | **3.1x** | 2.6x |
| Joint longitudinal and survival | 250 | 125 | 1.3x | **1.3x** |
| Joint longitudinal and survival | 500 | 250 | **1.6x** | 1.3x |
| Joint longitudinal and survival | 1000 | 500 | **1.2x** | 1.0x |
| Hierarchical logistic regression | 250 | 125 | **1.7x** | 1.4x |
| Hierarchical logistic regression | 500 | 250 | **1.8x** | 1.4x |
| Hierarchical logistic regression | 1000 | 500 | **1.6x** | 1.3x |
| Gaussian process regression | 250 | 125 | (no nuisance block) | **1.2x** |
| Gaussian process regression | 500 | 250 | (no nuisance block) | **1.3x** |
| Gaussian process regression | 1000 | 500 | (no nuisance block) | **1.4x** |
| Weibull survival | 250 | 125 | (no nuisance block) | **1.4x** |
| Weibull survival | 500 | 250 | (no nuisance block) | **1.7x** |
| Weibull survival | 1000 | 500 | (no nuisance block) | **1.3x** |
| Robust Student-t regression (t4 errors) | 250 | 125 | (no nuisance block) | **1.5x** |
| Robust Student-t regression (t4 errors) | 500 | 250 | (no nuisance block) | **2.0x** |
| Robust Student-t regression (t4 errors) | 1000 | 500 | (no nuisance block) | **2.0x** |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP) | 250 | 125 | **2.2x** | (not run) |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP) | 500 | 250 | **2.5x** | (not run) |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP) | 1000 | 500 | (no NicoStan run with 500 burn-in iterations) | (not run) |


In this benchmark, with the same Stan model and Stan::math on both sides, NicoStan reached a minimum ESS of 1000
faster than Stan for every model and warm-up / burn-in length.


For the fastest configuration of each sampler (for every model, Stan's 250 warm-up iterations and NicoStan's
125 burn-in iterations), NicoStan was between 2.3x (Gaussian process regression and Weibull survival) and
12.3x (joint longitudinal and survival) faster (3.0x for the robust Student-t regression, 3.9x for the latent
diffusion survival, 4.0x for the stochastic volatility, 4.6x for the hierarchical logistic regression and 6.6x
for the shared-frailty Cox survival model).
Its highest minimum ESS per gradient was between 1.3x (Gaussian process regression) and 3.1x (latent diffusion
survival) that of Stan.


Within NicoStan, diffusion HMC reached the target faster than standard HMC in 12 of the 15 cells with a nuisance
block (i.e., combinations of model and burn-in length; for the latent diffusion survival model with 500 burn-in iterations, the two are level),
and it had a higher minimum ESS per gradient in 12 of them.


Note that:

- We counted Stan's gradient evaluations as its number of leapfrog steps,
and NicoStan's as the expected number of leapfrog steps of its (jittered) trajectories,
plus one for every iteration in which the sampler evaluates the gradient at the start of the trajectory
(i.e., during the burn-in, for standard HMC, and for the models without a nuisance block).
- The nested R-hat ([Margossian et al., 2024](https://arxiv.org/abs/2110.13017v6); with the 4 warm-up / burn-in chains as the
superchains) exceeded 1.01 in 51 of the 510 fits of this benchmark (Stan's 120 fits and NicoStan's 390, which also include
fits with a second trajectory-length criterion that NicoStan no longer offers), 46 of which were for LDS
(45 of NicoStan's 60 LDS fits, with a median of 1.018 and a maximum of 1.044, and 1 of Stan's 15, with 1.012);
for the other models, it was at most 1.038 for NicoStan (COX) and 1.003 for Stan.
- Over the same fits, Stan had 77 divergent transitions (in 9 of its 120 fits: 8 for HLR and 1 for LDS),
and NicoStan had 22 (in 17 of its 390 fits: 13 for LDS and 4 for SV), out of 18,000 sampling draws per fit.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Models with nuisance parameters and diffusion-pathspace HMC
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan is particularly aimed at models with a large block of latent / nuisance parameters for which analytic marginalisation is unavailable,
or numerical marginalisation is too expensive.


Techniques such as non-centring can improve the posterior geometry of some of these models;
however, they do not remove the nuisance block: the latent variables still have to be sampled.


Such blocks occur in many commonly used models, e.g.:

- **MVP, LC-MVP, MVOP and LC-MVOP:** latent Gaussian / auxiliary variables for correlated binary and / or ordinal outcomes.
The augmented state grows with the number of individuals and outcomes;
evaluating the marginal likelihood instead involves multivariate Gaussian rectangle probabilities.
- **Generalised linear mixed models:** Gaussian random intercepts / slopes for binary, ordinal or count outcomes,
particularly when there are many subjects / groups or crossed random effects.
- **Generalised additive mixed models:** Gaussian spline coefficients and random effects,
with non-Gaussian observations leaving a non-conjugate posterior over those coefficients.
- **Gaussian processes with non-Gaussian likelihoods:** latent function values for binary, ordinal or count outcomes.
- **Spatial and spatio-temporal models:** Gaussian spatial fields, temporal effects and their interactions,
e.g. in binomial / Poisson disease-mapping models.
- **Log-Gaussian Cox processes:** a Gaussian latent log-intensity field, often represented on a large spatial mesh / grid.
- **Stochastic volatility:** a latent log-volatility path in discrete-time models, or a latent volatility diffusion in continuous time.
E.g., path augmentation for a partially observed volatility diffusion introduces latent points between the observations;
the discretisation then controls both the approximation error and the size of the sampled path
(see [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)).
The discrete-time AR(1) version has a simpler time structure, but neither the centred nor the non-centred parameterisation is uniformly efficient
across all regimes ([Kastner and Frühwirth-Schnatter, 2014](https://doi.org/10.1016/j.csda.2013.01.002)).
- **Non-linear / non-Gaussian state-space models and partially observed diffusions:** latent states,
state innovations or a non-centred driving path.
- **Survival models with log-normal frailty:** Gaussian log-frailties at the individual / cluster level,
with the hazard / survival likelihood generally preventing analytic integration.
- **Joint longitudinal and survival models:** shared random effects or latent biomarker trajectories;
the survival component generally prevents the Gaussian marginalisation available for simpler longitudinal models.
- **Item-response and non-Gaussian factor models:** latent abilities / factors for binary, ordinal or count responses.
- **Non-linear mixed-effects models:** Gaussian individual-level effects entering a non-linear response model,
e.g. in population pharmacokinetic / pharmacodynamic (PK/PD) models.
- **Measurement-error models with non-linear / non-Gaussian outcomes:** unobserved true exposures / covariates
or residual processes that enter the outcome likelihood.
- **Non-linear inverse problems with Gaussian-prior fields:** unknown spatial functions or initial conditions,
e.g. log-permeability fields inferred through a groundwater-flow model.


For examples of these structures, see the [Stan item-response models](https://mc-stan.org/learn-stan/case-studies/rasch_and_2pl.html),
the [non-linear mixed-effects PK models of Johnston et al., 2024](https://doi.org/10.1002/psp4.13088),
the diffusion bridge, stochastic volatility and latent diffusion survival applications of
[Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001),
and the function-space applications of [Cotter et al., 2013](https://arxiv.org/abs/1202.0709).


The [runnable examples](#examples) show the implementations currently supplied with NicoStan.
Note that the supplied discrete-time AR(1) stochastic volatility example is a different model from the continuous-time experiments of
[Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001) and [Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051).


Note that some simpler Gaussian models allow the latent block to be integrated out analytically.
E.g., our Gaussian-outcome GP regression example uses the marginal likelihood and is fitted with standard HMC;
the latent-GP examples listed here instead have non-Gaussian likelihoods.


### How NicoStan samples the nuisance block: diffusion-pathspace HMC and hybrid HMC


Many models have a relatively small number of main parameters, $\boldsymbol{\theta}$,
and a much larger block of nuisance parameters, $\mathbf{u}$, whose (non-centred) prior is standard normal,
i.e. $\mathbf{u} \sim \text{multi\_normal}(\mathbf{0}, \mathbf{I})$.


As the number of nuisance parameters, $D_{\text{nuisance}}$, grows, standard HMC needs an increasingly small step size,
of order $D_{\text{nuisance}}^{-1/4}$, to keep its acceptance rate
(see [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001), section 3.3, and the references therein).


Diffusion-pathspace HMC ([Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003);
[Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)) avoids this by integrating the Gaussian part of the
Hamiltonian dynamics exactly: the potential of $\mathbf{u}$ is written as $\frac{1}{2} \mathbf{u}' \mathbf{u} + \Phi(\mathbf{u})$,
and each step is a "kick" (which updates only the momentum, using the gradient of $\Phi$), an exact "rotation" of the
Gaussian part, and a second kick.


Since the rotation leaves the Gaussian reference measure invariant, the integration error only comes from $\Phi$;
hence, under the conditions given by Beskos et al., the step size does not need to decrease as $D_{\text{nuisance}}$ grows.


NicoStan samples the main parameters and the nuisance parameters **jointly**, i.e. within the same trajectory, with a single
Metropolis-Hastings step, using the "advanced hybrid Monte Carlo" algorithm of
[Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051) (section 3.2 and algorithm 3):
standard HMC dynamics for $\boldsymbol{\theta}$, and diffusion-pathspace dynamics for $\mathbf{u}$.


Each step is a kick-flow-kick Strang splitting ([Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051), equations 14-16):
a half kick of both momenta, a flow (the leapfrog drift for $\boldsymbol{\theta}$, an exact rotation for each nuisance parameter),
then a second half kick.
Hence, each step needs a single evaluation of the gradient of $\log \pi$, as for the leapfrog integrator.


By default, NicoStan makes two changes to the Gaussian reference of Beskos et al., neither of which changes the target
(they only change how the Hamiltonian is split):
(i) the reference is centred at a running estimate of the posterior mean of $\mathbf{u}$, made during burn-in and frozen
before the sampling phase, rather than at $\mathbf{0}$;
and (ii) each nuisance parameter has its own mass, estimated during burn-in, so that each rotates with its own frequency.


Note that Beskos et al. use unit masses for the nuisance parameters, which, as they show, makes their algorithm well-posed
as the number of nuisance parameters goes to infinity
([Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051), remark 2 and section 3.3);
our per-coordinate masses do not necessarily keep this property.


[Alenlöv et al., 2021](https://jmlr.org/papers/v22/19-486.html) later used the same split of the Hamiltonian in their
pseudo-marginal HMC algorithm, but with the order of the operators reversed (flow-kick-flow, their equation 19);
NicoStan uses the kick-flow-kick order of Beskos et al.
Other dimension-robust HMC-type algorithms include that of [Pinski, 2021](https://doi.org/10.3390/e23050499)
and the manifold MCMC method of [Beskos, 2014](https://doi.org/10.1016/j.spl.2014.03.016).


In NicoStan, the nuisance blocks of a Stan model are named with `nuisance_params` when the model is set up, and
diffusion-pathspace HMC is switched on with `diffusion_HMC = TRUE` (with `diffusion_HMC_integrator = "kick_flow_kick"`) in
`$sample()`; when `diffusion_HMC` is not given, NicoStan warns and samples the nuisance block with standard HMC.
With the standard leapfrog drift for the nuisance parameters instead of the rotation, the sampler is standard HMC for both
blocks; the NicoStan paper compares both
(*NicoStan: between-chain adaptive hybrid diffusion-pathspace HMC for general Stan models*, in preparation).


### Which parameters are nuisance and which are main: the benchmark models of the NicoStan paper


Every parameter of the `parameters` block of each benchmark model is listed below, with its notation, its meaning in words
(taken from the comment on its declaration in the Stan file), its size, and whether NicoStan holds it as a nuisance block
(sampled with diffusion-pathspace HMC) or in the main block.
Every N-sized latent block is a nuisance block in every timing, benchmark and fit; the main block holds only the fixed-size
parameters. The models without a nuisance block (Weibull survival, robust Student-t regression and GP regression) have
nothing for nico_reduce_sum to hold: for them, only [Stan's reduce_sum](https://mc-stan.org/docs/stan-users-guide/parallelization.html) applies.


The rows follow the Stan::math versions of the models
(`inst/examples/benchmark_models/<model>_unchunked_no_loops_over_N_with_Stan_fused_functions.stan`;
the 1C-MVOP and 2LC-MVOP from BayesMVP's MVOP and LC-MVOP Stan files).
In the nico_reduce_sum versions (the `_chunked.stan` files), NicoStan holds the nuisance blocks inside the chunks.
Since the nico_reduce_sum writer reads a `matrix` nuisance block whole wherever it is used (i.e. on the main tape,
not chunked), the matrix blocks are declared there as arrays of row vectors, with the same values:
the hierarchical logistic regression's `beta_raw` as `array[K] row_vector[2]`,
the joint longitudinal-survival model's `b_raw` as `array[N_subj] row_vector[2]`,
and the population PK model's `z` as `array[N] row_vector[5]`.
Similarly, the nico_reduce_sum version of the NMA holds its study effects as four blocks, one for the studies with each number
(1 to 4) of index tests (`beta_z_of_the_studies_with_1_index_test`, ..., `beta_z_of_the_studies_with_4_index_tests`).


| Model | Parameter (Stan name) | In words | Size | Block (why) |
|---|---|---|---|---|
| Weibull survival | $\alpha$ (`alpha`) | Weibull shape parameter | 1 | main (fixed size) |
| | $\boldsymbol{\beta}$ (`beta`) | regression coefficients | $K$ | main (fixed size) |
| | $\mu$ (`mu`) | intercept | 1 | main (fixed size) |
| Robust Student-t regression | $\alpha$ (`alpha`) | intercept | 1 | main (fixed size) |
| | $\boldsymbol{\beta}$ (`beta`) | regression coefficients | $K$ | main (fixed size) |
| | $\sigma$ (`sigma`) | scale parameter | 1 | main (fixed size) |
| GP regression | $\ell$ (`lengthscale`) | lengthscale | 1 | main (fixed size; the GP is marginalised, so there is no latent block) |
| | $\sigma_f$ (`sigma_f`) | signal standard deviation | 1 | main (fixed size) |
| | $\sigma_n$ (`sigma_n`) | noise standard deviation | 1 | main (fixed size) |
| Stochastic volatility, non-centred | $\tilde{\mathbf{h}} = (\tilde{h}_1, \ldots, \tilde{h}_T)$ (`h_std`) | standard normal innovations of the log-volatility path | $T$ | nuisance (standard normal latent path, grows with $T$) |
| | $\mu$ (`mu`) | mean log volatility | 1 | main (fixed size) |
| | $\phi$ (`phi`) | persistence of volatility, in $(-1, 1)$ | 1 | main (fixed size) |
| | $\sigma$ (`sigma`) | white noise shock scale | 1 | main (fixed size) |
| Stochastic volatility, centred | $\mathbf{h} = (h_1, \ldots, h_T)$ (`h`) | latent log-volatility path | $T$ | nuisance (latent path, grows with $T$) |
| | $\mu$ (`mu`) | mean log volatility | 1 | main (fixed size) |
| | $\phi$ (`phi`) | persistence of volatility, in $(-1, 1)$ | 1 | main (fixed size) |
| | $\sigma$ (`sigma`) | white noise shock scale | 1 | main (fixed size) |
| Shared-frailty Cox survival | $\tilde{\mathbf{f}}$ (`log_frailty_raw`) | raw (standard normal) log frailties of the clusters | $J$ | nuisance (standard normal frailties, grow with N) |
| | $\boldsymbol{\beta}$ (`beta`) | regression coefficients (log hazard ratios) | $K$ | main (fixed size) |
| | $\sigma_{\text{frailty}}$ (`sigma_frailty`) | standard deviation of the frailties | 1 | main (fixed size) |
| Latent diffusion survival | $\mathbf{w} = (w_1, \ldots, w_M)$ (`w`) | standard normal innovations of the path of the log baseline hazard | $M$ | nuisance (standard normal path, grows with the grid) |
| | $x_0$ (`x_0`) | log baseline hazard at diagnosis (per year) | 1 | main (fixed size) |
| | $\mu_x$ (`mu_x`) | long-run log baseline hazard (per year) | 1 | main (fixed size) |
| | $\kappa$ (`kappa`) | rate of return to $\mu_x$ (per year) | 1 | main (fixed size) |
| | $s$ (`diffusion_scale`) | diffusion of the log baseline hazard (per square root of a year) | 1 | main (fixed size) |
| | $\boldsymbol{\beta}$ (`beta`) | log hazard ratios of the covariates | $K$ | main (fixed size) |
| Latent diffusion survival, the form of [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001) (`latent_diffusion_survival_chunked.stan`) | $\mathbf{w} = (w_1, \ldots, w_M)$ (`w`) | standard normal Brownian increments of the latent diffusion path | $M$ | nuisance (standard normal path, grows with the grid) |
| | $\theta_1$ (`drift_sin_coefficient`) | coefficient of $\sin(x)$ in the drift, $-(\theta_1 \sin(x) + \theta_2)$ | 1 | main (fixed size) |
| | $\theta_2$ (`drift_constant`) | constant of the drift | 1 | main (fixed size) |
| | $\kappa$ (`hazard_scale`) | hazard scale, $h(u) = \kappa (x(u)^2 + h_{\text{offset}})$ | 1 | main (fixed size) |
| Joint longitudinal-survival | $\tilde{\mathbf{B}}$ (`b_raw`) | standard normal random effects of the subjects (row 1: intercepts; row 2: slopes, before the correlation $\rho_b$) | $2 \times N_{\text{subj}}$ | nuisance (standard normal random effects, grow with N) |
| | $\boldsymbol{\beta}_{\text{long}}$ (`beta_long`) | fixed effects of the longitudinal submodel | $K_{\text{long}}$ | main (fixed size) |
| | $\sigma_{\text{long}}$ (`sigma_long`) | residual error SD of the longitudinal submodel | 1 | main (fixed size) |
| | $\sigma_{b_0}$ (`sigma_b0`) | random intercept SD | 1 | main (fixed size) |
| | $\sigma_{b_1}$ (`sigma_b1`) | random slope SD | 1 | main (fixed size) |
| | $\rho_b$ (`rho_b`) | correlation between the random intercepts and slopes | 1 | main (fixed size) |
| | $\boldsymbol{\beta}_{\text{surv}}$ (`beta_surv`) | effects of the covariates of the survival submodel | $K_{\text{surv}}$ | main (fixed size) |
| | $\lambda$ (`lambda`) | baseline hazard rate | 1 | main (fixed size) |
| | $\alpha_{\text{assoc}}$ (`alpha_assoc`) | association between the longitudinal trajectory and the hazard | 1 | main (fixed size) |
| Hierarchical logistic regression | $\tilde{\boldsymbol{\beta}}$ (`beta_raw`) | standard normal [intercept, slope] of each of the $K$ groups | $K \times 2$ | nuisance (standard normal group effects, grow with N) |
| | $\boldsymbol{\mu} \in \mathbb{R}^2$ (`mu`) | population means of the [intercept, slope] | 2 | main (fixed size) |
| | $\boldsymbol{\sigma} \in \mathbb{R}^2$ (`sigma`) | population standard deviations of the [intercept, slope] | 2 | main (fixed size) |
| Graded response IRT | $\boldsymbol{\theta} = (\theta_1, \ldots, \theta_N)$ (`theta`) | abilities of the respondents (standard normal) | $N$ | nuisance (standard normal abilities, grow with N) |
| | $\mathbf{a}$ (`a`) | item discriminations (positive) | $J$ | main (fixed size) |
| | $\mathbf{c}_j$, $j = 1, \ldots, J$ (`c`) | item cutpoints (logit scale), ordered within each item | $J(K - 1)$ | main (fixed size) |
| Two-compartment population PK | $\mathbf{Z}$ (`z`) | standard normal effects of the patients (one column of 5 per patient) | $5 \times N$ | nuisance (standard normal patient effects, grow with N) |
| | $\mu_{\text{CL}}$ (`mu_CL`) | population mean of log CL (clearance, L/h) | 1 | main (fixed size) |
| | $\mu_{Q}$ (`mu_Q`) | population mean of log Q (intercompartmental clearance, L/h) | 1 | main (fixed size) |
| | $\mu_{V_1}$ (`mu_V1`) | population mean of log V1 (central volume, L) | 1 | main (fixed size) |
| | $\mu_{V_2}$ (`mu_V2`) | population mean of log V2 (peripheral volume, L) | 1 | main (fixed size) |
| | $\mu_{k_a}$ (`mu_ka`) | population mean of log ka (absorption rate, 1/h), constrained above the population disposition rate $\alpha$, which rules out the flip-flop solution | 1 | main (fixed size) |
| | $\boldsymbol{\omega} \in \mathbb{R}^5$ (`omega`) | between-patient SDs of log CL, log Q, log V1, log V2 and log ka | 5 | main (fixed size) |
| | $\mathbf{L}_{\Omega}$ (`L_Omega`) | Cholesky factor of the correlation matrix of the patient effects | $5 \times 5$ (10 free) | main (fixed size) |
| | $\sigma$ (`sigma`) | residual SD of the log concentrations (5 per patient at every N, at 0.5, 1.5, 4, 8 and 24 h after the dose) | 1 | main (fixed size) |
| GP classification | $\boldsymbol{\eta} = (\eta_1, \ldots, \eta_N)$ (`eta`) | standard normal values of the latent GP | $N$ | nuisance (standard normal latent GP, grows with N) |
| | $\mu$ (`mu`) | constant mean of the latent log-odds | 1 | main (fixed size) |
| | $\ell$ (`lengthscale`) | lengthscale of the squared-exponential covariance | 1 | main (fixed size) |
| | $\sigma_f$ (`sigma_f`) | marginal standard deviation of the latent log-odds | 1 | main (fixed size) |
| Spatial HSGP logistic | $\mathbf{z} = (z_1, \ldots, z_M)$ (`z`) | standard normal coefficients of the basis functions | $M$ | nuisance (standard normal basis coefficients, grow with the basis) |
| | $\alpha$ (`alpha`) | intercept (log-odds at the average location and covariates) | 1 | main (fixed size) |
| | $\boldsymbol{\beta} \in \mathbb{R}^3$ (`beta`) | coefficients of the covariates | 3 | main (fixed size) |
| | $\sigma_{\text{gp}}$ (`sigma_gp`) | marginal standard deviation of the spatial effect | 1 | main (fixed size) |
| | $\ell$ (`length_scale`) | length scale of the spatial effect (units of location) | 1 | main (fixed size) |
| NMA, ordinal-bivariate model ([Cerullo et al, 2025](https://arxiv.org/abs/2505.23393)), fixed-effects cutpoints | $\mathbf{Z}_{\eta}$ (`beta_eta_z`) | standard normal study effects, shared by the tests (one per class and study) | $2 \times n_{\text{studies}}$ | nuisance (standard normal study effects, grow with the studies) |
| | $\mathbf{z}_{\delta, c}$, $c = 1, 2$ (`beta_delta_z_vec`) | standard normal test-specific study effects | $2 \times n_{\text{obs}}$ | nuisance (standard normal, grow with the studies) |
| | $\boldsymbol{\beta}_{\mu, t}$ (`beta_mu`) | mean locations of each test and class (with the covariate effects) | $n_{\text{tests}} \times 2 \times n_{\text{cov}}$ | main (fixed size) |
| | $\mathbf{C}^{\text{raw}}_c$, $c = 1, 2$ (`C_raw_vec`) | raw log-differences of the cutpoints, shared by the studies (fixed cutpoints) | $2 \times n_C$ | main (fixed size) |
| | $\boldsymbol{\sigma}_{\beta} \in \mathbb{R}^2$ (`beta_sigma`) | between-study SDs (Nyaga's $\sigma$) | 2 | main (fixed size) |
| | $\boldsymbol{\tau}^{\text{raw}}$ (`beta_tau_raw`) | test-specific between-study SDs | $n_{\text{tests}} \times 2$ | main (fixed size) |
| | $\rho_{\beta}$ (`beta_corr`) | between-study correlation of the two classes (possibly restricted) | 1 | main (fixed size) |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP) | $\tilde{\mathbf{u}}_i \in \mathbb{R}^{n_{\text{tests}}}$ (`u_raw`) | GHK nuisance variables of each row (one row vector per row) | $n_{\text{rows}} \times n_{\text{tests}}$ | nuisance (GHK latent variables, grow with N) |
| | $\boldsymbol{\omega}$ (`Omega_unconstrained_vec`) | free entries of the correlation matrices (class, then row, then column) | $n_{\text{corrs}}$ | main (fixed size) |
| | $\boldsymbol{\beta}^{\text{own}}_{\text{absent}}$ (`beta_own_absent_free`) | mean of each test when its own condition is absent | $n_{\text{tests}}$ | main (fixed size) |
| | $\boldsymbol{\beta}^{\text{own}}_{\text{present}}$ (`beta_own_present_free`) | mean of each test when its own condition is present (above the absent one) | $n_{\text{tests}}$ | main (fixed size) |
| | $\boldsymbol{\Delta}^{\text{cross}}$ (`delta_cross_free`) | effects of the other condition on each test, by own-condition status | $2 \times n_{\text{tests}}$ | main (fixed size) |
| | $\mathbf{B}^{\text{cov}}$ (`beta_cov_raw`) | covariate effects on each test (by own-condition status if allowed) | $(1 \text{ or } 2) \times n_{\text{cov}} \times n_{\text{tests}}$ | main (fixed size) |
| | $\boldsymbol{\gamma}_A$, $\boldsymbol{\gamma}_B$ (`beta_prevalence_A`, `beta_prevalence_B`) | prevalence regression coefficients (zero length without prevalence covariates) | $n_{\text{prev cov}}$ each | main (fixed size) |
| | $\boldsymbol{\omega}_{\text{global}}$ (`Omega_global_unconstrained_vec`) | free entries of the global correlation matrix (correlation pooling) | $n_{\text{corrs, global}}$ | main (fixed size) |
| | $\lambda_k$ (`lambda_class`) | pooling weight of each class (only when the correlations are pooled) | $n_{\text{class}}$ or 0 | main (fixed size) |
| | $\boldsymbol{\pi}_p$ (`prev_simplex`) | class probabilities of each population (simplex form) | $n_{\text{pops}} \times n_{\text{class}}$ or 0 | main (fixed size) |
| | $z_{A, p}$, $z_{B, p}$ (`z_logit_A`, `z_logit_B`) | non-centred stratum deviations of the logit prevalences (odds-ratio form) | $n_{\text{pops}}$ each or 0 | main (fixed size) |
| | $\mu_A$, $\mu_B$ (`mu_logit_A`, `mu_logit_B`) | population-typical logit prevalences (odds-ratio form) | 1 each or 0 | main (fixed size) |
| | $\sigma_A$, $\sigma_B$ (`sigma_logit_A`, `sigma_logit_B`) | between-stratum spread of the logit prevalences (odds-ratio form) | 1 each or 0 | main (fixed size) |
| | $\log \text{OR}$ (`log_OR_par`) | log odds ratio between the two conditions (shared or one per population) | 1, $n_{\text{pops}}$ or 0 | main (fixed size) |
| | $\mathbf{C}^{\text{raw}}$ (`C_raw_vec`) | own condition absent: first cutpoint and log-increments of each test | $n_C$ | main (fixed size) |
| | $\mathbf{d}^{\text{raw}}$ (`d_raw_present`) | own condition present: raw shift-down of each threshold | $n_C$ | main (fixed size) |
| One-class MVOP (1C-MVOP) | $\tilde{\mathbf{u}}_i \in \mathbb{R}^{n_{\text{tests}}}$, $i = 1, \ldots, N$ (`u_raw`) | GHK nuisance variables of each individual | $N \times n_{\text{tests}}$ | nuisance (GHK latent variables, grow with N) |
| | $\boldsymbol{\omega}$ (`Omega_unconstrained_vec`) | free entries of the correlation matrix | $n_{\text{corrs}}$ | main (fixed size) |
| | $\boldsymbol{\beta}$ (`beta_vec`) | coefficients of every test (intercepts and covariates) | $n_{\text{cov, total}}$ | main (fixed size) |
| | $\mathbf{p}^{\text{raw}}$ (`p_raw`) | prevalence (empty with one class) | 0 | none |
| | $\mathbf{C}^{\text{unc}}$ (`C_unc_vec`) | unconstrained cutpoints of the ordinal tests | $n_C$ | main (fixed size) |
| Two-class LC-MVOP (2LC-MVOP) | $\tilde{\mathbf{u}}_i \in \mathbb{R}^{n_{\text{tests}}}$, $i = 1, \ldots, N$ (`u_raw`) | GHK nuisance variables of each individual | $N \times n_{\text{tests}}$ | nuisance (GHK latent variables, grow with N) |
| | $\boldsymbol{\omega}_c$, $c = 1, 2$ (`Omega_unconstrained_vec`) | free entries of the correlation matrix of each class | $2 \times n_{\text{corrs}}$ | main (fixed size) |
| | $\boldsymbol{\beta}$ (`beta_vec`) | coefficients of every test and class (intercepts and covariates) | $n_{\text{cov, total}}$ | main (fixed size) |
| | $\mathbf{p}^{\text{raw}}$ (`p_raw`) | raw prevalence of each population | $n_{\text{pops}}$ | main (fixed size) |
| | $\mathbf{C}^{\text{unc}}_c$, $c = 1, 2$ (`C_unc_vec`) | unconstrained cutpoints of the ordinal tests, per class | $2 \times n_C$ | main (fixed size) |


### Why some of these models are particularly difficult to sample


The MVP and its latent class / ordinal extensions (LC-MVP, LC-MVOP, etc.) are particularly demanding examples.
The augmented latent data can be very large,
whilst strong correlations and outcome-dependent truncation create difficult dependencies between the latent variables and the model parameters.
Furthermore, specifically for latent class models, poor identifiability can make sampling harder still
(see [Talhouk et al., 2012](https://www.stats.ox.ac.uk/~doucet/talhouk_doucet_murphy_sparseprobit.pdf)
and [Cerullo et al., 2025](https://arxiv.org/abs/2509.18489v1)).


Stochastic volatility and non-linear state-space models can also be difficult when the latent processes are highly persistent
or their innovation scales are small.


In frailty survival models, joint longitudinal-survival models and latent-factor models,
limited information about the individual effects can induce strong posterior dependence between those effects and their population-level parameters.
Techniques such as non-centring can help with these dependencies in some models;
however, the remaining high-dimensional latent block can nevertheless make the computation prohibitively expensive.


### GPU acceleration and serial dependencies


Some of these models contain calculations that are done in sequence, which limits how much of them can run in parallel
(e.g. on a GPU).
E.g., in the GHK implementations of the MVP / LC-MVP, the conditional bounds and latent-variable transformations of each
outcome depend on the preceding outcomes of the same individual, so they are built up one outcome after another.
Similarly, the non-centred reconstruction of a latent path (e.g. the AR(1) log-volatility path of stochastic volatility)
needs each state before the next state can be calculated.
These dependencies limit the parallelism within an individual / path, although independent individuals, paths and chains
can still be processed in parallel.


GPU suitability therefore depends on the model and on the amount of parallel work available:
e.g., [Stan's OpenCL support](https://mc-stan.org/cmdstanr/articles/articles-online-only/opencl.html) is expected to give
its largest speed-ups with Stan's specialised GLM functions (e.g. `bernoulli_logit_glm`).


NicoStan runs on the CPU, and needs no changes to the model for GPU execution.
Its hybrid diffusion-pathspace HMC, its between-chain adaptation and its CPU parallelism
(many chains, with nico_reduce_sum within each chain) address the cost of posterior sampling directly;
the optional [AVX2 / AVX-512 functions](#custom-avx2-and-avx-512-functions) also speed up the evaluation of the
log density and its gradient.


<!--  Further parameterisation examples are given in the Stan User's Guide sections on   -->
<!--  [stochastic volatility](https://mc-stan.org/docs/2_33/stan-users-guide/stochastic-volatility-models.html), -->
<!--  [Gaussian processes](https://mc-stan.org/docs/stan-users-guide/gaussian-processes.html) and   -->
<!--  [reparameterisation](https://mc-stan.org/docs/stan-users-guide/efficiency-tuning.html).   -->


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Auto-chunking
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


When fitting a Bayesian model to a large dataset (i.e., with a large number of observations, $N$), standard Stan
processes all $N$ observations in one single pass. More specifically, at every step of the sampler it builds one
large list in memory - the "autodiff tape", which records every calculation needed to compute the gradient - and
then sweeps back through that entire list from start to finish. For small datasets, this works well; however, as
$N$ increases, that single list becomes too large to fit inside the CPU's fast built-in memory (the CPU caches),
and instead spills over into main RAM.

Main RAM is much larger than the CPU caches, but it is also far slower (typically 10-50x slower) to read from and
write to. Furthermore, all of the cores on a CPU share the same connection to main RAM; hence, when many MCMC
chains run in parallel and every chain is constantly reading from and writing to main RAM, they all end up queuing
for the same memory-bandwidth. In other words, the CPU spends most of its time waiting for data rather than doing
arithmetic - a situation known as being memory-bandwidth-bound.

Cache-aware chunking avoids this bottleneck by splitting the $N$ observations into smaller groups ("chunks"), and
processing one chunk at a time inside a single reusable workspace that is small enough to stay inside the CPU's
fast caches. Because each chunk's workspace is allocated once before sampling and reused in place for the next
chunk, the amount of active memory stays small even when $N$ is very large; hence, the chains no longer spill into
main RAM, and running more chains in parallel continues to scale cleanly.

With **auto-chunking** (`auto_chunking = TRUE`), NicoStan applies this chunking automatically inside Stan's
automatic differentiation system (`stan::math::var`) on an **unchanged Stan model** - there is no `reduce_sum`,
`nico_reduce_sum` or `map_rect`, no partial-sum function, and no edits to the `.stan` file. Given the number of
chunks $N_{\text{chunks}}$, each chunk holds at most $\lceil N / N_{\text{chunks}} \rceil$ observations, and only
small fixed-size containers (no bigger than `min(48, chunk_size - 1)` elements) are created outside the single
reused chunk workspace. Auto-chunking runs with one thread per chain, and is turned on with `auto_chunking = TRUE`
(`FALSE` turns it off).


### Why the CPU caches set the number of chunks


Before looking at the concrete numbers in the figure below, note that those exact cache sizes are for **our own
workstation CPU** - an **AMD EPYC 9654** (96 physical cores / 192 threads, arranged in 12 groups of 8 cores, with
384 GB of main RAM) - with our **AMD Ryzen 7 5800H** laptop (8 physical cores / 16 threads, in one 8-core group)
also noted for comparison. Every modern laptop, desktop and server CPU has the same four memory levels, just with
different sizes, and NicoStan detects each computer's own cache sizes automatically when choosing the number of
chunks.

To understand why chunking has such a dramatic effect, it helps to look at the four levels of memory that a CPU
core reads from and writes to during each gradient evaluation:

- **L1 data cache** (private to 1 core; 32 KB per core on both our AMD EPYC 9654 and AMD Ryzen 7 5800H): the
  fastest memory on the CPU, sitting right next to each core, but far too small to hold the workspace of a chunk
  (i.e., the autodiff nodes, values, derivatives and temporary arrays needed for one chunk).
- **L2 cache** (private to 1 core; 1 MB per core on our AMD EPYC 9654, and 512 KB per core on our AMD Ryzen 7
  5800H laptop): still extremely fast, and completely private to one core - hence there is no sharing or waiting
  between cores.
- **L3 cache** (shared across a group of cores; on our AMD EPYC 9654, 32 MB is shared by each 8-core group for
  384 MB total, whereas on our AMD Ryzen 7 5800H laptop, 16 MB is shared across all 8 cores): larger than L2, but
  divided between all of the active threads running at once on that group. Hence, each active thread's share of
  the L3 cache is not its full size $S_{\text{L3}}$, but $S_{\text{target}} = S_{\text{L3}} / N_{\text{active}}$.
- **Main RAM** (384 GB on our AMD EPYC 9654 workstation, shared by all 96 cores): huge, but 10-50x slower than
  the L2 and L3 caches, and reached through a shared memory-bandwidth limit. Once multiple chains spill out of
  their L3 cache share into main RAM, they compete for that shared memory-bandwidth and become
  memory-bandwidth-bound.


![Memory levels on the AMD EPYC 9654 CPU and the time per gradient evaluation versus number of chunks](docs/assets/fig_chunking_cache_hierarchy.svg)

Definitions:

- **CPU core**: one independent processing unit inside the CPU; each parallel MCMC chain normally runs on one core
  (one thread).
- **MCMC chain**: one independent simulation run of the sampler exploring the posterior distribution; multiple
  chains are run in parallel to check convergence and collect samples faster.
- **Gradient evaluation**: computing the log posterior density and its derivatives with respect to every parameter
  (done at every leapfrog step of HMC).
- **L1, L2 and L3 caches**: three levels of fast memory built directly into the CPU, from smallest and fastest
  (L1) to largest and slowest (L3). L1 and L2 are private to one core, whereas L3 is shared across a group of cores.
- **Main RAM**: the computer's main memory (much larger than the CPU caches, but 10-50x slower to access).
- **Memory-bandwidth**: how much data (in GB/sec) can be transferred between memory and the CPU; all cores share
  the same memory-bandwidth to main RAM.
- **Memory-bandwidth-bound**: the sampler spends most of its time waiting for data to arrive from main RAM rather
  than doing calculations.
- **Chunk** and **workspace**: a chunk is one subset of the $N$ observations; the workspace is the single block of
  memory holding the values and derivatives of one chunk, allocated once before sampling and reused for every chunk.
- $M_{\text{grad}}$: the total memory needed for one gradient evaluation without chunking; $N_{\text{chunks}}$: the
  number of chunks; $M_{\text{chunk}} = M_{\text{grad}} / N_{\text{chunks}}$: the memory of one chunk.
- $S_{\text{L3}}$: the size of the L3 cache shared by a group of cores; $N_{\text{active}}$: the number of active
  threads sharing that L3 cache; $S_{\text{target}} = S_{\text{L3}} / N_{\text{active}}$: each thread's share of
  that L3 cache.
- $N_{\text{chunks}}^{*}$: the number of chunks that gives the fastest gradient evaluation (the bottom of the
  U-curve).
- **CPU vectorisation (SIMD)**: the CPU applying one mathematical instruction to 4 or 8 numbers at once, which
  requires chunks to remain large enough for long inner loops.


The figure above summarises both the hardware layout and its practical effect on runtime. In panel (a), the goal
of chunking is simple: split the total gradient memory $M_{\text{grad}}$ into $N_{\text{chunks}}$ pieces so that
the memory of a single chunk, $M_{\text{chunk}} = M_{\text{grad}} / N_{\text{chunks}}$, satisfies
$M_{\text{chunk}} \le S_{\text{target}}$ (keeping the reused workspace inside the core's L2 cache or the thread's
share of the L3 cache, and out of main RAM).

In panel (b), we can see that the time per gradient evaluation forms a U-curve as $N_{\text{chunks}}$ increases,
with three regimes: (i) on the left, with too few chunks ($N_{\text{chunks}} = 1$ is standard, non-chunked Stan),
the active memory spills out of the L3 cache into main RAM and becomes memory-bandwidth-bound; (ii) in the middle,
at $N_{\text{chunks}} = N_{\text{chunks}}^{*}$, one small workspace is reused in place inside the L2 or L3 cache,
avoiding main RAM; and (iii) on the right, with far too many tiny chunks, extra loop overhead and loss of CPU
vectorisation slow the evaluation back down.


### How auto-chunking scales from small to very large $N$


![Active memory of standard Stan versus cache-aware chunking from small to very large N](docs/assets/fig_chunking_N_scaling.svg)

Definitions:

- **Standard Stan (no chunking)**: running the model in a single pass over all $N$ observations, i.e., with
  $N_{\text{chunks}} = 1$.
- **Active memory**: the memory that a chain actively reads from and writes to during one gradient evaluation
  (including the autodiff tape and temporary intermediate arrays).
- **Autodiff tape**: the list in memory recording every mathematical operation during the forward pass of a Stan
  model, which automatic differentiation then reads backwards to compute the gradient.
- **L2 cache**, **L3 share** ($S_{\text{L3}} / N_{\text{active}}$) and **Main RAM**: the three memory levels
  relevant to a chunk workspace; $S_{\text{L2}}$ is the size of one core's private L2 cache.
- **Cache thrashing**: data repeatedly being evicted from the fast CPU caches and having to be re-read from slower
  main RAM.
- **Memory-bandwidth wall**: the point at which all parallel chains saturate the shared connection to main RAM, so
  adding more chains no longer speeds up sampling.
- **Multi-chain scaling**: how much faster total sampling becomes as more chains are run in parallel across the CPU.


The figure above compares standard, non-chunked Stan ($N_{\text{chunks}} = 1$; top panel) against cache-aware
chunking (bottom panel) across four dataset sizes:

- **Small $N$** ($M_{\text{grad}} \le S_{\text{L2}}$): the whole gradient evaluation already fits inside one core's
  private L2 cache; hence, one chunk is enough and both run at the same speed.
- **Medium $N$** ($S_{\text{L2}} < M_{\text{grad}} \le S_{\text{L3}} / N_{\text{active}}$): standard Stan spills
  out of the L2 cache into the shared L3 cache, whereas chunking keeps a smaller workspace inside L2 and reuses it
  $N_{\text{chunks}}$ times.
- **Large $N$** ($M_{\text{grad}} > S_{\text{L3}} / N_{\text{active}}$): standard Stan exceeds each thread's share
  of the L3 cache and spills into main RAM - causing cache thrashing and contention for the shared
  memory-bandwidth - whilst chunking keeps the exact same workspace inside the L2/L3 caches. This is where the
  large speed-ups begin.
- **Very large $N$** ($M_{\text{grad}} \ge 5 \times S_{\text{L3}} / N_{\text{active}}$): standard Stan hits the
  memory-bandwidth wall across every chain and parallel scaling stalls. By contrast, chunking simply increases
  $N_{\text{chunks}}$ as $N$ increases so that the single reused workspace remains inside L2/L3; hence, the
  speed-up over standard Stan keeps growing with $N$, and multi-chain scaling stays near-linear.


### Measured parallel scaling on both CPUs


The figure below shows actual measured parallel scaling at $N = 50,000$ (2-class latent class multivariate probit
model, with 6 binary outcomes) on **both** of our CPUs: our 8-core / 16-thread **AMD Ryzen 7 5800H** laptop (panel
(a)) and our 96-core / 192-thread **AMD EPYC 9654** workstation (panel (b)).

On the 8-core laptop (panel (a)), standard non-chunked Stan stops scaling after just **4 chains** (peaking at
2.6x and falling to 2.4x at 8 and 16 chains), and non-chunked BayesMVP barely scales at all (1.5x at 4 chains,
dropping to 1.1x at 16 chains). With chunking turned on, however, both Stan autodiff (7.2x at 8 physical cores)
and BayesMVP (7.0x at 8 cores, 7.8x at 16 threads) scale cleanly right across all 8 physical cores.

On the 96-core AMD EPYC 9654 workstation (panel (b)), the same memory-bandwidth wall shows up on a much larger
scale. Without chunking, standard Stan peaks at 48 chains (21.9x) and then **drops almost in half** to 11.5x at
180 chains (and non-chunked BayesMVP drops from 11.2x down to 6.4x), because adding more chains simply makes them
evict each other's data from L3 and fight over main RAM. With chunking, total speed keeps climbing all the way to
180 threads (48.1x for chunked Stan autodiff, and 59.1x for chunked BayesMVP).


![Measured multi-chain scaling on both the AMD Ryzen 7 5800H laptop and the AMD EPYC 9654 workstation at N = 50,000](docs/assets/fig_parallel_scaling_sketch.svg)

Definitions:

- **Speed-up over 1 chain**: total chain-iterations per second across all parallel chains, divided by the speed of
  1 chain running alone on 1 thread.
- **Ideal (perfectly linear) scaling**: a speed-up equal to the number of chains (e.g., 8x on 8 cores), meaning no
  slowdown from sharing hardware resources.
- **Physical cores vs. threads**: each physical core can run 2 software threads (simultaneous multithreading /
  hyperthreading); hence the AMD Ryzen 7 5800H has 8 physical cores (16 threads) and the AMD EPYC 9654 has 96
  physical cores (192 threads).
- **Standard Stan (1 chunk)**: the unchanged Stan model run without chunking ($N_{\text{chunks}} = 1$).


For the full-model sampling speed-ups across our benchmark suite - reaching **up to 100-fold faster** than standard
Stan without NicoSIMD, and **up to 250-fold faster** with NicoSIMD's fused functions at large $N$ - see
[Benchmarks](#benchmarks).


### Minimal R example


Auto-chunking is turned on with `auto_chunking = TRUE` in `NicoStan::Nico_model$new()`, leaving the `.stan` file
completely unchanged. When `num_chunks_burnin` and `num_chunks_sampling` are omitted from `$sample()`, NicoStan
detects the computer's L2 and L3 cache sizes and chooses both chunk counts automatically (nothing is timed unless
`time_the_layout_choice = TRUE`); alternatively, either value can be supplied explicitly:

```r
model <-  NicoStan::Nico_model$new(Model_type           = "Stan",
                                   Stan_data_list       = stan_data,
                                   Stan_model_file_path = "my_standard_model.stan",
                                   nuisance_params      = "z",       ## omit if no nuisance block
                                   sample_nuisance      = TRUE,      ## FALSE if no nuisance block
                                   auto_chunking        = TRUE)

model$sample(n_burnin             = 250,
             n_iter               = 500,
             n_chains_burnin      = 4,
             n_chains_sampling    = 16,
             init_lists_per_chain = initial_values,
             burnin_algorithm     = "CHESSR",
             diffusion_HMC        = TRUE)
## (num_chunks_burnin and num_chunks_sampling are chosen automatically from L2/L3 cache sizes;
##  pass them explicitly to override, or set time_the_layout_choice = TRUE for a timed check.)

fit_summary <-  model$summary(save_log_lik_trace = FALSE)
```


### How chunking differs from loop tiling (cache blocking)


Chunking was developed independently, starting from the hand-written C++ (with manually derived gradients) of
[BayesMVP](https://github.com/CerulloE1996/BayesMVP). The closest existing concept in numerical computing is loop
tiling, also called cache blocking ("blocking" is Eigen's own term), which linear algebra libraries such as
[Eigen](https://eigen.tuxfamily.org) use for single matrix operations: Eigen reads the CPU's cache sizes and splits
an individual matrix product into smaller blocks that fit in cache.

Cache-aware chunking in NicoStan and BayesMVP differs in three important ways:

- **Firstly, whole-gradient scope:** chunking applies to the entire log-density and gradient evaluation as one
  unit, rather than to isolated matrix operations. In BayesMVP it chunks the entire hand-written
  log-density-and-gradient function; in NicoStan it chunks Stan math functions (including their reverse passes) and
  Stan's autodiff evaluation itself, so that general model code and loops over observations are chunked too.
- **Secondly, load-aware cache budgeting:** the chunk size is computed for one active thread's actual share of the
  L3 cache at the run's true parallel load (chains times threads per chain). By contrast, Eigen divides the L3
  cache only across the threads of the single matrix product it is executing, assuming the rest of the CPU is idle;
  when many chains run in parallel, Eigen assumes far more cache per thread than actually exists.
- **Thirdly, one pre-allocated workspace:** every container bigger than `min(48, chunk_size - 1)` elements lives
  inside a single workspace allocated once before sampling and reused in place for every chunk (only tiny arrays no
  bigger than `min(48, chunk_size - 1)` elements are ever created outside it). By contrast, Eigen allocates block
  buffers afresh on each matrix product. Hence, chunking gives substantial speed-ups even for operations that
  Eigen already blocks.


### Auto-chunking over the standard, non-chunked Stan model


Each ratio below gives the sampling speed (`TP_iter`, defined as sampling iterations per second summed across all
parallel chains at 10 leapfrog steps per iteration) of a chunked NicoStan version divided by that of standard,
non-chunked Stan (the same Stan model compiled with `Stan::math` only and no chunking of any kind).

Each version is timed at its own fastest layout (chains, threads per chain, and number of chunks), shown beneath
each ratio as `chains x threads per chain (number of chunks)`. Each side of a ratio is the median of repeated
timings (3 repeats for each NicoStan version, and 2 or 3 for standard Stan). **Bold** values denote speed-ups
above 5x.

All timings were measured on **two machines**: our 96-core / 192-thread **AMD EPYC 9654** workstation (which runs
the AVX-512 version) and our 8-core / 16-thread **AMD Ryzen 7 5800H** laptop (which runs the AVX2 version). For
the first four models, the middle and larger dataset sizes are $N = 10,000$ and $N = 100,000$; for the IRT and
4LC-MVOP models, they are $N = 5000$ and $N = 50,000$. Comparisons 3 and 4, using `nico_reduce_sum`, are in
[nico_reduce_sum over the standard, non-chunked Stan model](#nico_reduce_sum-over-the-standard-non-chunked-stan-model).

**Comparison 1:** `nico::math` (AVX) with the fused `nico_` functions and auto-chunking on, relative to the faster
of the two standard (non-chunked) Stan baselines (with Stan's built-in fused functions - `student_t` for the
Student-t regression, `poisson_log_glm` for Weibull survival, and `bernoulli_logit_glm` for hierarchical logistic
regression - and without them; 4LC-MVOP has only the non-fused baseline).

| Model (N) | AMD EPYC 9654, N = 500 | middle N | larger N | Ryzen 7 5800H, N = 500 | middle N | larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox survival (500, 10,000, 100,000) | 1.88x<br><sub>180 x 1 (1)</sub> | 1.37x<br><sub>180 x 1 (8)</sub> | 2.27x<br><sub>180 x 1 (128)</sub> | 0.82x<br><sub>16 x 1 (1)</sub> | 0.73x<br><sub>16 x 1 (8)</sub> | 1.55x<br><sub>16 x 1 (256)</sub> |
| Robust Student-t regression (500, 10,000, 100,000) | 4.34x<br><sub>180 x 1 (1)</sub> | **7.78x**<br><sub>180 x 1 (2)</sub> | **29.59x**<br><sub>180 x 1 (8)</sub> | 3.54x<br><sub>16 x 1 (1)</sub> | **5.25x**<br><sub>16 x 1 (2)</sub> | **18.08x**<br><sub>16 x 1 (8)</sub> |
| Weibull survival (500, 10,000, 100,000) | 3.41x<br><sub>180 x 1 (1)</sub> | **5.94x**<br><sub>180 x 1 (2)</sub> | **23.61x**<br><sub>180 x 1 (8)</sub> | 2.86x<br><sub>16 x 1 (1)</sub> | 3.64x<br><sub>16 x 1 (2)</sub> | **13.72x**<br><sub>16 x 1 (8)</sub> |
| Hierarchical logistic regression (500, 10,000, 100,000) | 1.14x<br><sub>180 x 1 (2)</sub> | 1.39x<br><sub>180 x 1 (2)</sub> | **5.68x**<br><sub>180 x 1 (128)</sub> | 1.28x<br><sub>16 x 1 (1)</sub> | 1.53x<br><sub>16 x 1 (4)</sub> | 3.79x<br><sub>16 x 1 (128)</sub> |
| Graded response IRT (500, 5000, 50,000) | 4.59x<br><sub>180 x 1 (1)</sub> | 3.92x<br><sub>180 x 1 (8)</sub> | **5.87x**<br><sub>180 x 1 (128)</sub> | 3.23x<br><sub>16 x 1 (2)</sub> | 2.29x<br><sub>16 x 1 (8)</sub> | 4.77x<br><sub>16 x 1 (128)</sub> |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP; 500, 5000, 50,000) | **12.48x**<br><sub>180 x 1 (1)</sub> | **17.69x**<br><sub>180 x 1 (32)</sub> | **24.73x**<br><sub>180 x 1 (128)</sub> | **8.42x**<br><sub>16 x 1 (4)</sub> | **8.09x**<br><sub>16 x 1 (64)</sub> | **16.99x**<br><sub>16 x 1 (256)</sub> |

**Comparison 2:** `nico::math` (AVX) without fused functions and auto-chunking on, relative to the standard
(non-chunked) Stan model without fused functions.

| Model (N) | AMD EPYC 9654, N = 500 | middle N | larger N | Ryzen 7 5800H, N = 500 | middle N | larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox survival (500, 10,000, 100,000) | 1.25x<br><sub>180 x 1 (1)</sub> | 1.63x<br><sub>180 x 1 (8)</sub> | 3.04x<br><sub>180 x 1 (256)</sub> | 1.49x<br><sub>16 x 1 (1)</sub> | 1.43x<br><sub>16 x 1 (32)</sub> | 2.05x<br><sub>16 x 1 (128)</sub> |
| Robust Student-t regression (500, 10,000, 100,000) | 1.38x<br><sub>180 x 1 (1)</sub> | 2.90x<br><sub>180 x 1 (32)</sub> | **6.86x**<br><sub>180 x 1 (128)</sub> | 1.72x<br><sub>16 x 1 (1)</sub> | 3.37x<br><sub>16 x 1 (32)</sub> | **5.18x**<br><sub>16 x 1 (256)</sub> |
| Weibull survival (500, 10,000, 100,000) | 1.22x<br><sub>180 x 1 (2)</sub> | 3.26x<br><sub>180 x 1 (8)</sub> | **8.00x**<br><sub>180 x 1 (64)</sub> | 1.39x<br><sub>16 x 1 (4)</sub> | 2.66x<br><sub>16 x 1 (8)</sub> | **5.65x**<br><sub>16 x 1 (32)</sub> |
| Hierarchical logistic regression (500, 10,000, 100,000) | 1.55x<br><sub>180 x 1 (1)</sub> | **7.13x**<br><sub>180 x 1 (4)</sub> | **10.13x**<br><sub>180 x 1 (256)</sub> | 1.73x<br><sub>16 x 1 (1)</sub> | 4.24x<br><sub>8 x 1 (8)</sub> | **7.26x**<br><sub>16 x 1 (128)</sub> |
| Graded response IRT (500, 5000, 50,000) | 2.89x<br><sub>180 x 1 (2)</sub> | **6.09x**<br><sub>180 x 1 (32)</sub> | **10.28x**<br><sub>180 x 1 (256)</sub> | 2.88x<br><sub>16 x 1 (4)</sub> | 3.10x<br><sub>16 x 1 (32)</sub> | **6.84x**<br><sub>16 x 1 (64)</sub> |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP; 500, 5000, 50,000) | 2.46x<br><sub>180 x 1 (8)</sub> | 3.98x<br><sub>180 x 1 (64)</sub> | 4.59x<br><sub>180 x 1 (1024)</sub> | 2.07x<br><sub>16 x 1 (16)</sub> | 1.77x<br><sub>8 x 1 (64)</sub> | 3.05x<br><sub>8 x 1 (1024)</sub> |


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## nico_reduce_sum and nico_map_rect
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


Stan's built-in [`reduce_sum`](https://mc-stan.org/docs/stan-users-guide/parallelization.html) splits a sum (e.g., a
log-likelihood summed across $N$ observations) into chunks, evaluating each chunk on its own local autodiff tape in
parallel via [oneTBB](https://github.com/oneapi-src/oneTBB). This provides the foundation for explicit chunking
within a Stan model (making each chunk small enough that its autodiff tape fits inside the CPU's L2 or L3 caches).

However, with Stan's standard `reduce_sum`, part of the work still runs outside the chunks on the main tape.
Specifically, when a model contains a nuisance block (e.g., one or more latent variables per subject, group or time
point), the main tape still stores one node per nuisance value, copies each chunk's slice of that block, and runs
single-threaded bookkeeping loops (recording the node addresses of the sliced argument, zeroing their partial
derivatives, and adding each chunk's partial derivatives back into them) across the whole block. At large $N$, those
passes over the full nuisance block exceed the CPU caches and spill into main RAM.

`nico_reduce_sum` eliminates that bottleneck by moving this work inside the chunks:

- **Chunk-local bookkeeping:** the address list, zeroing and derivative accumulation for the sliced argument are
  done inside each chunk, for that chunk's slice only.
- **Nuisance blocks held by NicoStan inside the chunks:** the nuisance blocks named in `nuisance_params` are
  taken out of the Stan parameters and stored by NicoStan in a flat array; each chunk reads only its own slice into
  its local chunk tape, and adds its nuisance derivatives directly back into NicoStan's gradient array, so the main
  tape holds no nodes per nuisance value.

Similarly, `nico_map_rect` is the counterpart of Stan's
[`map_rect`](https://mc-stan.org/docs/stan-users-guide/parallelization.html) for models whose parallel jobs must
each return a vector rather than a single scalar sum. Whereas Stan's `map_rect` gathers every job's inputs and
Jacobians onto the main tape, `nico_map_rect` reads each job's nuisance values directly inside that job's own
local tape instead.


### What nico_reduce_sum gives


For the discrete-time AR(1) stochastic volatility model (non-centred, with one latent innovation per time point as
its nuisance block), `nico_reduce_sum` is faster than Stan's `reduce_sum` at every $N$, and its gain rises with
$N$.

The table below reports the sampling speed (`TP_iter`, i.e., sampling iterations per second across all parallel
chains) of the `nico::math` (AVX) version with `nico_reduce_sum` divided by that of the same version with Stan's
`reduce_sum`, each timed at its own fastest layout of chains, threads per chain and chunks (on our AMD EPYC 9654
workstation running AVX-512 and our AMD Ryzen 7 5800H laptop running AVX2):

| N | Gain over Stan's `reduce_sum`: AMD EPYC 9654 (AVX-512) | Gain over Stan's `reduce_sum`: AMD Ryzen 7 5800H (AVX2) |
|---:|---:|---:|
| 500 | 1.13x | 1.17x |
| 10,000 | 1.30x | 1.36x |
| 50,000 | 2.11x | 2.54x |

With `nico_reduce_sum`, the AVX-512 version of this model is 3.02x, 4.23x and 5.21x faster than its `Stan::math`
version on the AMD EPYC 9654 ($N = 500, 10,000$ and $50,000$), and the AVX2 version is 2.97x, 4.52x and 4.69x
faster on the AMD Ryzen 7 5800H laptop - i.e., rising with $N$.

The speed-ups of the `nico::math` (AVX) versions over `Stan::math` for every benchmark model are in
[AVX-512 and AVX2 speed-ups over Stan::math](#avx-512-and-avx2-speed-ups-over-stanmath).


### nico_reduce_sum over the standard, non-chunked Stan model


Each ratio below gives the sampling speed (`TP_iter`, i.e., sampling iterations per second across all parallel chains
at 10 leapfrog steps per iteration) of a chunked NicoStan version divided by that of standard, non-chunked Stan
(run with `Stan::math` only and no chunking of any kind).

Each version is timed at its own fastest layout (shown beneath each ratio as `chains x threads per chain (number of
chunks)`), and each side is the median of repeated timings (3 repeats for NicoStan; 2 or 3 for standard Stan).
**Bold** values denote speed-ups above 5x.

For the first four models, the middle and larger dataset sizes are $N = 10,000$ and $N = 100,000$; for the IRT and
4LC-MVOP models, they are $N = 5000$ and $N = 50,000$. Comparisons 1 and 2, with auto-chunking, are in
[Auto-chunking over the standard, non-chunked Stan model](#auto-chunking-over-the-standard-non-chunked-stan-model).

**Comparison 3:** `nico::math` (AVX) with the fused `nico_` functions and `nico_reduce_sum` (the Shared-frailty Cox
survival model also uses `nico_map_rect`), auto-chunking off, relative to the faster of the two standard
(non-chunked) Stan baselines.

| Model (N) | AMD EPYC 9654, N = 500 | middle N | larger N | Ryzen 7 5800H, N = 500 | middle N | larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox survival (500, 10,000, 100,000) | 1.62x<br><sub>180 x 1 (1)</sub> | 0.67x<br><sub>180 x 1 (2)</sub> | 2.23x<br><sub>180 x 1 (128)</sub> | 1.38x<br><sub>16 x 1 (1)</sub> | 0.85x<br><sub>16 x 1 (8)</sub> | 1.42x<br><sub>16 x 1 (128)</sub> |
| Robust Student-t regression (500, 10,000, 100,000) | **5.40x**<br><sub>180 x 1 (1)</sub> | **5.50x**<br><sub>180 x 1 (2)</sub> | **20.84x**<br><sub>180 x 1 (8)</sub> | **5.40x**<br><sub>16 x 1 (1)</sub> | 4.53x<br><sub>16 x 1 (2)</sub> | **11.91x**<br><sub>16 x 1 (8)</sub> |
| Weibull survival (500, 10,000, 100,000) | 4.11x<br><sub>180 x 1 (1)</sub> | **5.24x**<br><sub>180 x 1 (2)</sub> | **19.27x**<br><sub>180 x 1 (8)</sub> | 3.87x<br><sub>16 x 1 (1)</sub> | 3.22x<br><sub>16 x 1 (2)</sub> | **12.23x**<br><sub>16 x 1 (8)</sub> |
| Hierarchical logistic regression (500, 10,000, 100,000) | 2.16x<br><sub>180 x 1 (1)</sub> | 1.79x<br><sub>180 x 1 (2)</sub> | **10.78x**<br><sub>180 x 1 (8)</sub> | 2.63x<br><sub>16 x 1 (1)</sub> | 1.98x<br><sub>16 x 1 (2)</sub> | **6.84x**<br><sub>16 x 1 (8)</sub> |
| Graded response IRT (500, 5000, 50,000) | **5.33x**<br><sub>180 x 1 (2)</sub> | **6.94x**<br><sub>180 x 1 (2)</sub> | **11.65x**<br><sub>180 x 1 (32)</sub> | 4.49x<br><sub>16 x 1 (2)</sub> | **5.16x**<br><sub>16 x 1 (4)</sub> | **7.35x**<br><sub>16 x 1 (32)</sub> |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP; 500, 5000, 50,000) | **10.86x**<br><sub>180 x 1 (2)</sub> | **15.92x**<br><sub>180 x 1 (8)</sub> | **21.07x**<br><sub>180 x 1 (128)</sub> | **7.79x**<br><sub>16 x 1 (2)</sub> | **10.41x**<br><sub>16 x 1 (32)</sub> | **14.96x**<br><sub>16 x 1 (512)</sub> |

**Comparison 4:** `nico::math` (AVX) without fused functions and with `nico_reduce_sum` (plus `nico_map_rect` for
Shared-frailty Cox survival), auto-chunking off, relative to the standard (non-chunked) Stan model without fused
functions.

| Model (N) | AMD EPYC 9654, N = 500 | middle N | larger N | Ryzen 7 5800H, N = 500 | middle N | larger N |
|---|---:|---:|---:|---:|---:|---:|
| Shared-frailty Cox survival (500, 10,000, 100,000) | 1.13x<br><sub>180 x 1 (1)</sub> | 1.17x<br><sub>180 x 1 (4)</sub> | 2.60x<br><sub>180 x 1 (128)</sub> | 1.76x<br><sub>16 x 1 (1)</sub> | 1.07x<br><sub>16 x 1 (8)</sub> | 1.86x<br><sub>16 x 1 (256)</sub> |
| Robust Student-t regression (500, 10,000, 100,000) | 0.95x<br><sub>180 x 1 (1)</sub> | 1.57x<br><sub>180 x 1 (8)</sub> | **7.17x**<br><sub>180 x 1 (64)</sub> | 1.16x<br><sub>16 x 1 (1)</sub> | 1.88x<br><sub>16 x 1 (4)</sub> | 4.74x<br><sub>8 x 2 (64)</sub> |
| Weibull survival (500, 10,000, 100,000) | 1.01x<br><sub>180 x 1 (1)</sub> | 2.17x<br><sub>180 x 1 (8)</sub> | **6.46x**<br><sub>90 x 2 (64)</sub> | 1.19x<br><sub>16 x 1 (1)</sub> | 1.87x<br><sub>16 x 1 (8)</sub> | 4.63x<br><sub>16 x 1 (64)</sub> |
| Hierarchical logistic regression (500, 10,000, 100,000) | 1.27x<br><sub>180 x 1 (1)</sub> | **5.02x**<br><sub>180 x 1 (8)</sub> | **9.11x**<br><sub>180 x 1 (128)</sub> | 1.51x<br><sub>16 x 1 (1)</sub> | 3.38x<br><sub>16 x 1 (8)</sub> | **6.42x**<br><sub>16 x 1 (64)</sub> |
| Graded response IRT (500, 5000, 50,000) | 2.23x<br><sub>180 x 1 (2)</sub> | 4.87x<br><sub>180 x 1 (32)</sub> | **7.38x**<br><sub>180 x 1 (256)</sub> | 2.12x<br><sub>16 x 1 (4)</sub> | 3.25x<br><sub>16 x 1 (64)</sub> | 4.51x<br><sub>16 x 1 (512)</sub> |
| Quad-latent-class comorbidity multivariate ordinal probit model (4LC-MVOP; 500, 5000, 50,000) | 2.99x<br><sub>180 x 1 (8)</sub> | 3.95x<br><sub>180 x 1 (64)</sub> | 4.97x<br><sub>90 x 2 (512)</sub> | 1.75x<br><sub>16 x 1 (8)</sub> | 2.25x<br><sub>16 x 1 (128)</sub> | 2.98x<br><sub>4 x 4 (1024)</sub> |


### What it changes inside Stan's autodiff system


`nico_reduce_sum` directly modifies Stan's internal automatic differentiation (autodiff) engine - the part of the
[Stan math library](https://github.com/stan-dev/math) that computes the gradient of the log density
([Carpenter et al., 2015](https://arxiv.org/abs/1509.07164)) - rather than only transforming the `.stan` model file.

Stan uses reverse-mode autodiff ([Margossian, 2019](https://arxiv.org/abs/1811.05031)): each mathematical
operation in the forward evaluation is recorded as a node (called a `vari`) on an autodiff tape stored in Stan's
memory allocator (the "arena"). The gradient is then computed in a single backwards sweep over that tape, in which
each node passes its **adjoint** (the partial derivative of the log density with respect to that node's value) back
to its input nodes.

More specifically, for a model with nuisance blocks NicoStan modifies three parts of this system:

- **Stan math's `reduce_sum`** (in `stan/math/rev/functor/reduce_sum.hpp`): the bookkeeping for the sliced argument
  (listing node addresses, zeroing partial derivatives and adding chunk derivatives back) runs inside each chunk for
  that chunk's slice only; furthermore, each chunk creates autodiff nodes only for its own slice of NicoStan's
  nuisance array and writes its derivatives straight back into NicoStan's gradient array, leaving zero per-unit
  nuisance nodes on the main tape.
- **Stan math's `map_rect`** (in `stan/math/rev/functor/map_rect_concurrent.hpp`), for `nico_map_rect`: each job
  reads and differentiates its own nuisance values on its own local tape.
- **BridgeStan's gradient call** ([BridgeStan](https://github.com/roualdes/bridgestan)'s `src/model_rng.cpp` and
  `src/bridgestan.cpp`): returns the nuisance-block gradient directly from NicoStan's array without extra copies.

On Linux, every NicoStan model is also compiled with an addition to Stan math's arena
(`stan/math/memory/stack_alloc.hpp`) that lets NicoStan release the memory of each thread's tape cleanly once its
sampling call finishes.

Because these changes affect only memory layout and where partial sums are accumulated, the resulting gradient matches
the unmodified Stan model to machine precision (verified across stochastic volatility, hierarchical logistic
regression, joint longitudinal-survival, population pharmacokinetic and IRT models across 96 cases per model;
largest relative difference 4.9e-16).


### Why it does not change the existing Stan, BridgeStan or cmdstanr installation


None of these edits are made to any existing Stan, BridgeStan or CmdStan installation. Stan's C++ math code is
largely header-only - i.e., rather than a shared system library, it is source code compiled directly into each
model's own `.so` file when that model is built - so changes to it affect only models compiled against that
copy.

NicoStan therefore copies the BridgeStan installation (including its bundled Stan math library) into its own cache
folder (`tools::R_user_dir("NicoStan", "cache")`), patches that private copy only, points BridgeStan at the cache
copy only whilst compiling a NicoStan model, and restores the original path immediately afterwards. In other words:

- The original BridgeStan folder is only read (to be copied), never modified.
- [CmdStan](https://github.com/stan-dev/cmdstan) (used by [cmdstanr](https://mc-stan.org/cmdstanr/) and
  [CmdStanPy](https://mc-stan.org/cmdstanpy/)) and [rstan](https://mc-stan.org/rstan/) are never touched at all.
- Any model compiled with cmdstanr, rstan or BridgeStan directly continues to build against its own unmodified copy
  of Stan, exactly as before.

Each patch is applied only when the copied file matches the exact expected source lines; otherwise NicoStan stops
with an error rather than patching a mismatched Stan version. Each cached copy is keyed by the BridgeStan path,
arena file and patch contents, so deleting the cache folder simply causes NicoStan to build a fresh copy on the next
run. These changes are currently available on Linux only.


### How to write a model for it


1. Declare each nuisance block in the `parameters` block as one of `vector[E]`, `row_vector[E]`, `array[E] real`,
   `array[E] vector[K]`, `array[E] row_vector[K]`, `matrix[R, C]` (read whole where used), `array[A] matrix[R, C]`,
   or a tuple of these (each component of a tuple becomes its own nuisance block), where `E` is the number of units.
   Each block may have one standard constraint (`<lower = a>`, `<upper = b>`, `<lower = a, upper = b>`,
   `<offset = a>`, `<multiplier = b>` or `<offset = a, multiplier = b>`) whose bounds do not depend on a nuisance
   block; NicoStan holds the unconstrained values and adds the log-Jacobian automatically. Any other container type
   stops with a descriptive error.
2. Make the nuisance block the **sliced** argument of `reduce_sum` or `reduce_sum_static` (also accepted as
   `nico_reduce_sum_static`), and place the observation-level calculations (the nuisance prior and likelihood terms)
   inside the partial-sum function. Note that Stan's `reduce_sum` slices arrays only, so a 1-D `vector[E]` block
   must be declared as `array[E] real` here (otherwise NicoStan stops with an error). A nuisance block passed as a
   shared argument is also read inside the chunks.
3. Name the nuisance blocks in `Nico_model$new()` via `nuisance_params` (see
   [Example 2](#example-2-several-nuisance-blocks)).


For example, in the hierarchical logistic regression with a non-centred random intercept and random slope per group,
the nuisance block `beta_raw` is sliced by group, and each chunk evaluates both the prior on its groups' `beta_raw`
and the likelihood of their observations (with the data sorted by group in `transformed data` so each chunk's
observations are contiguous):

```stan
functions {
  real partial_sum_groups_lpdf(array[] row_vector beta_raw_slice, int start, int end,
                               vector mu, vector sigma,
                               data array[] int y_sorted, data vector x_sorted,
                               data array[] int group_sorted,
                               data array[] int first_of_group, data array[] int last_of_group) {
    int first = first_of_group[start];
    int last = last_of_group[end];
    matrix[end - start + 1, 2] beta_raw_of_slice = to_matrix(beta_raw_slice);
    matrix[end - start + 1, 2] beta_of_slice;
    for (i in 1:2) {
      beta_of_slice[, i] = mu[i] + sigma[i] * beta_raw_of_slice[, i];
    }
    array[last - first + 1] int position_in_slice
      = to_int(to_array_1d(to_vector(group_sorted[first:last]) - (start - 1)));
    return std_normal_lupdf(to_vector(beta_raw_of_slice))
           + bernoulli_logit_lupmf(y_sorted[first:last] | beta_of_slice[position_in_slice, 1]
                                                          + beta_of_slice[position_in_slice, 2]
                                                            .* x_sorted[first:last]);
  }
}
parameters {
  array[K] row_vector[2] beta_raw;   // the nuisance block (one row per group)
  vector[2] mu;
  vector<lower=0>[2] sigma;
}
model {
  mu ~ normal(0, 2);
  sigma ~ normal(0, 2);
  target += reduce_sum_static(partial_sum_groups_lupdf, beta_raw, groups_per_chunk, mu, sigma,
                              y_sorted, x_sorted, group_sorted, first_of_group, last_of_group);
}
```

The full model (with its `data` and `transformed data` blocks) is
`inst/examples/benchmark_models/hierarchical_logistic_regression_chunked.stan`, and it is fitted with
`nuisance_params = c("beta_raw")`.

When compiling, NicoStan writes the `nico_reduce_sum` version of the model next to the original: each nuisance block's
declaration is kept as a comment, the `reduce_sum` call receives the block's indices as its sliced argument, and a
copy of the partial-sum function (named `<function>_nicostan_chunked_of_<block>`) reads that chunk's own values at
its start under the sliced argument's name, leaving the rest of the function unchanged. Any use of a nuisance block
outside `reduce_sum` still evaluates correctly, though it is not chunked.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## AVX-512 and AVX2 speed-ups over Stan::math

<a id="avx-512-and-avx2-speed-ups-over-stanmath"></a>

The tables below give, for every benchmark model and every N with saved layout timings, how much faster sampling is with nico::math (AVX) than with Stan::math. Two machines were used: the local-HPC (AMD EPYC 9654, 192 threads), which runs the AVX-512 version, and the laptop (AMD Ryzen 7 5800H, 16 threads), which runs the AVX2 version.

A speed-up is TP_iter(AVX) / TP_iter(Stan::math), where TP_iter is the number of sampling iterations per second over all chains, at L = 10 leapfrog steps per iteration. Each version is timed at its own fastest layout (chains, threads per chain and N_chunks), found by searching the layouts separately for each version, machine and N.

Every timed call starts its clock at its first iteration. A timed call with a divergent transition is not used. Where the fastest layouts were timed again 3 times, the speed-up uses the median of the 3 repeats ("median of 3"); otherwise it uses the single timing of the layout search ("single"). Where the two sides differ, the column gives the first version named in "Versions compared" first; a few cases have only 2 repeats ("median of 2").

Like is compared with like: nico::math (AVX) with Stan's reduce_sum against Stan::math with Stan's reduce_sum, and nico_reduce_sum against nico_reduce_sum. The second table compares nico::math (AVX) with the fused nico_ functions (e.g. the fused GHK) against Stan::math with Stan's fused functions (e.g. bernoulli_logit_glm), for the models where Stan has such a function. The speed-ups of NicoStan over the standard (i.e., non-chunked) Stan model are in [Auto-chunking over the standard (i.e., non-chunked) Stan model](#auto-chunking-over-the-standard-non-chunked-stan-model) (with auto-chunking) and in [nico_reduce_sum over the standard (i.e., non-chunked) Stan model](#nico_reduce_sum-over-the-standard-non-chunked-stan-model) (with nico_reduce_sum). Where a model has more than one Stan file for the same version, the fastest one is used.

### The fused nico_ functions over Stan's fused functions


| Model | N | Versions compared | AVX-512, local-HPC | timing | AVX2, laptop | timing |
|---|---:|---|---:|---|---:|---|
| Graded response IRT | 500 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 5.86x | median of 3 | 4.93x | median of 3 |
| Graded response IRT | 500 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 5.81x | median of 3 | 4.51x | median of 3 |
| Graded response IRT | 10,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 6.82x | median of 3 | 5.30x | median of 3 |
| Graded response IRT | 10,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 6.92x | median of 3 | 5.10x | median of 3 |
| Graded response IRT | 50,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 6.73x | median of 3 | 5.22x | median of 3 |
| Graded response IRT | 50,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 6.87x | median of 3 | 5.00x | median of 3 |
| Hierarchical logistic regression | 500 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.08x | median of 3 | 2.03x | median of 3 |
| Hierarchical logistic regression | 500 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 1.78x | median of 3 | 1.73x | median of 3 |
| Hierarchical logistic regression | 10,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.48x | median of 3 | 2.14x | median of 3 |
| Hierarchical logistic regression | 10,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 2.66x | median of 3 | 2.74x | median of 3 |
| Hierarchical logistic regression | 50,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.59x | median of 3 | 2.12x | median of 3 |
| Hierarchical logistic regression | 50,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 2.75x | median of 3 | 2.64x | median of 3 |
| Joint longitudinal and survival | 500 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.75x | single | 2.78x | single |
| Joint longitudinal and survival | 500 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 2.76x | median of 3 | 2.86x | median of 3 |
| Joint longitudinal and survival | 10,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.66x | single | 2.46x | single |
| Joint longitudinal and survival | 10,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 2.80x | median of 3 | 2.87x | median of 3 |
| Joint longitudinal and survival | 50,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.29x | single | 2.27x | single |
| Joint longitudinal and survival | 50,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 2.73x | median of 3 | 2.79x | median of 3 |
| Spatial logistic regression (HSGP) | 500 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 1.21x | median of 3 / single | 1.25x | median of 3 / single |
| Spatial logistic regression (HSGP) | 500 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 3.15x | single | 1.22x | single |
| Spatial logistic regression (HSGP) | 10,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 1.51x | median of 3 / single | 1.78x | median of 3 / single |
| Spatial logistic regression (HSGP) | 10,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 4.50x | single | 1.78x | single |
| Spatial logistic regression (HSGP) | 50,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.21x | median of 3 / single | 4.75x | median of 3 |
| Spatial logistic regression (HSGP) | 50,000 | nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 4.49x | single | 4.78x | single |
| Weibull survival | 500 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 2.26x | median of 3 | 2.93x | median of 3 |
| Weibull survival | 10,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 6.67x | median of 3 | 4.40x | median of 3 |
| Weibull survival | 50,000 | nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 6.60x | median of 3 | 4.70x | median of 3 |


Geometric means over the models at each N (number of models in brackets):


| Versions compared | N | AVX-512, local-HPC (models) | AVX2, laptop (models) |
|---|---:|---:|---:|
| nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 500 | 2.47x (5) | 2.52x (5) |
| nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 10,000 | 3.40x (5) | 2.94x (5) |
| nico::math (AVX) fused, reduce_sum over Stan::math fused, reduce_sum | 50,000 | 3.57x (5) | 3.55x (5) |
| nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 500 | 3.08x (4) | 2.28x (4) |
| nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 10,000 | 3.90x (4) | 2.91x (4) |
| nico::math (AVX) fused, nico_reduce_sum over Stan::math fused, nico_reduce_sum | 50,000 | 3.90x (4) | 3.64x (4) |


Over the models timed at N = 10,000 and 50,000, the geometric mean of the speed-ups of nico::math (AVX) over Stan::math with Stan's reduce_sum is 2.02x and 2.01x with AVX-512 (8 models) and 1.92x and 1.91x with AVX2 (8 models), and, with the fused functions on both sides, 3.40x and 3.57x with AVX-512 and 2.94x and 3.55x with AVX2 (5 models).
## How NicoStan works
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


Many Bayesian models have a relatively small number of parameters of direct interest (i.e., the "main" model parameters),
but a much larger (i.e., high-dimensional) block of latent variables (or "nuisance parameters");
for instance, models with random effects, stochastic volatility models,
and Gaussian process models (see the [Models with nuisance parameters](#models-with-nuisance-parameters-and-diffusion-pathspace-hmc)
section above for more examples).
As this nuisance block grows, standard HMC often becomes increasingly expensive.


To address this, NicoStan treats the nuisance parameters (in the unconstrained space) as a change of measure from a Gaussian reference measure
(based on [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003) and
[Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)) -
i.e., their posterior can be written as a Gaussian reference measure multiplied by a correction term.
This formulation is particularly useful when a Gaussian reference captures much of the nuisance-block structure;
for instance, a non-centred parameterisation such as `x = μ(θ) + L(θ)u`, with `u ~ N(0, I)`, gives a standard normal prior for `u`.
The nuisance posterior itself does not need to be Gaussian - its departure from the reference is retained in the correction term.


NicoStan samples the main parameters `θ` and the latent/nuisance parameters `u` **jointly**,
within the same hybrid HMC/diffusion-pathspace trajectory:

- The main model parameters are updated using standard HMC dynamics.
- For models with nuisance parameters,
the nuisance parameters are updated using **diffusion-pathspace HMC** ([Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)),
where the Gaussian part of the dynamics is solved exactly (it is a rotation),
so this Gaussian substep adds no integration error, regardless of the size of the nuisance block.
The complete trajectory also contains numerical steps for the remaining terms;
the Metropolis-Hastings acceptance step corrects their integration error.


Models without a nuisance block (e.g., standard univariate logistic regression) use standard HMC throughout.
In our initial tests, we have also found NicoStan to be more efficient than [Stan](https://mc-stan.org/)
(via [cmdstanr](https://mc-stan.org/cmdstanr/)) for some of these models;
we expect the different burnin/adaptation schemes to contribute to this, although the detailed comparisons are still in progress
(see [Benchmarks](#benchmarks) and [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc)).


The hybrid/joint sampling scheme uses a "kick-flow-kick" splitting
(`diffusion_HMC_integrator = "kick_flow_kick"`, the default of `$sample()`).
Its Gaussian-reference dynamics follow [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003)
and the diffusion-pathspace construction of [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001);
[Beskos et al., 2015](https://doi.org/10.1093/biomet/asv051) also describe joint updates of model parameters and latent driving variables.
Related approaches include Hilbert-space HMC with Ornstein-Uhlenbeck bridge velocities
([Pinski, 2021](https://doi.org/10.3390/e23050499)),
and pseudo-marginal HMC ([Alenlöv et al., 2021](https://jmlr.org/papers/v22/19-486.html)).


NicoStan also has the following two default options:


- **Shifted centre:** During burnin, the Gaussian reference is centred at a running estimate of the posterior mean of the nuisance block,
which is frozen before sampling (`theta_hat_us_rule = "running_mean_frozen"`), rather than at zero (`theta_hat_us_rule = "zero"`).
- **Nuisance mass:** each nuisance coordinate has its own mass,
estimated during burnin (`metric_type_nuisance = "Empirical"`);
alternatively, a single common mass (`"uniform_diag"`) or unit mass (`"unit"`) can be used.


<!-- Furthermore, the trajectory-length adaptation used during burnin
(e.g., ChEES-R or SNAPER; see the [Efficient burnin algorithms](#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc) section below)
is based on the main parameters only; hence, a large nuisance block does not dominate the adaptation.  -->


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Efficient burnin algorithms: ChEES-R-HMC and SNAPER-HMC
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan's burnin (i.e., warm-up) runs several chains in parallel,
and adapts the HMC tuning parameters using information pooled **across** all of the burnin chains (i.e., between-chain adaptation);
whereas Stan normally adapts each [NUTS-HMC](https://www.jmlr.org/papers/v15/hoffman14a.html) chain separately.


This between-chain adaptation is based on ChEES-HMC
([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html))
and SNAPER-HMC ([Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)).


More specifically, during burnin, NicoStan adapts:

- The step size, targeting a mean acceptance probability of `adapt_delta` (0.80 by default),
using an ADAM-type update ([Kingma and Ba, 2015](https://arxiv.org/abs/1412.6980));
the ADAM moments are reset, and the learning-rate schedule restarted, at the final metric update
(`eps_adam_reset_at_metric_end` and `eps_learning_rate_restart_at_metric_end`, both `TRUE` by default),
so that the step size settles on the final metric rather than on the acceptance crashes of the earlier metric windows.
- The mass matrix (i.e., metric) for the main parameters,
using either empirical covariance/variance estimates from the burnin chains (`metric_type_main = "Empirical"`, the default)
or a numerical Hessian (`metric_type_main = "Hessian"`);
more specifically, the Hessian is computed by finite (central) differences of the main-parameter gradients.
Both methods support a diagonal or dense Euclidean metric (`metric_shape_main = "diag"`, the default, or `"dense"`).
With the (default) empirical metric pooled across the burnin chains, NicoStan updates the metric
once a metric window holds 8 draws, and rescales the step size and trajectory length at each metric update
(i.e., multiplies them by $1/\sqrt{c}$, where $c$ is the geometric mean of the change in the diagonal of the inverse metric;
for a dense metric, the geometric mean of the ratios of its eigenvalues);
more specifically, a few draws are enough to replace an initial (unit) metric which is far off (e.g., for our ordinal LC-MVOP models),
whilst the rescaling means that these early updates do not disturb models whose initial metric is already close (e.g., our binary LC-MVP models).
These can be changed via the `$sample()` arguments `pooled_metric_warm_up`
(a number of draws, 8 by default, or `"hard"`, `"soft"`, `"first_window"`, `"n_over_n_plus_k"` or `"signal_to_noise"`)
and `metric_update_rescales_eps_and_tau` (`TRUE` by default).
The nuisance masses and centre are adapted separately (see [How NicoStan works](#how-nicostan-works)).
- The trajectory length, using the criterion selected via `burnin_algorithm`
(see [Trajectory-length adaptation algorithms](#the-trajectory-length-adaptation-algorithms) below),
also with an ADAM-type update.


The main/nuisance separation means that NicoStan can use a dense empirical or Hessian metric for the main block,
whilst retaining a diagonal for a much larger nuisance block (where computing a dense metric would be prohibitively expensive).
Stan's [standard HMC/NUTS metric interface](https://mc-stan.org/docs/cmdstan-guide/mcmc_config.html#metric)
selects a unit, diagonal or dense metric for the complete unconstrained parameter vector;
its dense option therefore includes the nuisance parameters too, rather than exposing separate main/nuisance metric choices.
This distinction allows NicoStan to use a dense main-parameter metric without constructing/storing a dense metric
for the entire latent/nuisance block.


### The trajectory-length adaptation algorithms


Use `burnin_algorithm` (an argument of `$sample()`) to choose the trajectory-length adaptation algorithm;
the default is `"CHESSR"` (ChEES-R):


- `"CHESSR"` (**ChEES-R**, the default): The ChEES-rate criterion,
using the squared change in the monitored parameters' centred squared radius per realised trajectory length.
Proposed by [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3).
- `"SNAPER"` (**SNAPER**): Learns a difficult main-parameter direction,
and adapts the trajectory length using squared changes along that direction per unit length.
Proposed by [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3).
- `"ChEES"` (**ChEES**): Uses the squared change in the monitored parameters' centred squared radius,
without dividing by trajectory length.
Proposed by [Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html).
- `"ESJD"` (**ESJD rate**): Uses the squared jumped distance of the monitored parameters
(in the coordinates defined by the current mass matrix) per unit trajectory length,
i.e., each trajectory's squared jump divided by its own length.
Based on the expected squared jumped distance of [Pasarica and Gelman, 2010](https://www.jstor.org/stable/24308995).
- `"ESJD_CHESSR"` (**ESJD × ChEES-R**), `"ESJD_SNAPER"` (**ESJD × SNAPER**),
`"ESJD_CHESSR_SNAPER"` and `"ESJD_w50_CHESSR_w25_SNAPER_w25"`: the geometric means (blends) of the ESJD-rate criterion
with ChEES-R and / or SNAPER
(see [Blended trajectory-length criteria](#blended-trajectory-length-criteria-geometric-means-of-esjd-chees-r-and-snaper) below).


ChEES measures squared changes in the centred squared radius of the parameter vector
([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html)).
ChEES-R (the ChEES-Rate criterion of [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3))
divides this change by the trajectory length, so that trajectory length is used as a proxy for computational cost.
SNAPER-HMC ([Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3))
focuses the corresponding criterion along the first principal component
(i.e., the direction of largest variance in the coordinates used for adaptation).


The position-based criteria use the main parameters in coordinates defined by the current mass matrix
(similarly to [Riou-Durand et al., 2023](https://proceedings.mlr.press/v206/riou-durand23a.html)).
<!-- If `BᵀB = M`, these coordinates are `z = B(θ - μ)`.  -->
<!-- Both diagonal and dense main-parameter metrics are supported, -->
<!-- and SNAPER-HMC learns its direction in the same coordinates. -->


The table below compares the trajectory-length criteria in NicoStan.
Note that z denotes the parameters in the coordinates defined by the current mass matrix, z₀ and z′ the start
and end of a trajectory, m the running estimate of the posterior mean and t the (jittered) length of a trajectory;
by default, every criterion weights each chain's proposal by its acceptance probability.


| `burnin_algorithm` | What it maximises | Per unit trajectory length? | Statistic used | Means (bulk) vs. second moments (tail)¹ | τ gradient estimator | Cost normalisation |
| --- | --- | --- | --- | --- | --- | --- |
| `"ESJD"` | Expected squared jumped distance rate | Yes (each trajectory's jump ÷ its own t) | Jump distance, ‖z′ − z₀‖², over all monitored coordinates | Means (linear), averaged over all monitored coordinates | End-point (`tau_gradient_estimator = "forward"`, the default) or both ends (`"two_ended"`) | ÷ t (optional step offset² and `tau_cost_exponent`) |
| `"ChEES"` | Expected squared change in the centred squared radius, ½‖z − m‖² | No (per iteration) | Squared radius of all monitored coordinates | Second moments (quadratic), weighted towards the largest-variance directions | End-point (default) or both ends | None |
| `"CHESSR"` (ChEES-R) | ChEES per unit trajectory length | Yes (÷ its own t) | Squared radius of all monitored coordinates | Second moments (quadratic), weighted towards the largest-variance directions | End-point (default) or both ends | ÷ t (optional step offset² and `tau_cost_exponent`) |
| `"SNAPER"` | Expected squared change in (wᵀ(z − m))² per unit trajectory length | Yes (÷ its own t) | Squared projection onto a learned leading principal direction, w | Second moments (quadratic), along one direction | End-point (default) or both ends | ÷ t (optional step offset² and `tau_cost_exponent`) |
| `"ESJD_CHESSR"`, `"ESJD_SNAPER"` | The geometric mean of the ESJD rate and the ChEES-R (or SNAPER) criterion | Yes (each component ÷ its own t) | Those of the two components | Both (linear and quadratic), each with weight ½ on the log scale | End-point (default) or both ends | As for the components |
| `"ESJD_CHESSR_SNAPER"`, `"ESJD_w50_CHESSR_w25_SNAPER_w25"` | The weighted geometric mean of the ESJD rate, ChEES-R and SNAPER | Yes (each component ÷ its own t) | Those of the three components | Both (linear and quadratic); weights ⅓, ⅓, ⅓ or 0.50, 0.25, 0.25 on the log scale | End-point (default) or both ends | As for the components |


¹ "Second moments" refers to the squared (quadratic) statistics, which are closer to the tail ESS than the means;
however, they are not the same as the quantile-based tail ESS.

² Via the `$sample()` argument `rate_criterion_cost_offset_steps` (0, i.e., no offset, by default).


For the ESJD rate (and for the ESJD component of every blend), `esjd_jump_power` (2 by default) also allows
the jump to be raised to the power of 3 or 4, rather than 2.


By default, the trajectory-length criterion monitors every main parameter;
however, for the LC-MVP and LC-MVOP models of the [BayesMVP extension](#bayesmvp-multivariate-probit-models)
(`Model_type = "LC_MVP"` and `"LC_MVOP"`),
it instead monitors the parameters which test sensitivity, specificity and disease prevalence depend on -
more specifically, `beta` and `p_raw` for the LC-MVP, and `beta`, `p_raw` and `C_unc_vec` for the LC-MVOP.
Note that `beta` contains the class-specific coefficients of the latent test variables
(i.e., their means, when there are no covariates), which give each test's sensitivity and specificity,
and `p_raw` is the disease prevalence (on the unconstrained scale);
for the ordinal tests of the LC-MVOP, the sensitivity and specificity at each threshold
also depend on the cutpoints (`C_unc_vec`, on the unconstrained scale).
For any model and any `burnin_algorithm`, `interest_only` (e.g., `interest_only = c("beta", "p_raw")`)
restricts the criterion to the named main-parameter families,
whilst `tau_adaptation_block = "main"` (without `interest_only`) monitors every main parameter.


We checked NicoStan's SNAPER and ChEES-R implementations against the authors' own [JAX](https://github.com/jax-ml/jax) implementation
(the SNAPER-HMC notebook accompanying [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3))
on the German Credit logistic regression of the [Inference Gym](https://github.com/tensorflow/probability/tree/main/spinoffs/inference_gym);
more specifically, we compared the minimum (over parameters) ESS of the centred squared draws per gradient evaluation,
i.e., the quantity their paper reports.
NicoStan's SNAPER agrees with their implementation to within 5%,
and their ChEES-R value is reproduced once two differences are accounted for:
(i) their implementation divides the ChEES-R and SNAPER criteria by the trajectory length plus one step size
(i.e., it charges the extra gradient evaluation of each iteration), which NicoStan offers via the `$sample()` argument
`rate_criterion_cost_offset_steps`; and
(ii) their sampling phase draws the jittered trajectory lengths from a Halton sequence rather than independently,
which is worth around 15% ESS per gradient on this model (NicoStan offers this via `tau_jitter_sampling_type = "halton"`; see below).
Note that on our latent-class benchmarks the first of these makes the adapted trajectories longer
and the ESS per gradient lower; hence, NicoStan divides by the trajectory length alone by default.


The default trajectory-length settings differ between burnin and sampling:


- **Burnin:** randomised trajectory length by default (`randomize_tau_burnin = TRUE`),
drawn as in the sampling phase; setting `randomize_tau_burnin = FALSE` instead fixes the trajectory length
for each burnin iteration at the current tuning setting, which saves burnin time compared to using a randomised $\tau$.
- **Post-burnin (sampling phase):** randomised trajectory length (`randomize_tau_sampling = TRUE`) -
drawn uniformly between zero and twice the adapted scale (i.e., $\tau \sim \text{uniform}(0, 2 \bar\tau)$) -
with at least one integration step ($L \ge 1$).
By default, these lengths are drawn independently (`tau_jitter_sampling_type = "uniform"`);
alternatively, `tau_jitter_sampling_type = "halton"` takes them from a Halton (base-2 van der Corput) sequence over the same range,
as in the SNAPER-HMC authors' implementation.
In our testing, this gave about 10% more ESS of the posterior SD per gradient on the German Credit regression,
and no measurable change on our binary LC-MVP models.


Note that `manual_tau` separately controls whether the trajectory length is adapted at all -
$\tau$ can instead be set manually, by specifying `manual_tau = TRUE`, and its fixed value by specifying
`tau_if_manual` (e.g., `tau_if_manual = 3.0` to fix $\tau = 3$).


### Blended trajectory-length criteria: geometric means of ESJD, ChEES-R and SNAPER


NicoStan also offers four blended criteria, which are geometric means of the ESJD-rate criterion
and the ChEES-R and / or SNAPER criteria.
They are described in more detail in
*NicoStan: between-chain adaptive hybrid diffusion-pathspace HMC for general Stan models* (in preparation).


The three criteria which they blend are the following.
Each criterion uses the main parameters in the coordinates defined by the current mass matrix,
$z = B(\theta - m)$, where $B$ is the (upper-triangular) Cholesky factor of the metric (i.e., $B^\top B = M$)
and $m$ is the running estimate of the posterior mean;
$\tau^{(i)}$ is the (jittered) trajectory length of iteration $i$:

- **ESJD rate** (`"ESJD"`): the expected squared jump of $z$ itself, per unit trajectory length,
$C_{ESJD} = \mathbb{E}\left[ \lVert z^{(i+1)} - z^{(i)} \rVert_2^2 / \tau^{(i)} \right]$.
- **ChEES-R** (`"CHESSR"`; [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)):
the expected squared change in the ChEES function, $\varphi_{ChEES} = \tfrac{1}{2} \lVert z \rVert_2^2$
([Hoffman et al., 2021](https://proceedings.mlr.press/v130/hoffman21a.html)), per unit trajectory length,
$C_{ChEESR} = \mathbb{E}\left[ \left( \varphi_{ChEES}(\theta^{(i+1)}) - \varphi_{ChEES}(\theta^{(i)}) \right)^2 \right] / \tau$.
- **SNAPER** (`"SNAPER"`; [Sountsov and Hoffman, 2022](https://arxiv.org/abs/2110.11576v3)):
the same along the learned first principal component $v$, with $\varphi_{SNAPER} = (v^\top z)^2$,
$C_{SNAPER} = \mathbb{E}\left[ \left( \varphi_{SNAPER}(\theta^{(i+1)}) - \varphi_{SNAPER}(\theta^{(i)}) \right)^2 \right] / \tau$.


The blends are:

| `burnin_algorithm` | Criterion |
| --- | --- |
| `"ESJD_CHESSR"` (ESJD × ChEES-R) | $C_{ESJD \times ChEESR} = \sqrt{C_{ESJD} \cdot C_{ChEESR}}$ |
| `"ESJD_SNAPER"` (ESJD × SNAPER) | $C_{ESJD \times SNAPER} = \sqrt{C_{ESJD} \cdot C_{SNAPER}}$ |
| `"ESJD_CHESSR_SNAPER"` | $\left( C_{ESJD} \cdot C_{ChEESR} \cdot C_{SNAPER} \right)^{1/3}$, i.e., the equally weighted geometric mean of the three |
| `"ESJD_w50_CHESSR_w25_SNAPER_w25"` | $\exp\left( 0.50 \log C_{ESJD} + 0.25 \log C_{ChEESR} + 0.25 \log C_{SNAPER} \right)$, i.e., weights 0.50, 0.25 and 0.25 on the logarithms |


In each blend, every component is computed exactly as it is for that criterion alone,
and $\tau$ is updated (by ADAM) along the same weighted average of the components' derivatives of $\log C$ with respect to $\log \tau$;
a burnin iteration where any component has no positive (acceptance-weighted) value leaves $\tau$ unchanged.


Why a geometric mean: maximising a geometric mean is equivalent to maximising the average of the logarithms of the criteria;
in other words, each criterion contributes equally (or with its stated weight) to the choice of $\tau$, regardless of its scale.
ESJD measures the jumps of the parameters themselves (a first-moment, i.e., linear, statistic),
whereas ChEES-R and SNAPER measure the changes of squared (quadratic) statistics, which are closer to the ESS of the posterior SD;
hence, a blend asks the trajectory length to serve both.
In our preliminary pilot runs on the latent class models of [BayesMVP](https://github.com/CerulloE1996/BayesMVP)
(see below), ESJD chose shorter trajectories than ChEES-R and SNAPER in all 4 cells,
and the blends' trajectory lengths lay between (or at) those of their two components in 7 of the 8 comparisons
(e.g., for the binary LC-MVP with $N = 10{,}000$ and a 125-iteration burnin: $\tau = 1.51$ for ESJD,
1.81 for ESJD × ChEES-R, 1.77 for ESJD × SNAPER, 2.43 for ChEES-R and 2.50 for SNAPER).
Note that this is not a property of ESJD on every target: for a unit Gaussian with exact dynamics,
the ESJD rate is maximised at a longer (fixed) trajectory length than ChEES-R ($t = 2.33$ vs. $1.17$),
since the squared radius oscillates twice as fast as the position.


Preliminary results, for the models with and without a nuisance block: the table below summarises a preliminary benchmark of eight criteria within NicoStan on seven models
(stochastic volatility, latent diffusion survival, joint longitudinal and survival,
hierarchical logistic regression, Gaussian process regression, Weibull survival, and robust regression with Student-t errors),
each at its first $N$ and at $10 \times N$, with burnin lengths of 250 and 125 iterations
(i.e., 14 cells per $N$; 10 seeds per cell; diffusion HMC for the nuisance blocks).
Each entry is a ratio to the best criterion of the cell, so that 1.00 is the best and, e.g., 1.20 is 20% worse:
for the time to a minimum ESS of 1000, the criterion's geometric mean (over the seeds) divided by that of the best
criterion of the cell; for the minimum ESS per 1000 gradients, the best criterion's value divided by the
criterion's, so that above 1 is worse in both columns.
"Average ratio" is the geometric mean of this ratio over the 14 cells, "worst ratio" its largest value,
and "cells OK" the number of cells in which the criterion was the best, or within noise of the best
(i.e., with the 95% interval of its seed-matched ratio within ±25%).
The three-way blends are `"ESJD_CHESSR_SNAPER"` (equal weights) and `"ESJD_w50_CHESSR_w25_SNAPER_w25"` (0.50 / 0.25 / 0.25).


| $N$ | Criterion | Time to min ESS of 1000: average ratio to the best | worst ratio | cells OK (of 14) | Min ESS per 1000 gradients: average ratio to the best | worst ratio | cells OK (of 14) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First $N$ | ChEES | 1.107 | 1.76 | 5 | 1.483 | 2.43 | 3 |
| First $N$ | ChEES-R (default) | 1.086 | 1.36 | 7 | 1.211 | 1.77 | 5 |
| First $N$ | SNAPER | **1.045** | **1.19** | 10 | **1.136** | **1.39** | 6 |
| First $N$ | ESJD | 1.073 | 1.30 | **11** | 1.214 | 1.87 | 6 |
| First $N$ | ESJD × ChEES-R | 1.067 | 1.30 | 10 | 1.154 | 1.60 | 6 |
| First $N$ | ESJD × SNAPER | 1.068 | 1.39 | 5 | **1.128** | 1.88 | **10** |
| First $N$ | ESJD × ChEES-R × SNAPER (equal weights) | 1.242 | 1.43 | 1 | 1.145 | 1.70 | 7 |
| First $N$ | ESJD × ChEES-R × SNAPER (0.50 / 0.25 / 0.25) | 1.242 | 1.45 | 3 | 1.160 | 1.75 | 8 |
| $10 \times N$ | ChEES | 1.233 | 1.74 | 3 | 1.489 | 2.72 | 2 |
| $10 \times N$ | ChEES-R (default) | **1.076** | 1.21 | 9 | 1.130 | 1.35 | 8 |
| $10 \times N$ | SNAPER | 1.090 | 1.43 | 8 | 1.159 | 1.47 | 4 |
| $10 \times N$ | ESJD | 1.119 | 2.32 | 9 | 1.167 | 2.69 | 8 |
| $10 \times N$ | ESJD × ChEES-R | **1.069** | 1.21 | 10 | 1.107 | 1.31 | 11 |
| $10 \times N$ | ESJD × SNAPER | 1.082 | 1.48 | **12** | 1.109 | 1.52 | 9 |
| $10 \times N$ | ESJD × ChEES-R × SNAPER (equal weights) | 1.096 | 1.21 | 8 | 1.088 | **1.25** | 10 |
| $10 \times N$ | ESJD × ChEES-R × SNAPER (0.50 / 0.25 / 0.25) | 1.084 | **1.16** | 7 | **1.062** | **1.25** | **12** |

(Bold: the best of each column at each $N$, and any average or worst ratio within 1% of it. Preliminary.)


In other words (preliminary): no criterion was uniformly best;
at the first $N$, SNAPER was closest to the best for the time to a minimum ESS of 1000 (1.045, i.e., 4.5% slower
than the best criterion of each cell on average) and had the smallest worst ratios for both endpoints,
whilst ESJD × SNAPER was closest to the best for the minimum ESS per 1000 gradients (1.128, with SNAPER within 1%: 1.136);
at $10 \times N$, ESJD × ChEES-R was closest to the best for the time to a minimum ESS of 1000
(1.069, with ChEES-R within 1%: 1.076),
whilst the weighted three-way blend (0.50 / 0.25 / 0.25) was closest to the best for the minimum ESS per 1000 gradients
(1.062), had the smallest worst ratios for both endpoints (1.16 and 1.25) and the most cells OK for that endpoint (12 of 14).
ChEES (without the division by the trajectory length) was furthest from the best for the minimum ESS per 1000 gradients
at both $N$, and for the time to a minimum ESS of 1000 at $10 \times N$;
at the first $N$, the two three-way blends were furthest from the best for the time to a minimum ESS of 1000 (1.242).


Preliminary results, for the latent class models of BayesMVP: in a preliminary pilot study on the binary LC-MVP ($N = 10{,}000$) and the ordinal LC-MVOP ($N = 1000$),
with burnin lengths of 125 and 250 iterations (4 cells; 20 seeds per criterion and cell; 400 runs in all),
the average ratios to the best criterion of each cell (1.00 = the best; above 1 is worse) were:

| Criterion | Gradient evaluations to the target min ESS: average ratio | worst ratio | cells OK (of 4) | Min ESS per 1000 gradients: average ratio | worst ratio | cells OK (of 4) |
| --- | --- | --- | --- | --- | --- | --- |
| ESJD | **1.072** | **1.171** | **3** | **1.091** | **1.204** | **3** |
| ESJD × SNAPER | 1.139 | 1.265 | 2 | 1.156 | 1.265 | 1 |
| SNAPER | 1.161 | 1.405 | 2 | 1.162 | 1.405 | 2 |
| ChEES-R (default) | 1.253 | 1.765 | 1 | 1.262 | 1.766 | 1 |
| ESJD × ChEES-R | 1.293 | 1.646 | 1 | 1.316 | 1.647 | 0 |

("Cells OK": the best of the cell, or within noise of it with the 95% interval within ±25%. Preliminary.)

Hence, on these latent class models, ESJD × SNAPER was second only to ESJD,
whilst ESJD × ChEES-R was last on average;
the three-way blends were not part of this pilot study.


**How to choose a blend.** NicoStan's default is ChEES-R (`burnin_algorithm = "CHESSR"`);
to use a blend, pass its name to `$sample()`, e.g. (the call of [Example 1](#example-1-a-logistic-regression-with-random-intercepts-ie-one-nuisance-block) with the blend in place of the default):

```r
model$sample(n_burnin = 125, n_iter = 250,
             n_chains_burnin = 4, n_chains_sampling = 4, n_superchains = 2,
             init_lists_per_chain = initial_values,
             burnin_algorithm = "ESJD_CHESSR_SNAPER",
             diffusion_HMC = TRUE, partitioned_HMC = FALSE,
             seed = 2026)
```

where `burnin_algorithm` is one of `"ESJD_CHESSR"`, `"ESJD_SNAPER"`, `"ESJD_CHESSR_SNAPER"` or
`"ESJD_w50_CHESSR_w25_SNAPER_w25"` (the names are not case-sensitive; e.g., `"esjd_chessr_snaper"` also works).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Saving the burnin: stop a fit and pick it up again without a second burnin
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


For large models, burnin (i.e., warm-up) is often a large share of the total run time.
NicoStan can therefore save the burnin the moment it ends, and start any later run from it,
using two arguments of `$sample()`:

- `burnin_save_path`: the path of a file.
The burnin record (i.e., the adapted step size, the trajectory length, the metric and the final states of the burnin chains)
is written there as soon as the main burnin ends, i.e., **before** any sampling.
Hence, a run which stops during sampling (e.g., a cluster job which reaches its time limit) has not lost its burnin.
The file is first written under another name and then renamed, so a run which stops whilst writing it leaves no half-written file.
- `burnin_reuse_path`: the path of a file saved through `burnin_save_path`.
The main burnin is then **not** run: the saved record is taken in its place, and sampling starts straight after it.


This is useful for, e.g.:

- picking up a fit which stopped during sampling, without paying for the burnin twice;
- running more sampling iterations after seeing that the effective sample size (ESS) is too low;
- running a long fit in several pieces on a cluster with a short time limit (to continue from the last sampling iteration, see [Top-ups](#top-ups)).


For example (the call of [Example 1](#example-1-a-logistic-regression-with-random-intercepts-ie-one-nuisance-block),
with the burnin saved in the first run and taken from the file in the second):

```r
##
## ---- the first run: the burnin is saved the moment it ends (before any sampling):
##
model$sample(n_burnin = 125, n_iter = 250,
             n_chains_burnin = 4, n_chains_sampling = 4, n_superchains = 2,
             init_lists_per_chain = initial_values,
             burnin_save_path = "burnin_of_example_1.rds",
             diffusion_HMC = TRUE, partitioned_HMC = FALSE,
             seed = 2026)
##
## ---- any later run: no second burnin (here with 4 times as many sampling iterations):
##
model$sample(n_burnin = 125, n_iter = 1000,
             n_chains_burnin = 4, n_chains_sampling = 4, n_superchains = 2,
             init_lists_per_chain = initial_values,
             burnin_reuse_path = "burnin_of_example_1.rds",
             diffusion_HMC = TRUE, partitioned_HMC = FALSE,
             seed = 2027)
```

The saved burnin must come from the same model, the same data and the same burnin settings as the run which takes it.


In Stan (and, to our knowledge, in other general-purpose MCMC software), there is no single switch for this:
to pick a fit up again, the user has to extract the adapted step size, the metric and the last draws,
and pass them back by hand with adaptation switched off.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Top-ups
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


Suppose you've run 500 sampling iterations per chain. The chains have mixed well, but the Monte Carlo standard error of a posterior mean is still too large. You'd like another 500 iterations per chain. Do you really need to fit the model again from scratch?

**No.**

As described in [Saving the burnin](#saving-the-burnin-stop-a-fit-and-pick-it-up-again-without-a-second-burnin), NicoStan allows you to reuse the results of a previous burnin. However, there is an important distinction between reusing the burnin and *continuing* the sampling. Reusing the burnin alone starts the chains from the end of burnin, not from the last sampling iteration.

With the BayesMVP extension to NicoStan, you can also save the last position of each sampling chain (including all nuisance parameters), and subsequently continue sampling from these positions, using the same adapted step size, trajectory length and metric. This option is available for models fitted using `BayesMVP::MVP_model$new()`, not `NicoStan::Nico_model$new()`.

For example:

|  | Initial fit | Top-up | Total |
| --- | ---: | ---: | ---: |
| Main burnin iterations per chain | 500 | 0 | 500 |
| Sampling iterations per chain | 500 | 500 | 1000 |

This is particularly useful for computationally expensive models, and for running long fits on HPC clusters which impose a time limit per job.

### How to top up a fit

The following example uses `parallel_method = "RcppParallel"` (the default). We turn off the preliminary step size calibration here, as it would otherwise read or write the same sampler state files. In both calls to `$sample()`, use:

```r
calibrate_eps_on_sampling_chains_before_sampling = FALSE,
repeat_sampling_with_eps_refitted_if_mean_acceptance_outside = NULL
```

**(a) The initial fit**

Before calling `$sample()`, specify where to save the state of the sampler:

```r
old <- options(files_of_a_fit_in_pieces_of_BayesMVP = list(
    save_the_state_of_the_sampler_to = "state_1.rds"
))
```

In `$sample()`, specify:

```r
n_iter           = 500,
burnin_save_path = "burnin.rds"
```

Save the posterior draws before calling `$sample()` again on the same object, as the subsequent call replaces the previous result.

**(b) The top-up**

```r
options(files_of_a_fit_in_pieces_of_BayesMVP = list(
    continue_from_the_state_of_the_sampler_in = "state_1.rds",
    save_the_state_of_the_sampler_to          = "state_2.rds"
))
```

Use the same model, data and sampling settings (including the number of sampling chains), but a **different seed**, replacing `burnin_save_path` with `burnin_reuse_path`:

```r
n_iter            = 500,
burnin_reuse_path = "burnin.rds"
```

Note that `n_iter` is the number of **additional** sampling iterations per chain, i.e., 500 rather than 1000.

Afterwards, restore the previous R options, even if the top-up fails:

```r
options(old)
```

**(c) Combining the posterior draws**

When continuing from the saved sampler state, append the additional draws to their respective chains, and recompute the posterior summaries and convergence diagnostics using all 1000 sampling iterations per chain.

Note that the saved sampler state contains the model data, but not the complete posterior draws. It should therefore be stored as securely as the original data.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Custom AVX2 and AVX-512 functions
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan can also use our custom C++, vectorised (i.e., SIMD) mathematical functions,
which are supplied by [NicoSIMD](#nicosimd-the-simd-functions-on-every-device),
the SIMD library of both NicoStan and [BayesMVP](https://github.com/CerulloE1996/BayesMVP).
These include, for instance, exponentials (`nico_exp()`), logarithms (`nico_log()`),
and normal distribution functions (`nico_Phi()`, `nico_inv_Phi()`, `nico_Phi_approx()` and `nico_inv_Phi_approx()`),
as well as their derivatives, log densities, GLMs and fused likelihood functions.


- **AVX2:** four double-precision values per vector operation; supported by most x86-64 CPUs.
- **AVX-512:** eight double-precision values per vector operation, on supported processors.
- **General Stan models:** declare and call the `nico_` functions in the `.stan` model,
then supply their C++ header via `Stan_cpp_user_header`
(`NicoSIMD::fn_include_folder_Stan_user_header_and_build_arguments_of_NicoSIMD_for_this_CPU()` gives the header
and the build arguments for the CPU in use, see
[Example 3](#example-3-the-multivariate-ordered-probit-model-with-the-fused-ghk-function-and-with-bayesmvp)).
- **Specialised [BayesMVP](https://github.com/CerulloE1996/BayesMVP) models:**
the same NicoSIMD functions are used within the native implementations.


Note that the AVX versions are not a drop-in switch for an existing Stan model;
more specifically, the user has to re-write their Stan model (i.e., the `.stan` file),
so that it calls the `nico_` functions of NicoSIMD in place of the Stan::math ones.


The comparison examples (whose Stan models have already been re-written in this way)
support separate `math_backend = "Stan"`, `"AVX2"` and `"AVX512"` options.
The compiled AVX model reports its vector size (i.e., four for AVX2 and eight for AVX-512),
so that one can check which version is being used.
Note that the model should be compiled on the same machine used for the sampling,
since the available instruction sets depend on the CPU
(see the end of this section for how to check which ones a CPU supports).


### NicoSIMD: the SIMD functions on every device


SIMD (single instruction, multiple data) instructions apply one operation
(for instance, an addition, a multiplication, or one step of the polynomial approximation of `exp()`)
to several numbers at once, all held in one wide register of the CPU.
Which SIMD instructions are available depends on the CPU's instruction set;
more specifically:

- **AVX2** (Advanced Vector Extensions 2; 256-bit registers, i.e., four double-precision values per instruction)
is an x86 (Intel and AMD) instruction set.
It is supported by every Intel Core CPU since the 4th-generation Core CPUs ("Haswell"),
and by every AMD CPU since "Excavator", including every AMD Ryzen, Threadripper and EPYC CPU;
note that some low-power Intel CPUs (e.g., older Atom, Celeron and Pentium models) do not support it.
- **AVX-512** (512-bit registers, i.e., eight double-precision values per instruction)
is also an x86 instruction set.
It is supported by AMD's Zen 4 and Zen 5 CPUs (e.g., Ryzen 7000 and 9000, and EPYC 9004 and 9005),
by Intel's Xeon (server) CPUs since Skylake-SP,
and by some 10th- and 11th-generation Intel laptop and desktop CPUs;
however, it is switched off in Intel's 12th-generation (and later) consumer CPUs.
- **NEON** (also called Advanced SIMD; 128-bit registers, i.e., two double-precision values per instruction)
is the SIMD instruction set of ARM CPUs, which have no AVX.
It is supported by every 64-bit ARM CPU, for instance:
Apple Silicon (M1-M4) Macs,
Qualcomm Snapdragon CPUs (including the Snapdragon X CPUs of Windows on ARM laptops),
the Raspberry Pi 3, 4 and 5 (with a 64-bit operating system),
and ARM servers such as AWS Graviton, NVIDIA Grace and Ampere Altra.


NicoSIMD (named, like NicoStan, after Nico) is the one SIMD library of both NicoStan and BayesMVP:
a separate, header-only R package, which both packages import, and which is bundled with NicoStan
(in its `inst/NicoSIMD` folder), so that `install_NicoStan()` installs it first.
Every SIMD function is called from Stan by its `nico_` name, as an external function
(declared in the `functions` block with no body, and compiled with `--allow-undefined` and NicoSIMD's header).
More specifically, NicoSIMD holds:


| Category | `nico_` functions (examples) | Fused |
|---|---|---|
| Elementwise functions (for a `vector`, a `row_vector` and a `matrix`) | `nico_exp`, `nico_expm1`, `nico_log`, `nico_log1p`, `nico_log1m`, `nico_log1p_exp`, `nico_log1m_exp`, `nico_inv_logit`, `nico_log_inv_logit`, `nico_log1m_inv_logit`, `nico_logit`, `nico_Phi`, `nico_Phi_approx`, `nico_log_Phi`, `nico_log_Phi_approx`, `nico_inv_Phi`, `nico_inv_Phi_from_log_p`, `nico_inv_Phi_approx`, `nico_inv_Phi_approx_from_logit_prob`, `nico_tanh`, `nico_sqrt`, `nico_square` | no |
| Reductions and matrix functions | `nico_log_sum_exp`, `nico_sum_log`, `nico_sum_log_square_plus`, `nico_dot_product_exp`, `nico_cholesky_decompose`, `nico_gp_exp_quad_cov` | no |
| Log densities of whole vectors | `nico_normal_lpdf`, `nico_student_t_lpdf`, `nico_weibull_lpdf`, `nico_weibull_lccdf`, `nico_bernoulli_logit_lpmf`, `nico_binomial_lpmf`, `nico_ordered_logistic_lpmf` | no |
| GLMs of Stan::math | `nico_normal_id_glm_lpdf`, `nico_bernoulli_logit_glm_lpmf`, `nico_ordered_logistic_glm_lpmf` | yes |
| Our own fused likelihoods (no Stan built-in) | `nico_bernoulli_probit_glm_lpmf`, `nico_bernoulli_logit_glm_w_coeffs_by_grp_lpmf`, `nico_bernoulli_logit_grouped_regression_lpmf`, `nico_bernoulli_logit_glm_w_tensor_basis_lpmf`, `nico_student_t_id_glm_lpdf`, `nico_weibull_log_glm_lpdf`, `nico_weibull_log_glm_lccdf`, `nico_normal_log_scale_lpdf`, `nico_normal_affine_location_and_log_scale_lpdf`, `nico_normal_affine_recurrence_log_scale_joint_lpdf`, `nico_gp_exp_quad_cov_normal_marginal_lpdf`, `nico_gp_normal_marginal_lpdf` (with a choice of kernel), `nico_LC_MVP_MVOP_GHK_log_lik` (the fused GHK), `nico_binomial_counts_above_cuts_cumul_link_lpmf`, `nico_prop_hazards_log_lik_w_piecewise_baseline` | yes |
| Our own fused priors | `nico_induced_dirichlet_prior_of_ordered_cutpoints_lpdf` | yes |
| Our own fused multi-step building blocks | `nico_AR1_recursion`, `nico_stationary_noncentred_AR1_path`, `nico_affine_recurrence_at_positions`, `nico_last_value_of_affine_recurrence`, `nico_log_sum_exp_of_affine_predictor`, `nico_log_cumulative_sum_exp`, `nico_dot_prods_affine_log_cumul_sum_exp`, `nico_dot_prod_exp_by_col`, `nico_sum_of_exp_by_grp`, `nico_two_cmpt_first_order_exps_and_coeffs`, `nico_rows_mean_plus_effects_times_loadings_t`, `nico_gp_exp_quad_cov_cholesky`, `nico_truncated_normal_quantile_and_log_mass` | yes |


NicoSIMD also includes [SIMDe](https://github.com/simd-everywhere/simde), for NEON on ARM CPUs (see below).
Every SIMD local variable is declared aligned (`ALIGN32` for AVX2 and `ALIGN64` for AVX-512),
so that the AVX code is also safe on Windows.
Note that a model compiled without NicoSIMD's functions runs on the Stan::math functions, just more slowly.


Since every model is compiled on the computer it runs on,
the instruction set is chosen when the model is compiled, based on what the CPU supports
(i.e., there is no run-time dispatch: the compiled model contains one set of SIMD functions only).
More specifically, `NicoSIMD::fn_include_folder_Stan_user_header_and_build_arguments_of_NicoSIMD_for_this_CPU()`
reads the CPU's instruction sets
(from `/proc/cpuinfo` on Linux; otherwise, e.g., on Windows and macOS, from the macros which R's own C++ compiler
defines with `-march=native`, i.e., the flag each model is compiled with),
and chooses one of these four options:


| Option | CPUs (examples) | Vector width (doubles per instruction) | Compiler flags | What is compiled |
|---|---|---|---|---|
| **AVX-512** | AMD Zen 4 and Zen 5 (e.g., Ryzen 7000 and 9000, EPYC 9004 and 9005); Intel Xeon (server) CPUs since Skylake-SP; some 10th- and 11th-generation Intel laptop and desktop CPUs | 8 (512-bit `zmm` registers) | `-O3 -march=native -mtune=native -mfma -mavx2 -mavx512f -mavx512vl -mavx512dq` | the AVX-512 kernels (`__m512d`), natively |
| **AVX2** | practically every x86-64 (Intel and AMD) CPU of the last decade: Intel since Haswell, and AMD since Excavator, including every Ryzen, Threadripper and EPYC CPU | 4 (256-bit `ymm` registers) | `-O3 -march=native -mtune=native -mfma -mavx2` | the AVX2 kernels (`__m256d`), natively |
| **NEON (through SIMDe)** | every 64-bit ARM (AArch64) CPU: Apple Silicon (M1-M4) Macs, Qualcomm Snapdragon (e.g., the Snapdragon X CPUs of Windows on ARM laptops), AWS Graviton, NVIDIA Grace, Ampere Altra, and the Raspberry Pi 3, 4 and 5 (with a 64-bit operating system) | 2 (128-bit NEON registers, `float64x2_t`) | `-O3 -mcpu=native` | the AVX2 kernels, translated into NEON instructions by [SIMDe](https://github.com/simd-everywhere/simde) |
| **Stan::math** | any other CPU (e.g., an x86-64 CPU without AVX2, or a 32-bit ARM CPU) | Eigen's own (see below) | `-O3 -march=native -mtune=native` | no NicoSIMD functions: the model uses Stan's own math library and Eigen |


Some more detail on each option:

- **AVX-512** requires three of its extensions: AVX-512F (the foundation), AVX-512VL (the 512-bit instructions
also on 256-bit registers) and AVX-512DQ (e.g., the conversions between 64-bit integers and doubles, which the
`exp()` and `log()` kernels use). Note that Intel switched AVX-512 off in its 12th-generation (Alder Lake) and later
consumer CPUs, since their efficiency cores do not support it; it is expected to return in future Intel desktop
CPUs, through AVX10. Furthermore, Zen 4 CPUs run each 512-bit instruction as two 256-bit halves;
nevertheless, on our Zen 4 server, the AVX-512 versions were at least as fast as the AVX2 versions in almost every
case.
- **AVX2** always comes with FMA3 (fused multiply-add, i.e., `a * b + c` in one instruction, with one rounding),
which the polynomial approximations of the kernels (e.g., of `exp()`, `log()` and `Phi()`) use at every step.
- **NEON (through SIMDe):** [SIMDe](https://github.com/simd-everywhere/simde) ("SIMD Everywhere"; header-only,
MIT licence, included in NicoSIMD) implements each x86 intrinsic with the target CPU's own instructions.
With `SIMDE_ENABLE_NATIVE_ALIASES`, the kernels' own intrinsics (e.g., `_mm256_fmadd_pd`) and types (`__m256d`)
refer to SIMDe's versions, so that the AVX2 kernels compile unchanged on ARM CPUs;
since a NEON register holds two doubles (vs. four for AVX2), each 256-bit AVX2 instruction becomes two 128-bit
NEON instructions (e.g., `_mm256_fmadd_pd` becomes two `vfmaq_f64`).
This is close to hand-written NEON code for the arithmetic, although a few AVX2 instructions without a single NEON
equivalent (e.g., the gathers) take several NEON instructions.
Note that NicoSIMD does not use the scalable vector extensions (SVE / SVE2) of some ARM server CPUs.
- **Stan::math:** the model is compiled with Stan's own math library
(i.e., exactly as Stan compiles it), whose linear algebra uses [Eigen](https://eigen.tuxfamily.org);
Eigen itself vectorises its matrix and vector operations with whatever SIMD instructions the compiler enables
(e.g., SSE2, AVX or NEON), but the elementwise transcendental functions (e.g., `exp()`, `log()` and `Phi()`)
and the log densities are Stan's own scalar versions.


In every case, a compiled model reports the vector width of its NicoSIMD functions through `bmvp_simd_lanes()`
(declared in Stan as `real bmvp_simd_lanes();`;
i.e., 8 for AVX-512, and 4 for AVX2 and for NEON through SIMDe, since SIMDe keeps the AVX2 kernels' width),
so that one can check which version is being used.


To check which of these a CPU supports:
on Linux, `grep -o -w -E 'avx2|avx512f|asimd' /proc/cpuinfo | sort -u`
(where `asimd` means NEON, on ARM CPUs);
on Windows, a tool such as [CPU-Z](https://www.cpuid.com/softwares/cpu-z.html);
on an Intel Mac, `sysctl -a | grep machdep.cpu`
(every Apple Silicon Mac supports NEON, and none supports AVX).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## How to cite NicoStan
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan can be cited as follows
(the same entry as in its [`CITATION.cff`](CITATION.cff)):


Cerullo, E. (2026). NicoStan: Adaptive Hamiltonian Monte Carlo for Stan Models.
R package version 0.1.9000. https://github.com/CerulloE1996/NicoStan


```bibtex
@Manual{Cerullo2026NicoStan,
  title = {NicoStan: Adaptive Hamiltonian Monte Carlo for Stan Models},
  author = {Enzo Cerullo},
  year = {2026},
  note = {R package version 0.1.9000},
  url = {https://github.com/CerulloE1996/NicoStan},
}
```

NicoSIMD (the SIMD functions) is installed with NicoStan; its `nico_` functions are cited through NicoStan.
Please also cite the methodological references relevant to the options used in the analysis
(see [References](#references)).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## How to cite BayesMVP
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


The BayesMVP extension (i.e., the specialised MVP / MVOP models) can also be cited:


Cerullo, E. (2026). BayesMVP: Specialised Multivariate Probit Models Using NicoStan.
R package version 0.1.9000. https://github.com/CerulloE1996/BayesMVP

```bibtex
@Manual{Cerullo2026BayesMVP,
  title = {BayesMVP: Specialised Multivariate Probit Models Using NicoStan},
  author = {Enzo Cerullo},
  year = {2026},
  note = {R package version 0.1.9000},
  url = {https://github.com/CerulloE1996/BayesMVP},
}
```

The cache-aware chunking of BayesMVP's models is described in
"Cache-aware chunking dramatically improves parallel scaling for HMC: Application to multivariate probit model"
(in preparation).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Use of AI
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


All of the research behind NicoStan is my own work. I began using AI (i.e., large language models, LLMs) in September 2024; before then, I wrote everything by hand, including BayesMVP (NicoStan was originally part of the BayesMVP R package, and was only recently split into 3 R packages: NicoStan, BayesMVP and NicoSIMD).

Hence, the first version of chunking (with manual gradients) was written entirely by hand in C++, and the AI models were used (and are currently being used - this is an ongoing project) to accelerate the process of applying the same technique to Stan's C++ maths library (Stan Math).

As of 18th December 2026, the following LLMs have been used (in parallel) in developing NicoStan:

* Claude Opus 5.5 (Anthropic)
* Gemini Neon 4.0 (Google)
* GPT-6.3 Astra (OpenAI)

I also used the following models, but to a lesser extent than the above:

* Claude Fable 5.1 (Anthropic)
* Claude Fable 5.2 (Anthropic)
* Gemini Carbon 4.0 (Google)

These models were used as coding agents (e.g., Claude Code), for the following tasks:

* Translating Stan Math's C++ function files (distributions, functions, etc.) into chunked form, following my hand-written BayesMVP C++ as the reference, under fixed rules (i.e., hooks) which are enforced automatically before every edit and every run (e.g., no containers made during sampling, all containers chunk_size or greater must be made once before sampling in the persistent workspace, no model-specific code, no silent fallback to unchunked code, etc);
* Reviewing every change line by line, with a second and also third independent model checking each change before it is used (e.g. if GPT-6.3 implements something, then both Claude Opus 5.5 and Gemini Neon 4.0 must independently QC it - and for particularly tricky parts, I have 2 of those 3 models code them in parallel, independently, and then have the 3rd model QC both and pick the best implementation and/or merge them and/or correct them, etc).
* Compiling, checking the log-density values and gradients of every chunked function against unmodified (i.e., unchunked) Stan, and benchmarking it at several N (from data which fits in the L2 or L3 cache, up to data which only fits in RAM) on two CPUs (a 96-core workstation and an 8-core laptop), then fixing any function which is slower than Stan;
* Writing test models, build scripts and documentation, and making tables and figures of results from measured outputs.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## References
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


1. Beskos, A., Pinski, F. J., Sanz-Serna, J. M. and Stuart, A. M. (2011). [Hybrid Monte Carlo on Hilbert spaces](https://doi.org/10.1016/j.spa.2011.06.003). Stochastic Processes and Their Applications, 121(10), 2201-2230.

2. Beskos, A., Kalogeropoulos, K. and Pazos, E. (2013). [Advanced MCMC methods for sampling on diffusion pathspace](https://doi.org/10.1016/j.spa.2012.12.001). Stochastic Processes and Their Applications, 123(4), 1415-1453.

3. Beskos, A., Dureau, J. and Kalogeropoulos, K. (2015). [Bayesian inference for partially observed stochastic differential equations driven by fractional Brownian motion](https://doi.org/10.1093/biomet/asv051). Biometrika, 102(4), 809-827.

4. Alenlöv, J., Doucet, A. and Lindsten, F. (2021). [Pseudo-Marginal Hamiltonian Monte Carlo](https://jmlr.org/papers/v22/19-486.html). Journal of Machine Learning Research, 22(141), 1-45.

5. Hoffman, M. D., Radul, A. and Sountsov, P. (2021). [An Adaptive-MCMC Scheme for Setting Trajectory Lengths in Hamiltonian Monte Carlo](https://proceedings.mlr.press/v130/hoffman21a.html). Proceedings of Machine Learning Research, 130, 3907-3915.

6. Sountsov, P. and Hoffman, M. D. (2022). [Focusing on Difficult Directions for Learning HMC Trajectory Lengths](https://arxiv.org/abs/2110.11576v3). arXiv:2110.11576, version 3.

7. Pinski, F. J. (2021). [A Novel Hybrid Monte Carlo Algorithm for Sampling Path Space](https://doi.org/10.3390/e23050499). Entropy, 23(5), 499.

8. Riou-Durand, L., Sountsov, P., Vogrinc, J., Margossian, C. and Power, S. (2023). [Adaptive Tuning for Metropolis Adjusted Langevin Trajectories](https://proceedings.mlr.press/v206/riou-durand23a.html). Proceedings of Machine Learning Research, 206, 8102-8116.

9. Cerullo, E., Jones, H. E., Carter, O., Quinn, T. J., Cooper, N. J. and Sutton, A. J. (2022). [Meta-analysis of dichotomous and ordinal tests with an imperfect gold standard](https://doi.org/10.1002/jrsm.1567). Research Synthesis Methods, 13(5), 595-611.

10. Cerullo, E., Pinkney, S., Sutton, A. J., Lucas, T., Cooper, N. J. and Jones, H. E. (2025). [Latent class multivariate probit and latent trait models for evaluating test accuracy without a gold standard: A simulation study](https://arxiv.org/abs/2509.18489). arXiv:2509.18489.

11. Cerullo, E., Linde, K., Jones, H. E., Derezea, E., Lucas, T., Cooper, N. J. and Sutton, A. J. (2025). [Ordinal regression for meta-analysis of test accuracy: a flexible approach for utilizing all threshold data](https://arxiv.org/abs/2505.23393). arXiv:2505.23393, version 3, 2 December 2025.

12. Hoffman, M. D. and Gelman, A. (2014). [The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo](https://www.jmlr.org/papers/v15/hoffman14a.html). Journal of Machine Learning Research, 15(47), 1593-1623.

13. Margossian, C. C., Hoffman, M. D., Sountsov, P., Riou-Durand, L., Vehtari, A. and Gelman, A. (2024). [Nested R-hat: Assessing the convergence of Markov chain Monte Carlo when running many short chains](https://arxiv.org/abs/2110.13017v6). Bayesian Analysis; arXiv:2110.13017, version 6.

14. Roualdes, E. A., Ward, B., Carpenter, B., Seyboldt, A. and Axen, S. D. (2023). [BridgeStan: Efficient in-memory access to the methods of a Stan model](https://doi.org/10.21105/joss.05236). Journal of Open Source Software, 8(87), 5236.

15. Qu, Y., Tan, M. and Kutner, M. H. (1996). [Random effects models in latent class analysis for evaluating accuracy of diagnostic tests](https://doi.org/10.2307/2533043). Biometrics, 52(3), 797-810.

16. Xu, H. and Craig, B. A. (2009). [A probit latent class model with general correlation structures for evaluating accuracy of diagnostic tests](https://doi.org/10.1111/j.1541-0420.2008.01194.x). Biometrics, 65(4), 1145-1155.

17. Xu, H., Black, M. A. and Craig, B. A. (2013). [Evaluating accuracy of diagnostic tests with intermediate results in the absence of a gold standard](https://doi.org/10.1002/sim.5695). Statistics in Medicine, 32(15), 2571-2584.

18. Uebersax, J. S. (1999). [Probit latent class analysis with dichotomous or ordered category measures: Conditional independence/dependence models](https://doi.org/10.1177/01466219922031400). Applied Psychological Measurement, 23(4), 283-297.

19. Cotter, S. L., Roberts, G. O., Stuart, A. M. and White, D. (2013). [MCMC methods for functions: Modifying old algorithms to make them faster](https://doi.org/10.1214/13-STS421). Statistical Science, 28(3), 424-446; [arXiv:1202.0709](https://arxiv.org/abs/1202.0709).

20. Talhouk, A., Doucet, A. and Murphy, K. (2012). [Efficient Bayesian inference for multivariate probit models with sparse inverse correlation matrices](https://doi.org/10.1080/10618600.2012.679239). Journal of Computational and Graphical Statistics, 21(3), 739-757.

21. Johnston, C. K., Waterhouse, T., Wiens, M., Mondick, J., French, J. and Gillespie, W. R. (2024). [Bayesian estimation in NONMEM](https://doi.org/10.1002/psp4.13088). CPT: Pharmacometrics & Systems Pharmacology, 13, 192-207.

22. Kingma, D. P. and Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). International Conference on Learning Representations (ICLR); arXiv:1412.6980.

23. Pinkney, S. (2024). [A Short Note on a Flexible Cholesky Parameterization of Correlation Matrices](https://arxiv.org/abs/2405.07286). arXiv:2405.07286.

24. Kastner, G. and Frühwirth-Schnatter, S. (2014). [Ancillarity-sufficiency interweaving strategy (ASIS) for boosting MCMC estimation of stochastic volatility models](https://doi.org/10.1016/j.csda.2013.01.002). Computational Statistics & Data Analysis, 76, 408-423.


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## Package citation and development
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


NicoStan has one author, who is also its only contributor (see [How to cite NicoStan](#how-to-cite-nicostan)),
and is licensed under GPL-3 (see [LICENSE](LICENSE)).
Package citation metadata is provided in [CITATION.cff](CITATION.cff),
and the references above are available as a [BibTeX file](docs/references.bib).


<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
## The NicoStan logo
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


The NicoStan logo is a portrait of the aforementioned cat, who is called Nico.
It was specially designed, from a photo of Nico, by [Lucy & Lola](https://lucyandlolashop.com),
a small pet portrait and embroidery business based in Cambridge (UK); many thanks to Lucy & Lola for making it.
