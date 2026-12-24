<!-- ------------------------------------------------------------------------------------------------------------------------------- -->
# NicoStan <img src="docs/assets/NicoStan_logo_720.png" align="right" height="140" alt="NicoStan logo" />
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->

[What is NicoStan?](#what-is-nicostan) ·
[Why chunking: the CPU caches](#why-chunking-the-cpu-caches) ·
[How is NicoStan different to Stan?](#how-is-nicostan-different-to-stan) ·
[Installation](#installation) ·
[Compatibility across devices](#compatibility-across-devices) ·
[A first example](#a-first-example) ·
[Use of AI](#use-of-ai)


The rest of the documentation is on the website:

- [Examples](https://cerulloe1996.github.io/NicoStan/examples.html)
- [BayesMVP: multivariate probit models](https://cerulloe1996.github.io/NicoStan/bayesmvp.html)
- [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html)
- [The sampler: diffusion-pathspace HMC and the burnin algorithms](https://cerulloe1996.github.io/NicoStan/sampler.html)
- [Auto-chunking, nico_reduce_sum and nico_map_rect](https://cerulloe1996.github.io/NicoStan/chunking.html)
- [NicoSIMD: the AVX2, AVX-512 and NEON functions](https://cerulloe1996.github.io/NicoStan/nicosimd.html)
- [How to cite, and references](https://cerulloe1996.github.io/NicoStan/references.html)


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
[NicoSIMD](https://cerulloe1996.github.io/NicoStan/nicosimd.html#nicosimd-the-simd-functions-on-every-device), which holds every AVX2 / AVX-512 function
and is installed with NicoStan;
and [BayesMVP](https://github.com/CerulloE1996/BayesMVP), which is now an extension to NicoStan,
rather than a standalone R package.


The [BayesMVP R package extension](https://github.com/CerulloE1996/BayesMVP) to NicoStan adds highly optimised,
specialised implementations of these models, with manually implemented gradients
(see the [BayesMVP](https://cerulloe1996.github.io/NicoStan/bayesmvp.html#bayesmvp-multivariate-probit-models) section below).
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
(see [Auto-chunking](https://cerulloe1996.github.io/NicoStan/chunking.html#auto-chunking)).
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
See [nico_reduce_sum and nico_map_rect](https://cerulloe1996.github.io/NicoStan/chunking.html#nico_reduce_sum-and-nico_map_rect) for more information.
<!-- ----------------------------------------------------------------------------------------- -->
- **Hybrid diffusion-pathspace HMC** for models with suitable Gaussian latent/nuisance blocks,
based on [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003),
and [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001).
See [Models with nuisance parameters](https://cerulloe1996.github.io/NicoStan/sampler.html#models-with-nuisance-parameters-and-diffusion-pathspace-hmc).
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
See [Efficient burnin algorithms](https://cerulloe1996.github.io/NicoStan/sampler.html#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc) and
[Blended trajectory-length criteria](https://cerulloe1996.github.io/NicoStan/sampler.html#blended-trajectory-length-criteria-geometric-means-of-esjd-chees-r-and-snaper)
for more information.
<!-- ----------------------------------------------------------------------------------------- -->
- **Custom AVX2 and AVX-512 maths functions**, supplied by
[NicoSIMD](https://cerulloe1996.github.io/NicoStan/nicosimd.html#nicosimd-the-simd-functions-on-every-device) (installed with NicoStan),
and available to general Stan models
(on 64-bit ARM CPUs, through [SIMDe](https://github.com/simd-everywhere/simde));
however, note that the `.stan` model file needs to be re-written to declare the custom functions
(e.g. `vector nico_Phi(vector x);`, with no body), and to replace standard Stan math functions (e.g. `Phi()`)
with their nico_ counterparts (e.g. `nico_Phi()`),
with NicoSIMD's C++ `.hpp` header file supplied when compiling (via `Stan_cpp_user_header`).
See [Custom AVX2 and AVX-512 functions](https://cerulloe1996.github.io/NicoStan/nicosimd.html#custom-avx2-and-avx-512-functions).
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
[Auto-chunking](https://cerulloe1996.github.io/NicoStan/chunking.html#auto-chunking) for the full explanation and measured scaling results on both CPUs.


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
See [Efficient burnin algorithms](https://cerulloe1996.github.io/NicoStan/sampler.html#efficient-burnin-algorithms-chees-r-hmc-and-snaper-hmc) for more details on NicoStan's burnin algorithms.


This difference in burnin adaptation algorithm makes NicoStan more efficient than Stan for most models
(see the [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html#benchmarks) section below).

In our testing, NicoStan also performs well with a very short burnin
(i.e., 100-125 iterations with 4 chains; we are currently testing shorter burnins).

Furthermore, since NicoStan uses between-chain adaptation
(as opposed to within-chain adaptation, like Stan's NUTS-HMC algorithm),
all chains finish the sampling phase at approximately the same time.
This avoids the common issue of "stuck chains",
which is often seen with complex models when using Stan directly
(e.g., via [cmdstanr](https://mc-stan.org/cmdstanr/) or [rstan](https://mc-stan.org/rstan/)).


Furthermore, for models with high-dimensional nuisance parameters
(see [Models with nuisance parameters](https://cerulloe1996.github.io/NicoStan/sampler.html#models-with-nuisance-parameters-and-diffusion-pathspace-hmc) for examples of such models),
NicoStan offers a hybrid diffusion-pathspace HMC sampling algorithm
(based on [Beskos et al., 2011](https://doi.org/10.1016/j.spa.2011.06.003)
and [Beskos et al., 2013](https://doi.org/10.1016/j.spa.2012.12.001)),
which can greatly increase efficiency, especially for large N.

Furthermore, NicoStan comes with its own version of the Stan maths library, in which both its core (autodiff) engine
and its functions are rewritten, so that the log density and its gradient are evaluated chunk by chunk, with the
number of chunks set by the CPU's L2 and L3 caches
(see [Why chunking: the CPU caches](#why-chunking-the-cpu-caches) and [Auto-chunking](https://cerulloe1996.github.io/NicoStan/chunking.html#auto-chunking));
this needs no change to the `.stan` file, and, together with NicoStan's sampler, it makes NicoStan up to 100-fold
faster than Stan at large N, even without NicoSIMD's functions (see [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html#benchmarks)).

Furthermore, as we mentioned above (see [What is NicoStan?](#what-is-nicostan)), unlike Stan,
NicoStan allows a dense HMC mass matrix ($\mathbf{M}$) to be set for the main model parameters
(`metric_shape_main = "dense"`),
combined with a diagonal $\mathbf{M}$ for the high-dimensional nuisance parameters (`metric_shape_nuisance = "diag"`).


Note that NicoStan can also fit any Stan model (i.e., any `.stan` model file);
the gains of diffusion-pathspace HMC are for models with high-dimensional nuisance parameters, whereas the gains of
chunking apply to any model whose computation grows with N - e.g., even without NicoSIMD, NicoStan is around 10-fold
faster than Stan at large N for the robust Student-t regression and the Weibull survival models, neither of which has
a nuisance block (see [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html#benchmarks)).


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
(see [NicoSIMD: the SIMD functions on every device](https://cerulloe1996.github.io/NicoStan/nicosimd.html#nicosimd-the-simd-functions-on-every-device)).
- **[BayesMVP](https://github.com/CerulloE1996/BayesMVP)** (the built-in, manual-gradient models; see
[BayesMVP: multivariate probit models](https://cerulloe1996.github.io/NicoStan/bayesmvp.html#bayesmvp-multivariate-probit-models)): uses the AVX-512 or AVX2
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
(see [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html#benchmarks)).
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
(see [Auto-chunking](https://cerulloe1996.github.io/NicoStan/chunking.html#auto-chunking)).
More examples (several nuisance blocks, the multivariate ordered probit model with NicoSIMD's fused GHK function,
and the network meta-analysis of test accuracy), and the example models, are in [Examples](https://cerulloe1996.github.io/NicoStan/examples.html#examples).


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
- running a long fit in several pieces on a cluster with a short time limit.


For example (the call of [Example 1](https://cerulloe1996.github.io/NicoStan/examples.html#example-1-a-logistic-regression-with-random-intercepts-ie-one-nuisance-block),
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
## The NicoStan logo
<!-- ------------------------------------------------------------------------------------------------------------------------------- -->


The NicoStan logo is a portrait of the aforementioned cat, who is called Nico.
It was specially designed, from a photo of Nico, by [Lucy & Lola](https://lucyandlolashop.com),
a small pet portrait and embroidery business based in Cambridge (UK); many thanks to Lucy & Lola for making it.
