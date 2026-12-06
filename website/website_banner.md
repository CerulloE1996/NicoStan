## ----
## Website banner text. The lines above the --- line are the big title; the lines below it are the
## paragraph under the title. Each line here is one line on the website. Lines starting with ## are ignored.
## A line starting with "- " is a bullet point; a line starting with two spaces continues the bullet above it.
## ----
## The "description:" line is the one-line package description, used for the GitHub "About" box and the
## website's search-engine description.
## ----
description: Efficient MCMC for Stan models, with between-chain adaptation, diffusion-pathspace HMC and an aggressively optimised Stan maths library
## ----
NicoStan:
Efficient MCMC
for Stan models,
with between-chain
adaptation,
diffusion-pathspace HMC,
and an aggressively optimised
Stan maths C++ library
---
## ---------------------------------------------------------------------------------
- NicoStan is an R package that works for statistical models programmed in the
  probabilistic programming language Stan.
## ---------------------------------------------------------------------------------
- **Hybrid diffusion-pathspace HMC:** for models with high-dimensional Gaussian-like latent variables/nuisance
  parameters, NicoStan's algorithm uses standard HMC for the main model parameters,
  and diffusion-pathspace HMC for the nuisance parameters.
## ---------------------------------------------------------------------------------
- Many statistical models require nuisance parameters, such as:
  binary/ordinal multivariate probit models
  (e.g., for econometrics and diagnostic test accuracy with imperfect gold standards),
  stochastic volatility (e.g., for quantitative finance, econometrics, medicine),
  and other nonlinear state-space and latent-variable models used in AI and machine learning
  (e.g., Bayesian/probabilistic machine learning and uncertainty quantification).
- Many of these models have long serial dependencies (e.g., one latent state per time point, each depending on
  the previous one) and need double precision, so they run poorly on GPUs (and GPUs with fast double precision, 
  i.e. data-centre-class GPUs, are very expensive); NicoStan instead makes them fast on ordinary CPUs.
## ---------------------------------------------------------------------------------
- NicoStan also uses between-chain adaptation to achieve more efficient burnin/warmup,
  as well as recent burnin algorithms (e.g., ChEES-R-HMC, SNAPER-HMC, ESJD-R, 
  and our proposed blended criterions). Together, these state-of-the-art burnin algorithms
   also make sampling much more efficient (in terms of ESS/gradient).
## ---------------------------------------------------------------------------------
- **NicoSIMD:** The NicoSIMD extension package to NicoStan includes fused functions with partially manual gradients,
  all of which are chunked, as well as hard-coded/manual SIMD maths functions, 
  for AVX-512 and AVX2 on Intel / AMD x86 architecture CPUs, 
  and also for NEON (via SIMDe) on ARM architecture CPUs (e.g., Apple CPUs).
## ---------------------------------------------------------------------------------
- **Auto-chunking, with an aggressively optimised Stan maths library:** NicoStan comes with its own version of the
  Stan maths C++ library, with both its core (autodiff) engine and its 500+ functions rewritten, so that the log density
  and its gradient are evaluated chunk by chunk (with the number of chunks set by the CPU's L2 and L3 caches), on the
  unchanged Stan model; the speed-ups over the standard (non-chunked) Stan model grow with N, and, in a full fit, they
  multiply with the sampler's own gains: at large N, NicoStan is up to 100-fold faster than Stan (NUTS) with Stan's
  own maths functions (i.e., without NicoSIMD), and up to 250-fold faster with NicoSIMD's fused functions, in sampling
  time per effective sample (see [Benchmarks](https://cerulloe1996.github.io/NicoStan/benchmarks.html#benchmarks) and
  [Auto-chunking](https://cerulloe1996.github.io/NicoStan/chunking.html#auto-chunking)).
## ---------------------------------------------------------------------------------
- NicoStan also offers rapid parallel estimation of posterior summaries,
  and only monitors/stores the trace for the main model parameters (by default),
  which - especially for large N - can greatly improve efficiency (time to min(ESS)),
  as well as lead to dramatic reductions in hard drive storage space.
## ---------------------------------------------------------------------------------
