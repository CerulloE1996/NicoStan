# include paths
BS_ROOT ?= .

# user config
-include $(BS_ROOT)/make/local

SRC ?= $(BS_ROOT)/src/
STAN ?= $(BS_ROOT)/stan/
STANC ?= $(BS_ROOT)/bin/stanc$(EXE)
MATH ?= $(STAN)lib/stan_math/
RAPIDJSON ?= $(STAN)lib/rapidjson_1.1.0/

# required C++ includes
INC_FIRST ?= -I $(STAN)src -I $(RAPIDJSON)

# makefiles needed for math library
include $(MATH)make/compiler_flags
include $(MATH)make/libraries

# Set -fPIC globally since we're always building a shared library
override CXXFLAGS += -fPIC -fvisibility=hidden -fvisibility-inlines-hidden
override CXXFLAGS_SUNDIALS += -fPIC
override CPPFLAGS += -DBRIDGESTAN_EXPORT

# set flags for stanc compiler (math calls MIGHT? set STAN_OPENCL)
ifdef STAN_OPENCL
	override STANCFLAGS += --use-opencl
	STAN_FLAG_OPENCL=_opencl
else
	STAN_FLAG_OPENCL=
endif
ifdef STAN_THREADS
	STAN_FLAG_THREADS=_threads
else
	STAN_FLAG_THREADS=
endif
ifdef BRIDGESTAN_AD_HESSIAN
	override CPPFLAGS += -DSTAN_MODEL_FVAR_VAR -DBRIDGESTAN_AD_HESSIAN
	STAN_FLAG_HESS=_adhessian
else
	STAN_FLAG_HESS=
endif
ifdef NICOSTAN_AUTO_CHUNKING
	STAN_FLAG_AUTO_CHUNKING=_auto_chunking
else
	STAN_FLAG_AUTO_CHUNKING=
endif
STAN_FLAGS=$(STAN_FLAG_THREADS)$(STAN_FLAG_OPENCL)$(STAN_FLAG_HESS)$(STAN_FLAG_AUTO_CHUNKING)

BRIDGE_DEPS = $(SRC)bridgestan.cpp $(SRC)bridgestan.h $(SRC)model_rng.cpp $(SRC)model_rng.hpp $(SRC)bridgestanR.cpp $(SRC)bridgestanR.h $(SRC)callback_stream.hpp
BRIDGE_O = $(patsubst %.cpp,%$(STAN_FLAGS).o,$(SRC)bridgestan.cpp)
## (NicoStan: the bridge object, built once per engine id and given to every model's link line, builds every closing's
##  kernel; each model's object only declares them (NICOSTAN_CLOSING_KERNEL_BUILT_ONCE, kernels_on_numbers_part_c.hpp))
$(BRIDGE_O) : override CPPFLAGS += -DNICOSTAN_THE_BRIDGE_OBJECT_BUILDS_EVERY_CLOSING_KERNEL

## (NicoStan: one writer per bridge object via flock on $@.lock; re-test freshness under the lock against BRIDGE_DEPS and .d,
##  compile to a per-process file and move .d then .o onto the target atomically, removing per-process files on failure)
$(BRIDGE_O) : $(BRIDGE_DEPS) $(if $(filter -MMD,$(CPPFLAGS) $(CXXFLAGS)),$(if $(wildcard $(BRIDGE_O:.o=.d)),,nicostan_missing_bridge_depfile))
	@echo ''
	@echo '--- Compiling Stan bridge C++ code ---'
	@mkdir -p $(dir $@)
	exec 9>>"$@.lock" && flock 9 && tmp_o="$(@:.o=)_of_process_$$$$.o" && tmp_d="$(@:.o=)_of_process_$$$$.d" && dep="$(@:.o=.d)" && trap 'rm -f "$$tmp_o" "$$tmp_d"' EXIT && trap 'rm -f "$$tmp_o" "$$tmp_d"; exit 130' INT && trap 'rm -f "$$tmp_o" "$$tmp_d"; exit 143' TERM && trap 'rm -f "$$tmp_o" "$$tmp_d"; exit 129' HUP && { need=0; if [ ! -s "$@" ] $(if $(filter -MMD,$(CPPFLAGS) $(CXXFLAGS)),|| [ ! -s "$$dep" ]); then need=1; else for p in $(BRIDGE_DEPS); do if [ ! -e "$$p" ] || [ "$$p" -nt "$@" ]; then need=1; break; fi; done; if [ "$$need" -eq 0 ] && [ -f "$$dep" ]; then awk -v tgt="$@" '{ sub(/\r$$/, ""); cont = sub(/\\$$/, ""); buf = (buf == "" ? $$0 : buf " " $$0); if (cont) next; if (buf ~ /^[ \t]*($$|#)/) { buf = ""; next } if (!match(buf, /:([ \t]|$$)/)) exit 1; lhs = substr(buf, 1, RSTART - 1); gsub(/^[ \t]+|[ \t]+$$/, "", lhs); sub(/^\.\//, "", lhs); sub(/^\.\//, "", tgt); if (lhs != tgt) exit 1; rest = substr(buf, RSTART + 1); n = split(rest, a, /[ \t]+/); for (i = 1; i <= n; i++) if (a[i] != "") print a[i]; exit 0 }' "$$dep" | { seen=0; while IFS= read -r p; do seen=1; if [ ! -e "$$p" ] || [ "$$p" -nt "$@" ]; then exit 1; fi; done; [ "$$seen" -eq 1 ]; } || need=1; fi; fi; [ "$$need" -eq 0 ] && exit 0; rc=0; $(COMPILE.cpp) $(if $(filter -MMD,$(CPPFLAGS) $(CXXFLAGS)),-MT $@ -MF $(@:.o=)_of_process_$$$$.d) -o $(@:.o=)_of_process_$$$$.o $(LDLIBS) $< && $(if $(filter -MMD,$(CPPFLAGS) $(CXXFLAGS)),mv -f $(@:.o=)_of_process_$$$$.d $(@:.o=.d) &&) mv -f $(@:.o=)_of_process_$$$$.o $@ || rc=$$?; rm -f "$$tmp_o" "$$tmp_d"; exit $$rc; }
-include $(BRIDGE_O:.o=.d)
.PHONY: nicostan_missing_bridge_depfile
nicostan_missing_bridge_depfile: ;


ifneq ($(findstring allow-undefined,$(STANCFLAGS)),)
USER_HEADER ?= $(dir $(MAKECMDGOALS))user_header.hpp
USER_INCLUDE = -include $(USER_HEADER)
# Give a better error message if the USER_HEADER is not found
$(USER_HEADER):
	@echo 'ERROR: Missing user header.'
	@echo 'Because --allow-undefined is set, we need a C++ header file to include.'
	@echo 'We tried to find the user header at:'
	@echo '  $(USER_HEADER)'
	@echo ''
	@echo 'You can also set the USER_HEADER variable to the path of your C++ file.'
	@exit 1
endif

# generate .hpp file from .stan file using stanc
%.hpp : %.stan $(STANC)
	@echo ''
	@echo '--- Translating Stan model to C++ code ---'
	$(STANC) $(STANCFLAGS) --o=$(subst  \,/,$@) $(subst  \,/,$<)

%.o : %.hpp $(USER_HEADER)
	@echo ''
	@echo '--- Compiling C++ code ---'
	$(COMPILE.cpp) $(USER_INCLUDE) -x c++ -o $(subst  \,/,$*).o $(subst \,/,$<)

%_model.so : %.o $(BRIDGE_O) $(SUNDIALS_TARGETS) $(MPI_TARGETS) $(TBB_TARGETS)
	@echo ''
	@echo '--- Linking C++ code ---'
	$(LINK.cpp) -shared -lm -o $(patsubst %.o, %_model.so, $(subst \,/,$<)) $(subst \,/,$*.o) $(BRIDGE_O) $(LDLIBS) $(SUNDIALS_TARGETS) $(MPI_TARGETS) $(TBB_TARGETS)

.PHONY: docs
docs:
	$(MAKE) -C docs/ html

# build all test models at once
ALL_TEST_MODEL_NAMES = $(patsubst $(BS_ROOT)/test_models/%/, %, $(sort $(dir $(wildcard $(BS_ROOT)/test_models/*/))))
# these are for compilation testing in the interfaces
SKIPPED_TEST_MODEL_NAMES = syntax_error external
TEST_MODEL_NAMES := $(filter-out $(SKIPPED_TEST_MODEL_NAMES), $(ALL_TEST_MODEL_NAMES))
TEST_MODEL_LIBS = $(join $(addprefix $(BS_ROOT)/test_models/, $(TEST_MODEL_NAMES)), $(addsuffix _model.so, $(addprefix /, $(TEST_MODEL_NAMES))))

.PHONY: test_models
test_models: $(TEST_MODEL_LIBS)

.PHONY: clean
clean:
	$(RM) $(SRC)/*.o
	$(RM) test_models/**/*.so
	$(RM) $(join $(addprefix $(BS_ROOT)/test_models/, $(TEST_MODEL_NAMES)), $(addsuffix .hpp, $(addprefix /, $(TEST_MODEL_NAMES))))
	$(RM) bin/stanc$(EXE)

.PHONY: stan-update stan-update-version
stan-update:
	git submodule update --init --recursive

stan-update-remote:
	git submodule update --remote --init --recursive

# print compilation command line config
.PHONY: compile_info
compile_info:
	@echo '$(LINK.cpp) $(BRIDGE_O) $(LDLIBS) $(SUNDIALS_TARGETS) $(MPI_TARGETS) $(TBB_TARGETS)'

# set to false if you want to fail on formatting errors
# e.g., in continuous integration
BS_FORMAT_IGNOREABLE ?= true

.PHONY: format
format:
	clang-format -i src/*.cpp src/*.hpp src/*.h || $(BS_FORMAT_IGNOREABLE)
	isort python || $(BS_FORMAT_IGNOREABLE)
	black python || $(BS_FORMAT_IGNOREABLE)
	julia --project=julia -e 'using JuliaFormatter; format("julia/")' || $(BS_FORMAT_IGNOREABLE)
#    R seems to have no good formatter that doesn't choke on doc comments
#    Rscript -e 'formatR::tidy_dir("R/", recursive=TRUE)' || $(BS_FORMAT_IGNOREABLE)

# print value of makefile variable (e.g., make print-TBB_TARGETS)
.PHONY: print-%
print-%  : ; @echo $* = $($*) ;

# handles downloading of stanc
STANC_DL_RETRY = 5
STANC_DL_DELAY = 10
STANC3_TEST_BIN_URL ?=
STANC3_VERSION ?= v2.36.0

ifeq ($(OS),Windows_NT)
 OS_TAG := windows
else ifeq ($(OS),Darwin)
 OS_TAG := mac
else ifeq ($(OS),Linux)
 OS_TAG := linux
 ifeq ($(shell uname -m),mips64)
  ARCH_TAG := -mips64el
 else ifeq ($(shell uname -m),ppc64le)
  ARCH_TAG := -ppc64el
 else ifeq ($(shell uname -m),s390x)
  ARCH_TAG := -s390x
 else ifeq ($(shell uname -m),aarch64)
  ARCH_TAG := -arm64
 else ifeq ($(shell uname -m),armv7l)
  ifeq ($(shell readelf -A /usr/bin/file | grep Tag_ABI_VFP_args),)
    ARCH_TAG := -armel
  else
    ARCH_TAG := -armhf
  endif
 endif
endif

ifeq ($(OS_TAG),windows)
$(STANC):
	@mkdir -p $(dir $@)
	$(shell echo "curl -L https://github.com/stan-dev/stanc3/releases/download/$(STANC3_VERSION)/$(OS_TAG)-stanc -o $(STANC) --retry $(STANC_DL_RETRY) --retry-delay $(STANC_DL_DELAY)")
else
$(STANC):
	@mkdir -p $(dir $@)
	curl -L https://github.com/stan-dev/stanc3/releases/download/$(STANC3_VERSION)/$(OS_TAG)$(ARCH_TAG)-stanc -o $(STANC) --retry $(STANC_DL_RETRY) --retry-delay $(STANC_DL_DELAY)
	chmod +x $(STANC)
endif

##
# This is only run if the `include` statements earlier fail to find a file.
# We assume that means the submodule is missing
##
$(MATH)make/% :
	@echo 'ERROR: Missing Stan submodules.'
	@echo 'We tried to find the Stan Math submodule at:'
	@echo '  $(MATH)'
	@echo ''
	@echo 'The most likely source of the problem is BridgeStan was cloned without'
	@echo 'the --recursive flag.  To fix this, run the following command:'
	@echo '  git submodule update --init --recursive'
	@echo ''
	@echo 'And try building again'
	@exit 1
