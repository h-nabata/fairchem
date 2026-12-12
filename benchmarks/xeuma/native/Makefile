PYTHON ?= python3
ICPX ?= icpx
BUILD ?= build
FLAGS := -std=c++20 -O3 -fno-fast-math -ffp-contract=off

.PHONY: check aot
check: $(BUILD)/oracle
	PYTHONPATH="$(abspath ../../../src):$$PYTHONPATH" $(PYTHON) check_oracle.py $<

aot: $(BUILD)/wigner-bmg

$(BUILD)/oracle: wigner.cpp | $(BUILD)
	$(CXX) $(FLAGS) -Wall -Wextra -pedantic $< -o $@

$(BUILD)/wigner-bmg: wigner.cpp | $(BUILD)
	$(ICPX) $(FLAGS) -DXEUMA_ESIMD -fsycl -fsycl-targets=spir64_gen \
	  -Xsycl-target-backend=spir64_gen "-device bmg-g31" $< -o $@

$(BUILD):
	mkdir -p $@
