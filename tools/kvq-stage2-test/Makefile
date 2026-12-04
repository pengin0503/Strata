# Standalone host tests for kvq Stage 2.  System C++ compiler only: no engine
# build, no HIP, no GPU, no model pack.  OpenMP is not needed.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -I../../engine/src/inkling2
BUILD    := build
BIN      := $(BUILD)/kvq-stage2-test

all: $(BIN)

$(BIN): test_two_tier.cpp ../../engine/src/inkling2/ink_kvq_codec.h ../../engine/src/inkling2/ink_kvq_two_tier.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_two_tier.cpp -o $(BIN)

# Re-run the Stage 0 tool's recorded self-test against the shared engine codec
# header.  The tool builds the same header, so this is the cross-binary
# equivalence check: the numbers must match selftest-output.txt exactly.
tool-equivalence:
	$(MAKE) -C ../kvq-codec-eval
	cd ../kvq-codec-eval && ./build/kvq-codec-eval selftest --dim 1024 --rows 8192 --seed 12345 --threads 8 > $(CURDIR)/build/tool-selftest.txt 2>&1
	diff ../kvq-codec-eval/selftest-output.txt $(CURDIR)/build/tool-selftest.txt
	@echo "kvq-stage2-test: tool self-test is bit-identical on the shared codec"

test: $(BIN)
	./$(BIN) ../..

clean:
	rm -rf $(BUILD)

.PHONY: all test tool-equivalence clean
