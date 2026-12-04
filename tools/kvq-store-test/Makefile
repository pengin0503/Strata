# tools/kvq-store-test - standalone host unit test for the Stage 1 kvq store.
# System C++ compiler only; this never touches the engine build.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror
INCLUDE  := -I../../engine/src/inkling2
BIN      := build/kvq-store-test

.PHONY: all test clean
all: test

$(BIN): test_store.cpp ../../engine/src/inkling2/ink_kvq_store.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INCLUDE) test_store.cpp -o $(BIN)

test: $(BIN)
	./$(BIN) | tee test-output.txt

clean:
	rm -rf build test-output.txt
