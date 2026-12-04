# Standalone build for the Stage 0 kvq codec tool.  This Makefile is
# deliberately independent of the engine build (no cmake, no engine
# targets); it only compiles this directory's own sources.
CXX      ?= g++
CXXFLAGS ?= -O3 -g -std=c++17 -march=native -fopenmp -Wall -Wextra
LDFLAGS  ?= -fopenmp
BUILD    := build
BIN      := $(BUILD)/kvq-codec-eval
SRC      := src/kvq_codec.cpp src/capture.cpp src/main.cpp
OBJ      := $(SRC:src/%.cpp=$(BUILD)/%.o)

.PHONY: all clean selftest
all: $(BIN)

$(BIN): $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDFLAGS)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

selftest: $(BIN)
	./$(BIN) selftest --dim 1024 --rows 8192 --seed 12345 --threads 8 | tee selftest-output.txt

clean:
	rm -rf $(BUILD)
