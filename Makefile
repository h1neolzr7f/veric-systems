CC       ?= gcc
LEAN     ?= lean
CFLAGS   := -std=c99 -O3 -Wall -Wextra -Werror -Iinclude
SIMDFLAGS := -mavx2 -mfma -mbmi -mbmi2 -mpopcnt
ASANFLAGS := -std=c99 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
LDFLAGS  := -lm

BUILD_DIR := build

.PHONY: all test test-portable test-simd test-asan bench bench-portable lean audit clean

all: test-portable test-simd test-asan lean

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

test-portable: $(BUILD_DIR)
	$(CC) $(CFLAGS) tests/test_differential_and_bug_repro.c $(LDFLAGS) -o $(BUILD_DIR)/test_portable
	./$(BUILD_DIR)/test_portable
	$(CC) $(CFLAGS) tests/test_cspq.c $(LDFLAGS) -o $(BUILD_DIR)/test_cspq_portable
	./$(BUILD_DIR)/test_cspq_portable
	$(CC) $(CFLAGS) tests/test_merit_graph.c $(LDFLAGS) -o $(BUILD_DIR)/test_merit_portable
	./$(BUILD_DIR)/test_merit_portable
	$(CC) $(CFLAGS) tests/test_crouting.c $(LDFLAGS) -o $(BUILD_DIR)/test_crouting_portable
	./$(BUILD_DIR)/test_crouting_portable
	$(CC) $(CFLAGS) tests/test_veriroute_audit.c $(LDFLAGS) -o $(BUILD_DIR)/test_veriroute_audit_portable
	./$(BUILD_DIR)/test_veriroute_audit_portable
	$(CC) $(CFLAGS) -pedantic tests/test_wave45_integrations.c $(LDFLAGS) -o $(BUILD_DIR)/test_wave45_portable
	./$(BUILD_DIR)/test_wave45_portable

test-simd: $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SIMDFLAGS) tests/test_differential_and_bug_repro.c $(LDFLAGS) -o $(BUILD_DIR)/test_simd
	./$(BUILD_DIR)/test_simd
	$(CC) $(CFLAGS) $(SIMDFLAGS) tests/test_cspq.c $(LDFLAGS) -o $(BUILD_DIR)/test_cspq_simd
	./$(BUILD_DIR)/test_cspq_simd
	$(CC) $(CFLAGS) $(SIMDFLAGS) tests/test_merit_graph.c $(LDFLAGS) -o $(BUILD_DIR)/test_merit_simd
	./$(BUILD_DIR)/test_merit_simd
	$(CC) $(CFLAGS) $(SIMDFLAGS) tests/test_crouting.c $(LDFLAGS) -o $(BUILD_DIR)/test_crouting_simd
	./$(BUILD_DIR)/test_crouting_simd
	$(CC) $(CFLAGS) $(SIMDFLAGS) tests/test_veriroute_audit.c $(LDFLAGS) -o $(BUILD_DIR)/test_veriroute_audit_simd
	./$(BUILD_DIR)/test_veriroute_audit_simd
	$(CC) $(CFLAGS) -pedantic $(SIMDFLAGS) tests/test_wave45_integrations.c $(LDFLAGS) -o $(BUILD_DIR)/test_wave45_simd
	./$(BUILD_DIR)/test_wave45_simd

test-asan: $(BUILD_DIR)
	$(CC) $(ASANFLAGS) $(SIMDFLAGS) tests/test_differential_and_bug_repro.c $(LDFLAGS) -o $(BUILD_DIR)/test_asan
	./$(BUILD_DIR)/test_asan
	$(CC) $(ASANFLAGS) $(SIMDFLAGS) tests/test_cspq.c $(LDFLAGS) -o $(BUILD_DIR)/test_cspq_asan
	./$(BUILD_DIR)/test_cspq_asan
	$(CC) $(ASANFLAGS) $(SIMDFLAGS) tests/test_merit_graph.c $(LDFLAGS) -o $(BUILD_DIR)/test_merit_asan
	./$(BUILD_DIR)/test_merit_asan
	$(CC) $(ASANFLAGS) tests/test_merit_graph.c $(LDFLAGS) -o $(BUILD_DIR)/test_merit_asan_portable
	./$(BUILD_DIR)/test_merit_asan_portable
	$(CC) $(ASANFLAGS) $(SIMDFLAGS) tests/test_crouting.c $(LDFLAGS) -o $(BUILD_DIR)/test_crouting_asan
	./$(BUILD_DIR)/test_crouting_asan
	$(CC) $(ASANFLAGS) tests/test_crouting.c $(LDFLAGS) -o $(BUILD_DIR)/test_crouting_asan_portable
	./$(BUILD_DIR)/test_crouting_asan_portable
	$(CC) $(ASANFLAGS) $(SIMDFLAGS) tests/test_veriroute_audit.c $(LDFLAGS) -o $(BUILD_DIR)/test_veriroute_audit_asan
	./$(BUILD_DIR)/test_veriroute_audit_asan
	$(CC) $(ASANFLAGS) tests/test_veriroute_audit.c $(LDFLAGS) -o $(BUILD_DIR)/test_veriroute_audit_asan_portable
	./$(BUILD_DIR)/test_veriroute_audit_asan_portable
	$(CC) $(ASANFLAGS) -fsanitize=float-divide-by-zero,float-cast-overflow $(SIMDFLAGS) tests/test_wave45_integrations.c $(LDFLAGS) -o $(BUILD_DIR)/test_wave45_asan
	./$(BUILD_DIR)/test_wave45_asan
	$(CC) $(ASANFLAGS) -fsanitize=float-divide-by-zero,float-cast-overflow tests/test_wave45_integrations.c $(LDFLAGS) -o $(BUILD_DIR)/test_wave45_asan_portable
	./$(BUILD_DIR)/test_wave45_asan_portable

test: test-portable test-simd test-asan

bench: $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SIMDFLAGS) bench/bench_all.c $(LDFLAGS) -o $(BUILD_DIR)/bench_simd
	./$(BUILD_DIR)/bench_simd

bench-portable: $(BUILD_DIR)
	$(CC) $(CFLAGS) bench/bench_all.c $(LDFLAGS) -o $(BUILD_DIR)/bench_portable
	./$(BUILD_DIR)/bench_portable

lean:
	$(LEAN) lean/VeriCSystemsCore.lean
	$(LEAN) lean/CRoutingSQ8Genes.lean

audit:
	@python3 -c 'import re,sys; \
	[sys.exit(f"FAIL {p}") for p in ("lean/VeriCSystemsCore.lean","lean/CRoutingSQ8Genes.lean") \
	 for code in [re.sub(r"/-.*?-/", "", re.sub(r"--.*", "", open(p).read()), flags=re.S)] \
	 if re.search(r"\b(sorry|admit|axiom)\b", code) or re.search(r"^\s*#(print|eval|check|reduce)\b", code, re.M)]; \
	print("Lean source hygiene audit PASSED (0 sorry, 0 custom axioms, 0 #commands).")'

clean:
	rm -rf $(BUILD_DIR)
