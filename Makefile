CC = g++
NVCC = nvcc

CFLAGS = -Wall -pedantic -Wextra -std=c++17 -O1
PARALLELFLAGS = -fopenmp -mavx -mfma
NVCCFLAGS = # -Xcompiler="-mavx"

SRCDIR = $(sort $(dir $(wildcard ./src/*/)))
INCLUDEDIR = $(patsubst %,-I%,$(SRCDIR))
INCLUDEDIR += -I./include

LIBDIR = -L./lib
LDFLAGS = -lm

COMMON_SRC = $(wildcard src/common/*.cpp)

SERIAL_OBJ = $(patsubst src/common/%.cpp,build/common/%.o,$(COMMON_SRC))
SERIAL_OBJ += build/serial/serial.o

PARALLEL_OBJ = $(patsubst src/common/%.cpp,build/common/%.o,$(COMMON_SRC))
PARALLEL_OBJ += build/parallel/parallel.o

GPU_CU_SRC = src/gpu.cu $(wildcard src/gpu/*.cu)

GPU_OBJ = $(patsubst src/common/%.cpp,build/common/%.o,$(COMMON_SRC))
GPU_OBJ += build/gpu/gpu.o
GPU_OBJ += $(patsubst src/gpu/%.cu,build/gpu/%.o,$(wildcard src/gpu/*.cu))

.DEFAULT_GOAL: all
.PHONY: all serial parallel gpu debug clean visual prof

all: serial parallel gpu

serial: $(SERIAL_OBJ)
	$(CC) $(CFLAGS) $^ -o serial.out $(LIBDIR) $(LDFLAGS) 

parallel: $(PARALLEL_OBJ)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) $^ -o parallel.out $(LIBDIR) $(LDFLAGS)

gpu: $(GPU_OBJ)
	$(NVCC) -O1 $(NVCCFLAGS) $^ -o gpu.out $(LIBDIR) $(LDFLAGS)

# Common C++ sources
build/common/%.o: src/common/%.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDEDIR) -c $< -o $@

# Executable entry points
build/serial/serial.o: src/serial.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDEDIR) -c $< -o $@

build/parallel/parallel.o: src/parallel.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) $(INCLUDEDIR) -c $< -o $@

# CUDA sources directly inside src/
build/gpu/%.o: src/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O1 $(NVCCFLAGS) $(INCLUDEDIR) -c $< -o $@

# CUDA sources inside src/gpu/
build/gpu/%.o: src/gpu/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O1 $(NVCCFLAGS) $(INCLUDEDIR) -c $< -o $@

debug: $(PARALLEL_OBJ)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) -g $^ -o $@ $(LIBDIR) $(LDFLAGS)

visual:
	python visualiser.py 100

clean:
	rm -rf build serial.out parallel.out gpu.out output.csv profile* gmon.out

prof: $(SERIAL_OBJ)
	$(CC) $(CFLAGS) -pg $^ -o serial $(LIBDIR) $(LDFLAGS)
	./serial
	gprof ./serial gmon.out > profile
