CC = g++

CFLAGS = -Wall -pedantic -Wextra -std=c++17 -O1
PARALLELFLAGS = -fopenmp -mavx -mfma

INCLUDEDIR = -I./include -I./src
LIBDIR = -L./lib
LDFLAGS = -lm

COMMON_SRC = $(filter-out src/serial.cpp src/parallel.cpp,$(wildcard src/*.cpp))

SERIAL_SRC = $(COMMON_SRC) src/serial.cpp
PARALLEL_SRC = $(COMMON_SRC) src/parallel.cpp

SERIAL_OBJ = $(patsubst src/%.cpp,build/serial/%.o,$(SERIAL_SRC))
PARALLEL_OBJ = $(patsubst src/%.cpp,build/parallel/%.o,$(PARALLEL_SRC))

.PHONY: all serial parallel debug clean visual prof

all: serial

serial: $(SERIAL_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LIBDIR) $(LDFLAGS)

parallel: $(PARALLEL_OBJ)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) $^ -o $@ $(LIBDIR) $(LDFLAGS)

# Serial compilation
build/serial/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDEDIR) -c $< -o $@

# Parallel compilation
build/parallel/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) $(INCLUDEDIR) -c $< -o $@

debug: $(PARALLEL_OBJ)
	$(CC) $(CFLAGS) $(PARALLELFLAGS) -g $^ -o $@ $(LIBDIR) $(LDFLAGS)

visual:
	python visualiser.py 100

clean:
	rm -rf build serial parallel output.csv profile* gmon.out

prof: $(SERIAL_OBJ)
	$(CC) $(CFLAGS) -pg $^ -o serial $(LIBDIR) $(LDFLAGS)
	./serial
	gprof ./serial gmon.out > profile
