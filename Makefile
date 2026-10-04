CC = g++
CFLAGS = -Wall -pedantic -Wextra -std=c++17 -o1

PARALLELFLAGS = -fopenmp

INCLUDEDIR = -I./include -I./src
LIBDIR = -L./lib
LDFLAGS = -lm

SRC = $(wildcard src/*.cpp)
OUT = build/*/** serial output.csv profile* gmon.out

# map:
#   src/file.cpp → build/src/file.o
#   main.cpp     → build/main.o
OBJ = $(patsubst %.cpp, build/%.o, $(filter %.cpp,$(SRC)))
OBJ += $(patsubst %.c, build/%.o, $(filter %.c,$(SRC)))

.PHONY: all clean visual

all: serial

serial: $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LIBDIR) $(LDFLAGS)

parallel:
	$(CC) $(CFLAGS) $^ -o $@ $(LIBDIR) $(LDFLAGS)

# debugging target for parallel implementation
debug:
	$(CC) $(CFLAGS) -g $^ $@ $(LIBDIR) $(LDFLAGS)

visual:
	python visualiser.py 100

# C++ compilation
build/%.o: %.cpp
	$(CC) $(CFLAGS) $(INCLUDEDIR) -c $< -o $@

build/%.o: %.c
	gcc -g -c $(INCLUDEDIR) $< -o $@

clean:
	rm $(OUT)

prof: $(OBJ)
	$(CC) $(CFLAGS) -pg $^ -o serial $(LIBDIR) $(LDFLAGS)
	./serial
	gprof ./serial gmon.out > ./profile
