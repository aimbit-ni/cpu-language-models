CXX := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m1 -Wall -Wextra -Wno-unused-parameter -fPIC -shared

all: liblfm_engine.dylib

liblfm_engine.dylib: lfm_engine.cpp q4_kernels.hpp thread_pool.hpp
	$(CXX) $(CXXFLAGS) lfm_engine.cpp -o liblfm_engine.dylib

clean:
	rm -f liblfm_engine.dylib
