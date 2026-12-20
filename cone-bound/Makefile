CXX := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m1 -Wall -Wextra

all: build/story_cone

build/story_cone: story_cone.cpp cone_head.hpp bpe.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) story_cone.cpp -o build/story_cone

clean:
	rm -rf build
