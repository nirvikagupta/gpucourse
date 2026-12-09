IDIR=./
COMPILER=nvcc
CXX=g++
COMPILER_FLAGS=-I$(IDIR) --std c++17

.PHONY: all clean build run generate

all: build

build: bin/generate_images bin/image_processor

bin/generate_images: src/generate_images.cpp
	mkdir -p bin
	$(CXX) -std=c++17 src/generate_images.cpp -o bin/generate_images

bin/image_processor: src/image_processor.cu
	mkdir -p bin
	$(COMPILER) $(COMPILER_FLAGS) src/image_processor.cu -o bin/image_processor

generate: bin/generate_images
	mkdir -p data/input
	./bin/generate_images -n 150 -w 128 -h 128 -o data/input

run: bin/image_processor
	mkdir -p data/output
	./bin/image_processor -i data/input -o data/output -op sobel

clean:
	rm -rf bin data/output
