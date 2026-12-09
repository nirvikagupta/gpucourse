# CUDA Batch Image Processor

## Project Title
GPU-Accelerated Batch Image Processing with CUDA (Sobel Edge Detection / Box Blur / Invert)

## Description
This project implements GPU-accelerated image processing kernels in raw CUDA C/C++ and
applies them across a large batch of grayscale images in a single program execution,
satisfying the CUDA at Scale independent project requirement of processing either
hundreds of small images or tens of large images per run.

A synthetic dataset generator (generate_images) creates a batch of grayscale PGM test
images (gradients, checkerboards, and noise patterns) with no external dependencies and no
internet access required. The main program (image_processor) then loads every .pgm file
in an input directory, uploads each to the GPU, runs a selected CUDA kernel across the full
image, copies the result back, and writes it to an output directory, timing the whole
batch with CUDA events.

Three GPU kernels are implemented from scratch (no external GPU library dependency):
- sobel  - Sobel edge-detection gradient magnitude
- blur   - 5x5 box blur
- invert - pixel value inversion

## Build
    make build

## Generate sample dataset
    make generate

## Run
    make run
or directly:
    ./bin/image_processor -i data/input -o data/output -op sobel

## One-shot build + generate + run + log
    ./run.sh

## Command line arguments

generate_images: -n (count), -w (width), -h (height), -o (output dir)
image_processor: -i (input dir), -o (output dir), -op (sobel|blur|invert)

## Lessons learned
The trickiest part was PGM (P5) parsing: fscanf leaves exactly one unconsumed whitespace
byte before the raw pixel data begins, which has to be eaten with a single fgetc before the
fread of the binary payload, otherwise every image comes out shifted by one byte. Keeping
the image I/O dependency-free (no FreeImage/libpng) also meant choosing the PGM format,
trading broad format support for guaranteed portability across environments.
