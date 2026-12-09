#!/bin/bash
set -e
mkdir -p bin data/input data/output
make build
./bin/generate_images -n 150 -w 128 -h 128 -o data/input
./bin/image_processor -i data/input -o data/output -op sobel | tee run_log.txt
echo "Done. See data/output/ for processed images and run_log.txt for the execution log."
