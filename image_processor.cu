#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
#include <cuda_runtime.h>

struct Image {
    int width;
    int height;
    unsigned char *data;
};

bool readPGM(const std::string &path, Image &img) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;

    char magic[3] = {0};
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fclose(f);
        return false;
    }

    int c = fgetc(f);
    while (c == '#') {
        while (c != '\n' && c != EOF) c = fgetc(f);
        c = fgetc(f);
    }
    ungetc(c, f);

    int maxval = 0;
    if (fscanf(f, "%d %d %d", &img.width, &img.height, &maxval) != 3) {
        fclose(f);
        return false;
    }
    fgetc(f);

    size_t numPixels = (size_t)img.width * img.height;
    img.data = (unsigned char *)malloc(numPixels);
    size_t readCount = fread(img.data, 1, numPixels, f);
    fclose(f);
    return readCount == numPixels;
}

void writePGM(const std::string &path, const Image &img) {
    FILE *f = fopen(path.c_str(), "wb");
    fprintf(f, "P5\n%d %d\n255\n", img.width, img.height);
    fwrite(img.data, 1, (size_t)img.width * img.height, f);
    fclose(f);
}

__global__ void sobelKernel(const unsigned char *in, unsigned char *out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
        out[y * width + x] = 0;
        return;
    }

    int gx =
        -1 * in[(y - 1) * width + (x - 1)] + 1 * in[(y - 1) * width + (x + 1)] +
        -2 * in[y * width + (x - 1)]       + 2 * in[y * width + (x + 1)] +
        -1 * in[(y + 1) * width + (x - 1)] + 1 * in[(y + 1) * width + (x + 1)];

    int gy =
        -1 * in[(y - 1) * width + (x - 1)] - 2 * in[(y - 1) * width + x] - 1 * in[(y - 1) * width + (x + 1)] +
         1 * in[(y + 1) * width + (x - 1)] + 2 * in[(y + 1) * width + x] + 1 * in[(y + 1) * width + (x + 1)];

    int magnitude = (int) sqrtf((float)(gx * gx + gy * gy));
    if (magnitude > 255) magnitude = 255;
    out[y * width + x] = (unsigned char) magnitude;
}

__global__ void boxBlurKernel(const unsigned char *in, unsigned char *out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int sum = 0;
    int count = 0;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += in[ny * width + nx];
                count++;
            }
        }
    }
    out[y * width + x] = (unsigned char)(sum / count);
}

__global__ void invertKernel(const unsigned char *in, unsigned char *out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    out[y * width + x] = 255 - in[y * width + x];
}

int main(int argc, char **argv) {
    std::string inputDir = "data/input";
    std::string outputDir = "data/output";
    std::string operation = "sobel";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
            inputDir = argv[++i];
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            outputDir = argv[++i];
        } else if (strcmp(argv[i], "-op") == 0 && i + 1 < argc) {
            operation = argv[++i];
        }
    }

    mkdir(outputDir.c_str(), 0755);

    std::vector<std::string> files;
    DIR *dir = opendir(inputDir.c_str());
    if (!dir) {
        fprintf(stderr, "Could not open input directory: %s\n", inputDir.c_str());
        return 1;
    }
    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr) {
        std::string name = entry->d_name;
        if (name.size() > 4 && name.substr(name.size() - 4) == ".pgm") {
            files.push_back(name);
        }
    }
    closedir(dir);

    if (files.empty()) {
        fprintf(stderr, "No .pgm files found in %s\n", inputDir.c_str());
        return 1;
    }

    printf("Found %zu images in %s. Operation: %s\n", files.size(), inputDir.c_str(), operation.c_str());

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, 0);

    int processedCount = 0;
    for (size_t i = 0; i < files.size(); i++) {
        Image img;
        std::string inPath = inputDir + "/" + files[i];
        if (!readPGM(inPath, img)) {
            fprintf(stderr, "  skip (failed to read): %s\n", files[i].c_str());
            continue;
        }

        size_t numBytes = (size_t)img.width * img.height;
        unsigned char *d_in, *d_out;
        cudaMalloc(&d_in, numBytes);
        cudaMalloc(&d_out, numBytes);
        cudaMemcpy(d_in, img.data, numBytes, cudaMemcpyHostToDevice);

        dim3 threadsPerBlock(16, 16);
        dim3 blocksPerGrid((img.width + 15) / 16, (img.height + 15) / 16);

        if (operation == "blur") {
            boxBlurKernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, img.width, img.height);
        } else if (operation == "invert") {
            invertKernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, img.width, img.height);
        } else {
            sobelKernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, img.width, img.height);
        }

        Image outImg;
        outImg.width = img.width;
        outImg.height = img.height;
        outImg.data = (unsigned char *)malloc(numBytes);
        cudaMemcpy(outImg.data, d_out, numBytes, cudaMemcpyDeviceToHost);

        std::string outPath = outputDir + "/" + files[i];
        writePGM(outPath, outImg);

        printf("  processed %s (%dx%d) -> %s\n", files[i].c_str(), img.width, img.height, outPath.c_str());

        cudaFree(d_in);
        cudaFree(d_out);
        free(img.data);
        free(outImg.data);
        processedCount++;
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float elapsedMs = 0;
    cudaEventElapsedTime(&elapsedMs, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("Processed %d images on GPU in %f ms (operation: %s)\n", processedCount, elapsedMs, operation.c_str());

    return 0;
}
