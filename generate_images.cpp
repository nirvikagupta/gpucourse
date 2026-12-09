#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <sys/stat.h>

void writePGM(const std::string &path, int width, int height, unsigned char *pixels) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
        exit(1);
    }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(pixels, 1, (size_t)width * height, f);
    fclose(f);
}

int main(int argc, char **argv) {
    int numImages = 20;
    int width = 256;
    int height = 256;
    std::string outDir = "data/input";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            numImages = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-w") == 0 && i + 1 < argc) {
            width = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 && i + 1 < argc) {
            height = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            outDir = argv[++i];
        }
    }

    mkdir(outDir.c_str(), 0755);

    unsigned char *pixels = (unsigned char *)malloc((size_t)width * height);

    for (int img = 0; img < numImages; img++) {
        int pattern = img % 3;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                unsigned char value = 0;
                if (pattern == 0) {
                    double dx = x - width / 2.0;
                    double dy = y - height / 2.0;
                    double dist = sqrt(dx * dx + dy * dy);
                    value = (unsigned char)(fmod(dist * 2.0 + img * 5, 256.0));
                } else if (pattern == 1) {
                    int block = 16 + (img % 8);
                    value = ((x / block) + (y / block)) % 2 == 0 ? 230 : 25;
                } else {
                    value = (unsigned char)((x * 37 + y * 57 + img * 91) % 256);
                }
                pixels[y * width + x] = value;
            }
        }
        char path[512];
        snprintf(path, sizeof(path), "%s/image_%03d.pgm", outDir.c_str(), img);
        writePGM(path, width, height, pixels);
    }

    free(pixels);
    printf("Generated %d images (%dx%d) in %s\n", numImages, width, height, outDir.c_str());
    return 0;
}
