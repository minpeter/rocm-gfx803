#include <cstdio>
#include <string>
#include "load-spz.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.ply> <out.spz>\n", argv[0]);
        return 1;
    }
    spz::UnpackOptions uopt;
    uopt.to = spz::CoordinateSystem::UNSPECIFIED;
    spz::GaussianCloud cloud = spz::loadSplatFromPly(argv[1], uopt);
    if (cloud.numPoints <= 0) {
        fprintf(stderr, "Failed to load PLY %s\n", argv[1]);
        return 1;
    }
    spz::PackOptions popt;
    popt.version = 3; // compatible with Spark / SuperSplat / Three.js viewers
    popt.from = spz::CoordinateSystem::UNSPECIFIED;
    popt.sh1Bits = 6;
    popt.shRestBits = 5;
    if (!spz::saveSpz(cloud, popt, argv[2])) {
        fprintf(stderr, "Failed to write SPZ %s\n", argv[2]);
        return 1;
    }
    printf("Converted %s (%d splats, SH=%d) -> %s\n", argv[1], cloud.numPoints, cloud.shDegree, argv[2]);
    return 0;
}
