#define MINICV_IMPLEMENTATION
#include "minicv.h"

#include <iostream>

int main() {
    minicv::Camera cam;

    // Linux: opens /dev/video0
    // macOS: opens first AVFoundation video device
    if (!cam.open(0, 640, 480)) {
        std::cerr << "Camera open failed: " << cam.error() << "\n";
        return 1;
    }

    minicv::Image frame;

    for (int i = 0; i < 30; ++i) {
        if (!cam.read(frame)) {
            std::cerr << "Frame read failed: " << cam.error() << "\n";
            break;
        }

        auto gray = minicv::rgb_to_gray(frame);
        auto blur = minicv::gaussian_blur(gray, 1);
        auto edges = minicv::sobel(blur, true);

        minicv::save_bmp(edges, "edges.bmp");
    }

    cam.close();
    return 0;
}