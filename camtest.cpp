// camtest.cpp - minicv check: waits ~5 s for the camera to settle, saves the RAW frame (frame.bmp) and the edges
// (edges.bmp), and prints the brightness of the frames as they come in. Put it next to minicv.h.
//
// macOS:  clang++ -std=c++17 -O2 -x objective-c++ -fobjc-arc camtest.cpp -o camtest -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation
// Linux:  g++ -std=c++17 -O2 camtest.cpp -o camtest -pthread
//
// ./camtest             lists the cameras, then uses camera 0
// ./camtest 1           uses camera 1 (the numbers come from the list it prints)
// ./camtest --selftest  no camera: makes a test picture and its edges (selftest-frame.bmp / selftest-edges.bmp)
//
// Note: edges.bmp is supposed to be mostly BLACK - only the outlines are white. A dark or plain scene gives an
// almost all-black edges image. frame.bmp shows what the camera actually delivered.
#define MINICV_IMPLEMENTATION
#include "minicv.h"
#include <iostream>
#include <chrono>
#include <thread>

#if defined(__APPLE__) && defined(__OBJC__)
static void list_cameras() {                // what macOS reports, in the same order minicv uses for the index
    NSArray* devs = [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
    std::cout << "cameras macOS reports: " << (int)[devs count] << "\n";
    for (NSUInteger i = 0; i < [devs count]; i++) {
        AVCaptureDevice* d = devs[i];
        std::cout << "  " << (int)i << ": " << [[d localizedName] UTF8String] << "  (model " << [[d modelID] UTF8String] << ")"
                  << ([d isConnected] ? "" : "  NOT CONNECTED") << ([d isSuspended] ? "  SUSPENDED (lid closed / privacy shutter?)" : "") << "\n";
    }
}
#else
static void list_cameras() {}
#endif

static double mean(const minicv::Image& im) {
    if (im.empty()) return -1;
    double s = 0; for (uint8_t v : im.pixels) s += v; return s / im.pixels.size();
}
static int maxv(const minicv::Image& im) { int m = 0; for (uint8_t v : im.pixels) if (v > m) m = v; return m; }

int main(int argc, char** argv) {
    minicv::Camera cam;
    if (argc > 1 && std::string(argv[1]) == "--selftest") {            // no camera needed: a synthetic picture
        minicv::Image img; img.create(320, 240, 3);
        for (int y = 0; y < 240; y++) for (int x = 0; x < 320; x++) {
            bool in = (x - 160) * (x - 160) + (y - 120) * (y - 120) < 80 * 80;
            uint8_t* p = img.ptr(y) + x * 3; p[0] = in ? 230 : 30; p[1] = in ? 200 : 40; p[2] = in ? 60 : 90;
        }
        auto edges = minicv::sobel(minicv::gaussian_blur(minicv::rgb_to_gray(img), 1), true);
        minicv::save_bmp(img, "selftest-frame.bmp"); minicv::save_bmp(edges, "selftest-edges.bmp");
        std::cout << "selftest: frame mean " << mean(img) << ", edges mean " << mean(edges) << " max " << maxv(edges) << "\n";
        return maxv(edges) > 200 ? 0 : 1;
    }
    list_cameras();
    const int index = argc > 1 ? std::atoi(argv[1]) : 0;
    std::cout << "opening camera " << index << "\n";
    if (!cam.open(index, 640, 480)) { std::cerr << "Camera open failed: " << cam.error() << "\n"; return 1; }
    minicv::Image frame;
    auto t0 = std::chrono::steady_clock::now(); int n = 0;
    // let auto exposure / white balance settle: read and throw away frames for ~3 seconds
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
        if (!cam.read(frame)) {
            // some USB cameras take several seconds to start streaming: keep waiting up to ~12 s for the FIRST frame
            if (n == 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(12)) { std::cout << "still waiting for the first frame...\n"; continue; }
            std::cerr << "Frame read failed after " << n << " frames: " << cam.error() << "\n"; return 2;
        }
        if (n == 0) { t0 = std::chrono::steady_clock::now();
                      std::cout << "first frame arrived\n"; }
        if (n % 15 == 0) std::cout << "frame " << n << ": " << frame.width << "x" << frame.height << " ch " << frame.channels
                                   << "  mean brightness " << mean(frame) << "  max " << maxv(frame) << "\n";
        n++;
    }
    auto edges = minicv::sobel(minicv::gaussian_blur(minicv::rgb_to_gray(frame), 1), true);
    minicv::save_bmp(frame, "frame.bmp");
    minicv::save_bmp(edges, "edges.bmp");
    std::cout << "saved frame.bmp (the camera picture) and edges.bmp after " << n << " frames; frame mean " << mean(frame)
              << ", edges mean " << mean(edges) << " max " << maxv(edges) << "\n";
    cam.close();
    return 0;
}
