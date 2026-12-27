// minicv.h
//
// MiniCV: a tiny single-header C++ camera/vision helper library.
//
// Supported camera backends:
//   - Linux: V4L2
//   - macOS: AVFoundation, must compile the implementation as Objective-C++
//   - Other platforms: camera stub only
//
// Usage:
//   In exactly one .cpp/.mm file:
//     #define MINICV_IMPLEMENTATION
//     #include "minicv.h"
//
// macOS build example:
//   clang++ -std=c++17 -O2 main.cpp -o cam \
//     -x objective-c++ -fobjc-arc \
//     -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation
//
// Linux build example:
//   g++ -std=c++17 -O2 main.cpp -o cam -pthread

#ifndef MINICV_H
#define MINICV_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace minicv {

// ----------------------------------------------------------------------------
// Image
// ----------------------------------------------------------------------------

struct Image {
    int width = 0;
    int height = 0;
    int channels = 0; // usually 1 or 3
    std::vector<uint8_t> pixels;

    bool empty() const {
        return pixels.empty() || width <= 0 || height <= 0 || channels <= 0;
    }

    size_t stride() const {
        return size_t(width) * size_t(channels);
    }

    void create(int w, int h, int c) {
        if (w <= 0 || h <= 0 || c <= 0) {
            width = height = channels = 0;
            pixels.clear();
            return;
        }

        width = w;
        height = h;
        channels = c;
        pixels.assign(size_t(w) * size_t(h) * size_t(c), 0);
    }

    uint8_t* ptr(int y = 0) {
        return pixels.data() + size_t(y) * stride();
    }

    const uint8_t* ptr(int y = 0) const {
        return pixels.data() + size_t(y) * stride();
    }

    uint8_t& at(int x, int y, int c) {
        return pixels[(size_t(y) * size_t(width) + size_t(x)) * size_t(channels) + size_t(c)];
    }

    const uint8_t& at(int x, int y, int c) const {
        return pixels[(size_t(y) * size_t(width) + size_t(x)) * size_t(channels) + size_t(c)];
    }
};

// ----------------------------------------------------------------------------
// Camera
// ----------------------------------------------------------------------------

class Camera {
public:
    Camera();
    ~Camera();

    bool open(int index = 0, int width = 640, int height = 480);
    bool open(const std::string& device, int width = 640, int height = 480);

    bool read(Image& frame);
    void close();

    bool is_open() const;
    int width() const;
    int height() const;
    std::string error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ----------------------------------------------------------------------------
// Basic image processing
// ----------------------------------------------------------------------------

Image rgb_to_gray(const Image& rgb);
Image gray_to_rgb(const Image& gray);

Image gaussian_blur(const Image& img, int radius = 1);

// Sobel magnitude image, 1-channel uint8.
// If normalize is true, output is stretched to 0..255.
Image sobel(const Image& img, bool normalize = true);

// Raw Sobel gradients. Input should ideally be 1-channel.
// If not 1-channel, it is converted internally.
void sobel_xy(const Image& img, std::vector<int16_t>& gx, std::vector<int16_t>& gy);

Image threshold(const Image& img, uint8_t thresh, uint8_t max_value = 255, bool invert = false);

Image resize(const Image& src, int new_width, int new_height);

// BMP I/O. Loading supports common 24-bit uncompressed BMPs.
bool save_bmp(const Image& img, const std::string& filename);
Image load_bmp(const std::string& filename);

} // namespace minicv

#endif // MINICV_H

// ============================================================================
// Implementation
// ============================================================================

#ifdef MINICV_IMPLEMENTATION

#if defined(__linux__)
    #include <cerrno>
    #include <cstring>
    #include <fcntl.h>
    #include <linux/videodev2.h>
    #include <sys/ioctl.h>
    #include <sys/mman.h>
    #include <sys/select.h>
    #include <sys/time.h>
    #include <unistd.h>
#elif defined(__APPLE__)
    #ifdef __OBJC__
        #import <AVFoundation/AVFoundation.h>
        #import <CoreMedia/CoreMedia.h>
        #import <CoreVideo/CoreVideo.h>
        #import <dispatch/dispatch.h>

        #ifndef __has_feature
            #define __has_feature(x) 0
        #endif

        #if __has_feature(objc_arc)
            #define MINICV_OBJC_RELEASE(obj)
        #else
            #define MINICV_OBJC_RELEASE(obj) [obj release]
        #endif
    #endif // __OBJC__
#endif // platform

namespace minicv {

// ----------------------------------------------------------------------------
// Utility
// ----------------------------------------------------------------------------

static inline uint8_t clamp_u8(int v) {
    return v < 0 ? 0 : (v > 255 ? 255 : uint8_t(v));
}

// ----------------------------------------------------------------------------
// Color conversion
// ----------------------------------------------------------------------------

Image rgb_to_gray(const Image& rgb) {
    Image gray;
    if (rgb.empty()) return gray;
    if (rgb.channels == 1) return rgb;

    gray.create(rgb.width, rgb.height, 1);

    for (int y = 0; y < rgb.height; ++y) {
        const uint8_t* src = rgb.ptr(y);
        uint8_t* dst = gray.ptr(y);

        for (int x = 0; x < rgb.width; ++x) {
            const uint8_t* p = src + size_t(x) * size_t(rgb.channels);

            int r = p[0];
            int g = (rgb.channels >= 3) ? p[1] : p[0];
            int b = (rgb.channels >= 3) ? p[2] : p[0];

            // ITU-R BT.601 luma approximation.
            dst[x] = uint8_t((77 * r + 150 * g + 29 * b) >> 8);
        }
    }

    return gray;
}

Image gray_to_rgb(const Image& gray) {
    Image rgb;
    if (gray.empty()) return rgb;
    if (gray.channels >= 3) return gray;

    rgb.create(gray.width, gray.height, 3);

    for (int y = 0; y < gray.height; ++y) {
        const uint8_t* src = gray.ptr(y);
        uint8_t* dst = rgb.ptr(y);

        for (int x = 0; x < gray.width; ++x) {
            uint8_t v = src[size_t(x) * size_t(gray.channels)];
            dst[x * 3 + 0] = v;
            dst[x * 3 + 1] = v;
            dst[x * 3 + 2] = v;
        }
    }

    return rgb;
}

// ----------------------------------------------------------------------------
// Blur
// ----------------------------------------------------------------------------

Image gaussian_blur(const Image& src, int radius) {
    Image dst;
    if (src.empty()) return dst;
    if (radius <= 0) return src;

    // Keep this tiny and predictable. Larger blur can be done by repeated passes.
    if (radius > 2) radius = 2;

    const int w = src.width;
    const int h = src.height;
    const int c = src.channels;

    std::vector<int> kernel;
    int sum = 0;

    if (radius == 1) {
        kernel = {1, 2, 1};
        sum = 4;
    } else {
        kernel = {1, 4, 6, 4, 1};
        sum = 16;
    }

    Image tmp;
    tmp.create(w, h, c);

    // Horizontal pass.
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int ch = 0; ch < c; ++ch) {
                int acc = 0;
                for (int i = -radius; i <= radius; ++i) {
                    int xx = x + i;
                    if (xx < 0) xx = 0;
                    if (xx >= w) xx = w - 1;
                    acc += int(src.at(xx, y, ch)) * kernel[i + radius];
                }
                tmp.at(x, y, ch) = uint8_t(acc / sum);
            }
        }
    }

    // Vertical pass.
    dst.create(w, h, c);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int ch = 0; ch < c; ++ch) {
                int acc = 0;
                for (int i = -radius; i <= radius; ++i) {
                    int yy = y + i;
                    if (yy < 0) yy = 0;
                    if (yy >= h) yy = h - 1;
                    acc += int(tmp.at(x, yy, ch)) * kernel[i + radius];
                }
                dst.at(x, y, ch) = uint8_t(acc / sum);
            }
        }
    }

    return dst;
}

// ----------------------------------------------------------------------------
// Sobel
// ----------------------------------------------------------------------------

void sobel_xy(const Image& img, std::vector<int16_t>& gx, std::vector<int16_t>& gy) {
    gx.clear();
    gy.clear();

    if (img.empty()) return;

    Image local_gray;
    const Image* gray = &img;
    if (img.channels != 1) {
        local_gray = rgb_to_gray(img);
        gray = &local_gray;
    }

    if (gray->empty()) return;

    const int w = gray->width;
    const int h = gray->height;
    const int n = w * h;

    gx.assign(size_t(n), 0);
    gy.assign(size_t(n), 0);

    if (w < 3 || h < 3) return;

    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            int p00 = gray->at(x - 1, y - 1, 0);
            int p01 = gray->at(x,     y - 1, 0);
            int p02 = gray->at(x + 1, y - 1, 0);

            int p10 = gray->at(x - 1, y,     0);
            int p12 = gray->at(x + 1, y,     0);

            int p20 = gray->at(x - 1, y + 1, 0);
            int p21 = gray->at(x,     y + 1, 0);
            int p22 = gray->at(x + 1, y + 1, 0);

            int vx = -p00 - 2 * p10 - p20 + p02 + 2 * p12 + p22;
            int vy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;

            const size_t idx = size_t(y) * size_t(w) + size_t(x);
            gx[idx] = int16_t(vx);
            gy[idx] = int16_t(vy);
        }
    }
}

Image sobel(const Image& img, bool normalize) {
    Image out;
    if (img.empty()) return out;

    Image gray;
    if (img.channels == 1) {
        gray = img;
    } else {
        gray = rgb_to_gray(img);
    }

    std::vector<int16_t> gx, gy;
    sobel_xy(gray, gx, gy);

    const int w = gray.width;
    const int h = gray.height;
    const int n = w * h;

    out.create(w, h, 1);
    if (n <= 0) return out;

    std::vector<int> mag(size_t(n), 0);
    int max_mag = 0;

    for (int i = 0; i < n; ++i) {
        int m = std::abs(int(gx[size_t(i)])) + std::abs(int(gy[size_t(i)]));
        mag[size_t(i)] = m;
        if (m > max_mag) max_mag = m;
    }

    if (normalize && max_mag > 0) {
        for (int i = 0; i < n; ++i) {
            out.pixels[size_t(i)] = uint8_t((mag[size_t(i)] * 255) / max_mag);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            // Rough scale to uint8. abs(gx)+abs(gy) can exceed 255 easily.
            out.pixels[size_t(i)] = clamp_u8(mag[size_t(i)] >> 2);
        }
    }

    return out;
}

// ----------------------------------------------------------------------------
// Threshold
// ----------------------------------------------------------------------------

Image threshold(const Image& img, uint8_t thresh, uint8_t max_value, bool invert) {
    Image out;
    if (img.empty()) return out;

    Image gray;
    if (img.channels == 1) {
        gray = img;
    } else {
        gray = rgb_to_gray(img);
    }

    out.create(gray.width, gray.height, 1);

    for (size_t i = 0; i < gray.pixels.size(); ++i) {
        bool above = gray.pixels[i] > thresh;
        if (!invert) {
            out.pixels[i] = above ? max_value : 0;
        } else {
            out.pixels[i] = above ? 0 : max_value;
        }
    }

    return out;
}

// ----------------------------------------------------------------------------
// Resize
// ----------------------------------------------------------------------------

Image resize(const Image& src, int new_width, int new_height) {
    Image dst;
    if (src.empty() || new_width <= 0 || new_height <= 0) return dst;

    dst.create(new_width, new_height, src.channels);

    const double x_ratio = double(src.width) / double(new_width);
    const double y_ratio = double(src.height) / double(new_height);

    for (int y = 0; y < new_height; ++y) {
        double src_y = (double(y) + 0.5) * y_ratio - 0.5;
        src_y = std::max(0.0, std::min(double(src.height - 1), src_y));

        int y0 = int(src_y);
        int y1 = std::min(y0 + 1, src.height - 1);
        double wy = src_y - double(y0);

        for (int x = 0; x < new_width; ++x) {
            double src_x = (double(x) + 0.5) * x_ratio - 0.5;
            src_x = std::max(0.0, std::min(double(src.width - 1), src_x));

            int x0 = int(src_x);
            int x1 = std::min(x0 + 1, src.width - 1);
            double wx = src_x - double(x0);

            for (int ch = 0; ch < src.channels; ++ch) {
                double v00 = src.at(x0, y0, ch);
                double v10 = src.at(x1, y0, ch);
                double v01 = src.at(x0, y1, ch);
                double v11 = src.at(x1, y1, ch);

                double top = v00 * (1.0 - wx) + v10 * wx;
                double bottom = v01 * (1.0 - wx) + v11 * wx;
                double value = top * (1.0 - wy) + bottom * wy;

                dst.at(x, y, ch) = clamp_u8(int(value + 0.5));
            }
        }
    }

    return dst;
}

// ----------------------------------------------------------------------------
// BMP I/O helpers
// ----------------------------------------------------------------------------

static void bmp_write_u16(std::ofstream& f, uint16_t v) {
    char b[2];
    b[0] = char(v & 0xFF);
    b[1] = char((v >> 8) & 0xFF);
    f.write(b, 2);
}

static void bmp_write_u32(std::ofstream& f, uint32_t v) {
    char b[4];
    b[0] = char(v & 0xFF);
    b[1] = char((v >> 8) & 0xFF);
    b[2] = char((v >> 16) & 0xFF);
    b[3] = char((v >> 24) & 0xFF);
    f.write(b, 4);
}

static uint16_t bmp_read_u16(const char* p) {
    return uint16_t(uint16_t(uint8_t(p[0])) | (uint16_t(uint8_t(p[1])) << 8));
}

static uint32_t bmp_read_u32(const char* p) {
    return uint32_t(uint8_t(p[0])) |
           (uint32_t(uint8_t(p[1])) << 8) |
           (uint32_t(uint8_t(p[2])) << 16) |
           (uint32_t(uint8_t(p[3])) << 24);
}

bool save_bmp(const Image& img, const std::string& filename) {
    if (img.empty()) return false;

    Image rgb;
    if (img.channels <= 2) {
        rgb = gray_to_rgb(img);
    } else {
        rgb.create(img.width, img.height, 3);
        for (int y = 0; y < img.height; ++y) {
            const uint8_t* src = img.ptr(y);
            uint8_t* dst = rgb.ptr(y);
            for (int x = 0; x < img.width; ++x) {
                dst[x * 3 + 0] = src[x * img.channels + 0];
                dst[x * 3 + 1] = src[x * img.channels + 1];
                dst[x * 3 + 2] = src[x * img.channels + 2];
            }
        }
    }

    const int row_size = ((rgb.width * 3 + 3) / 4) * 4;
    const int padding = row_size - rgb.width * 3;
    const uint32_t image_size = uint32_t(row_size) * uint32_t(rgb.height);
    const uint32_t file_size = 54 + image_size;

    std::ofstream f(filename, std::ios::binary);
    if (!f) return false;

    // BITMAPFILEHEADER
    f.put('B');
    f.put('M');
    bmp_write_u32(f, file_size);
    bmp_write_u32(f, 0);
    bmp_write_u32(f, 54);

    // BITMAPINFOHEADER
    bmp_write_u32(f, 40);
    bmp_write_u32(f, uint32_t(rgb.width));
    bmp_write_u32(f, uint32_t(rgb.height));
    bmp_write_u16(f, 1);
    bmp_write_u16(f, 24);
    bmp_write_u32(f, 0);
    bmp_write_u32(f, image_size);
    bmp_write_u32(f, 2835);
    bmp_write_u32(f, 2835);
    bmp_write_u32(f, 0);
    bmp_write_u32(f, 0);

    std::vector<uint8_t> row(size_t(row_size), 0);

    for (int y = rgb.height - 1; y >= 0; --y) {
        const uint8_t* src = rgb.ptr(y);

        for (int x = 0; x < rgb.width; ++x) {
            row[x * 3 + 0] = src[x * 3 + 2]; // B
            row[x * 3 + 1] = src[x * 3 + 1]; // G
            row[x * 3 + 2] = src[x * 3 + 0]; // R
        }

        // Padding bytes are already zero.
        f.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row_size));
    }

    return true;
}

Image load_bmp(const std::string& filename) {
    Image img;
    
    std::ifstream f(filename, std::ios::binary);
    if (!f) return img;

    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    f.seekg(0, std::ios::beg);

    if (file_size <= 0) return img;

    const size_t len = static_cast<size_t>(file_size);
    if (len < 54) return img;

    // Fixed: no vexing parse.
    std::vector<char> data(len);

    f.read(data.data(), static_cast<std::streamsize>(len));
    if (!f) return img;

    if (data[0] != 'B' || data[1] != 'M') return img;

    const size_t offset = static_cast<size_t>(bmp_read_u32(&data[10]));
    const int32_t w_raw = static_cast<int32_t>(bmp_read_u32(&data[18]));
    const int32_t h_raw = static_cast<int32_t>(bmp_read_u32(&data[22]));
    const uint16_t bit_count = bmp_read_u16(&data[28]);
    const uint32_t compression = bmp_read_u32(&data[30]);

    if (offset > len) return img;
    if (w_raw <= 0 || h_raw == 0) return img;
    if (bit_count != 24 || compression != 0) return img;
    
    const bool top_down = (h_raw < 0);
    const int height = top_down ? -h_raw : h_raw;
    if (height <= 0) return img;

    const size_t row_size = ((static_cast<size_t>(w_raw) * 3 + 3) / 4) * 4;
    const size_t required = offset + row_size * static_cast<size_t>(height);
    if (required > len) return img;

    img.create(w_raw, height, 3);

    for (int y = 0; y < height; ++y) {
        const int file_row = top_down ? y : (height - 1 - y);
        const char* row = data.data() + offset + static_cast<size_t>(file_row) * row_size;

        uint8_t* dst = img.ptr(y);

        for (int x = 0; x < w_raw; ++x) {
            const unsigned char* p =
                reinterpret_cast<const unsigned char*>(row) + static_cast<size_t>(x) * 3;

            // BMP stores BGR.
            dst[x * 3 + 0] = p[2]; // R
            dst[x * 3 + 1] = p[1]; // G
            dst[x * 3 + 2] = p[0]; // B
        }
    }

    return img;
}

// ----------------------------------------------------------------------------
// macOS helper context / frame store
// ----------------------------------------------------------------------------

#if defined(__APPLE__) && defined(__OBJC__)

struct MacCameraContext {
    std::mutex mtx;
    Image frame;
    bool fresh = false;
};

static void mac_store_bgra(void* ctx, const void* base, int w, int h, int bytes_per_row) {
    if (!ctx || !base || w <= 0 || h <= 0) return;
    if (bytes_per_row < w * 4) return;

    MacCameraContext* context = reinterpret_cast<MacCameraContext*>(ctx);

    Image img;
    img.create(w, h, 3);

    const uint8_t* src = reinterpret_cast<const uint8_t*>(base);

    for (int y = 0; y < h; ++y) {
        const uint8_t* src_row = src + size_t(y) * size_t(bytes_per_row);
        uint8_t* dst_row = img.ptr(y);

        for (int x = 0; x < w; ++x) {
            const uint8_t* p = src_row + x * 4;

            // BGRA -> RGB
            dst_row[x * 3 + 0] = p[2];
            dst_row[x * 3 + 1] = p[1];
            dst_row[x * 3 + 2] = p[0];
        }
    }

    std::lock_guard<std::mutex> lock(context->mtx);
    context->frame = std::move(img);
    context->fresh = true;
}

#endif // __APPLE__ && __OBJC__

} // namespace minicv

// ----------------------------------------------------------------------------
// macOS AVFoundation delegate
// ----------------------------------------------------------------------------

#if defined(__APPLE__) && defined(__OBJC__)

@interface MiniCVCaptureDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate> {
@public
    void* context;
}
@end

@implementation MiniCVCaptureDelegate

- (void)captureOutput:(AVCaptureOutput*)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection*)connection {
    (void)output;
    (void)connection;

    if (!context || !sampleBuffer) return;

    CVImageBufferRef imageBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imageBuffer) return;

    if (CVPixelBufferLockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }

    OSType pixel_format = CVPixelBufferGetPixelFormatType(imageBuffer);
    if (pixel_format == kCVPixelFormatType_32BGRA) {
        void* base = CVPixelBufferGetBaseAddress(imageBuffer);
        size_t w = CVPixelBufferGetWidth(imageBuffer);
        size_t h = CVPixelBufferGetHeight(imageBuffer);
        size_t bpr = CVPixelBufferGetBytesPerRow(imageBuffer);

        minicv::mac_store_bgra(context, base, int(w), int(h), int(bpr));
    }

    CVPixelBufferUnlockBaseAddress(imageBuffer, kCVPixelBufferLock_ReadOnly);
}

@end

#endif // __APPLE__ && __OBJC__

namespace minicv {

// ----------------------------------------------------------------------------
// Linux V4L2 camera implementation
// ----------------------------------------------------------------------------

#if defined(__linux__)

class Camera::Impl {
public:
    struct MappedBuffer {
        void* start = nullptr;
        size_t length = 0;
    };

    int fd = -1;
    std::vector<MappedBuffer> buffers;
    v4l2_format fmt{};
    int width_ = 0;
    int height_ = 0;
    int bytesperline_ = 0;
    bool streaming_ = false;
    std::string error_;

    ~Impl() {
        close();
    }

    bool open(int index, int w, int h) {
        return open_path("/dev/video" + std::to_string(index), w, h);
    }

    bool open_path(const std::string& device, int w, int h) {
        close();

        if (w <= 0) w = 640;
        if (h <= 0) h = 480;

        fd = ::open(device.c_str(), O_RDWR | O_NONBLOCK, 0);
        if (fd < 0) {
            error_ = "Cannot open " + device + ": " + std::string(strerror(errno));
            return false;
        }

        auto try_format = [&](uint32_t pixelformat) -> bool {
            v4l2_format f{};
            f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            f.fmt.pix.width = uint32_t(w);
            f.fmt.pix.height = uint32_t(h);
            f.fmt.pix.pixelformat = pixelformat;
            f.fmt.pix.field = V4L2_FIELD_ANY;
            return ::ioctl(fd, VIDIOC_S_FMT, &f) == 0;
        };

        bool format_ok =
            try_format(V4L2_PIX_FMT_YUYV) ||
            try_format(V4L2_PIX_FMT_RGB24) ||
            try_format(V4L2_PIX_FMT_BGR24);

        (void)format_ok;

        fmt = {};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (::ioctl(fd, VIDIOC_G_FMT, &fmt) < 0) {
            error_ = "VIDIOC_G_FMT failed";
            close();
            return false;
        }

        const uint32_t pix = fmt.fmt.pix.pixelformat;
        if (pix != V4L2_PIX_FMT_YUYV &&
            pix != V4L2_PIX_FMT_RGB24 &&
            pix != V4L2_PIX_FMT_BGR24) {
            error_ = "Unsupported V4L2 pixel format. Need YUYV, RGB24, or BGR24.";
            close();
            return false;
        }

        width_ = int(fmt.fmt.pix.width);
        height_ = int(fmt.fmt.pix.height);
        bytesperline_ = int(fmt.fmt.pix.bytesperline);

        v4l2_requestbuffers req{};
        req.count = 4;
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;

        if (::ioctl(fd, VIDIOC_REQBUFS, &req) < 0) {
            error_ = "VIDIOC_REQBUFS failed";
            close();
            return false;
        }

        if (req.count < 1) {
            error_ = "No V4L2 buffers allocated";
            close();
            return false;
        }

        buffers.reserve(req.count);

        for (uint32_t i = 0; i < req.count; ++i) {
            v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.index = i;

            if (::ioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
                error_ = "VIDIOC_QUERYBUF failed";
                close();
                return false;
            }

            if (buf.length == 0) {
                error_ = "V4L2 buffer length is zero";
                close();
                return false;
            }

            void* start = ::mmap(
                nullptr,
                buf.length,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                buf.m.offset
            );

            if (start == MAP_FAILED) {
                error_ = "mmap failed";
                close();
                return false;
            }

            buffers.push_back({start, size_t(buf.length)});
        }

        for (uint32_t i = 0; i < uint32_t(buffers.size()); ++i) {
            v4l2_buffer buf{};
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            buf.memory = V4L2_MEMORY_MMAP;
            buf.index = i;

            if (::ioctl(fd, VIDIOC_QBUF, &buf) < 0) {
                error_ = "VIDIOC_QBUF failed";
                close();
                return false;
            }
        }

        int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if (::ioctl(fd, VIDIOC_STREAMON, &type) < 0) {
            error_ = "VIDIOC_STREAMON failed";
            close();
            return false;
        }

        streaming_ = true;
        error_.clear();
        return true;
    }

    bool read(Image& frame) {
        if (fd < 0 || !streaming_) {
            error_ = "Camera is not open";
            return false;
        }

        int r = -1;

        for (;;) {
            fd_set fds;
            FD_ZERO(&fds);
            FD_SET(fd, &fds);

            struct timeval tv{};
            tv.tv_sec = 2;
            tv.tv_usec = 0;

            r = ::select(fd + 1, &fds, nullptr, nullptr, &tv);
            if (r >= 0 || errno != EINTR) break;
        }

        if (r < 0) {
            error_ = std::string("select failed: ") + strerror(errno);
            return false;
        }

        if (r == 0) {
            error_ = "select timeout while waiting for camera frame";
            return false;
        }

        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;

        if (::ioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
            error_ = std::string("VIDIOC_DQBUF failed: ") + strerror(errno);
            return false;
        }

        bool ok = false;
        if (buf.index < uint32_t(buffers.size())) {
            ok = convert_frame(buffers[buf.index].start, buf.bytesused, frame);
        }

        if (::ioctl(fd, VIDIOC_QBUF, &buf) < 0) {
            error_ = "VIDIOC_QBUF failed after dequeue";
        }

        if (ok) error_.clear();
        return ok;
    }

    void close() {
        if (streaming_ && fd >= 0) {
            int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            ::ioctl(fd, VIDIOC_STREAMOFF, &type);
        }

        for (auto& b : buffers) {
            if (b.start && b.start != MAP_FAILED && b.length > 0) {
                ::munmap(b.start, b.length);
            }
        }
        buffers.clear();

        if (fd >= 0) {
            // Optionally release V4L2 buffers.
            v4l2_requestbuffers req{};
            req.count = 0;
            req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            req.memory = V4L2_MEMORY_MMAP;
            ::ioctl(fd, VIDIOC_REQBUFS, &req);

            ::close(fd);
        }

        fd = -1;
        streaming_ = false;
        width_ = 0;
        height_ = 0;
        bytesperline_ = 0;
    }

    bool is_open() const {
        return fd >= 0 && streaming_;
    }

    int width() const {
        return width_;
    }

    int height() const {
        return height_;
    }

    std::string error() const {
        return error_;
    }

private:
    static void yuyv_pixel_to_rgb(uint8_t y, uint8_t u, uint8_t v, uint8_t* out) {
        // BT.601 YUV -> RGB integer approximation.
        int c = int(y) - 16;
        int d = int(u) - 128;
        int e = int(v) - 128;

        int r = (298 * c + 409 * e + 128) >> 8;
        int g = (298 * c - 100 * d - 208 * e + 128) >> 8;
        int b = (298 * c + 516 * d + 128) >> 8;

        out[0] = clamp_u8(r);
        out[1] = clamp_u8(g);
        out[2] = clamp_u8(b);
    }

    bool convert_frame(const void* data, uint32_t bytesused, Image& frame) {
        if (!data) return false;

        const uint32_t pix = fmt.fmt.pix.pixelformat;

        if (frame.width != width_ || frame.height != height_ || frame.channels != 3) {
            frame.create(width_, height_, 3);
        }

        const uint8_t* src = reinterpret_cast<const uint8_t*>(data);

        if (pix == V4L2_PIX_FMT_YUYV) {
            size_t stride = bytesperline_ > 0 ? size_t(bytesperline_) : size_t(width_) * 2;
            if (size_t(bytesused) < stride * size_t(height_)) return false;

            for (int y = 0; y < height_; ++y) {
                const uint8_t* srow = src + y * stride;
                uint8_t* drow = frame.ptr(y);

                for (int x = 0; x + 1 < width_; x += 2) {
                    const uint8_t* s = srow + x * 2;
                    uint8_t* d = drow + x * 3;

                    // YUYV: Y0 U0 Y1 V0
                    yuyv_pixel_to_rgb(s[0], s[1], s[3], d);
                    yuyv_pixel_to_rgb(s[2], s[1], s[3], d + 3);
                }

                if (width_ % 2 == 1) {
                    int x = width_ - 1;
                    uint8_t* d = drow + x * 3;

                    if (x > 0) {
                        const uint8_t* s = srow + (x - 1) * 2;
                        yuyv_pixel_to_rgb(s[2], s[1], s[3], d);
                    } else {
                        std::memset(d, 0, 3);
                    }
                }
            }

            return true;
        }

        if (pix == V4L2_PIX_FMT_RGB24) {
            size_t stride = bytesperline_ > 0 ? size_t(bytesperline_) : size_t(width_) * 3;
            if (size_t(bytesused) < stride * size_t(height_)) return false;

            for (int y = 0; y < height_; ++y) {
                const uint8_t* srow = src + y * stride;
                uint8_t* drow = frame.ptr(y);
                std::memcpy(drow, srow, size_t(width_) * 3);
            }

            return true;
        }

        if (pix == V4L2_PIX_FMT_BGR24) {
            size_t stride = bytesperline_ > 0 ? size_t(bytesperline_) : size_t(width_) * 3;
            if (size_t(bytesused) < stride * size_t(height_)) return false;

            for (int y = 0; y < height_; ++y) {
                const uint8_t* srow = src + y * stride;
                uint8_t* drow = frame.ptr(y);

                for (int x = 0; x < width_; ++x) {
                    drow[x * 3 + 0] = srow[x * 3 + 2];
                    drow[x * 3 + 1] = srow[x * 3 + 1];
                    drow[x * 3 + 2] = srow[x * 3 + 0];
                }
            }

            return true;
        }

        error_ = "Unsupported pixel format during conversion";
        return false;
    }
};

// ----------------------------------------------------------------------------
// macOS AVFoundation camera implementation
// ----------------------------------------------------------------------------

#elif defined(__APPLE__) && defined(__OBJC__)

class Camera::Impl {
public:
    MacCameraContext ctx;

    AVCaptureSession* session = nil;
    AVCaptureDeviceInput* input = nil;
    AVCaptureVideoDataOutput* output = nil;
    MiniCVCaptureDelegate* delegate = nil;
    dispatch_queue_t queue = nil;

    int width_ = 0;
    int height_ = 0;
    bool opened_ = false;
    std::string error_;

    ~Impl() {
        close();
    }

    bool open(int index, int w, int h) {
        return open_path(std::to_string(index), w, h);
    }

    bool open_path(const std::string& device, int w, int h) {
        close();

        if (w <= 0) w = 640;
        if (h <= 0) h = 480;

        int index = 0;
        if (!device.empty()) {
            try {
                index = std::stoi(device);
            } catch (...) {
                index = 0;
            }
        }

        AVAuthorizationStatus status =
            [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];

        if (status == AVAuthorizationStatusNotDetermined) {
            dispatch_semaphore_t sema = dispatch_semaphore_create(0);
            __block BOOL granted = NO;

            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                                     completionHandler:^(BOOL grant) {
                granted = grant;
                dispatch_semaphore_signal(sema);
            }];

            dispatch_semaphore_wait(
                sema,
                dispatch_time(DISPATCH_TIME_NOW, int64_t(5 * NSEC_PER_SEC))
            );

            // Intentionally not releasing the semaphore in non-ARC builds:
            // the completion handler may still touch it after timeout.
            // This library is best built with ARC on macOS.

            status = granted ? AVAuthorizationStatusAuthorized : AVAuthorizationStatusDenied;
        }

        if (status != AVAuthorizationStatusAuthorized) {
            error_ = "Camera access is not authorized for this process. "
                     "On macOS, grant camera permission and add NSCameraUsageDescription "
                     "if running as an app bundle.";
            return false;
        }

        NSArray* devices = [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
        if (!devices || index < 0 || index >= int([devices count])) {
            error_ = "Camera index out of range";
            return false;
        }

        AVCaptureDevice* device_obj = devices[index];

        NSError* ns_error = nil;
        input = [AVCaptureDeviceInput deviceInputWithDevice:device_obj error:&ns_error];
        if (!input) {
            if (ns_error) {
                error_ = [[ns_error localizedDescription] UTF8String];
            } else {
                error_ = "Failed to create AVCaptureDeviceInput";
            }
            return false;
        }

        session = [[AVCaptureSession alloc] init];

        NSString* preset = AVCaptureSessionPreset640x480;
        if (w > 1280 || h > 720) {
            preset = AVCaptureSessionPresetHigh;
        } else if (w > 640 || h > 480) {
            preset = AVCaptureSessionPreset1280x720;
        }

        if ([session canSetSessionPreset:preset]) {
            session.sessionPreset = preset;
        }

        if ([session canAddInput:input]) {
            [session addInput:input];
        } else {
            error_ = "Cannot add AVCaptureDeviceInput to session";
            close();
            return false;
        }

        output = [[AVCaptureVideoDataOutput alloc] init];
        output.videoSettings = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
        };
        output.alwaysDiscardsLateVideoFrames = YES;

        delegate = [[MiniCVCaptureDelegate alloc] init];
        delegate->context = &ctx;

        queue = dispatch_queue_create("minicv.camera.queue", DISPATCH_QUEUE_SERIAL);
        [output setSampleBufferDelegate:delegate queue:queue];

        if ([session canAddOutput:output]) {
            [session addOutput:output];
        } else {
            error_ = "Cannot add AVCaptureVideoDataOutput to session";
            close();
            return false;
        }

        [session startRunning];

        opened_ = true;
        width_ = w;
        height_ = h;
        error_.clear();
        return true;
    }

    bool read(Image& frame) {
        if (!opened_) {
            error_ = "Camera is not open";
            return false;
        }

        // Wait up to about 2 seconds for a fresh frame.
        for (int i = 0; i < 200; ++i) {
            {
                std::lock_guard<std::mutex> lock(ctx.mtx);
                if (ctx.fresh && !ctx.frame.empty()) {
                    frame = ctx.frame;
                    ctx.fresh = false;
                    width_ = frame.width;
                    height_ = frame.height;
                    error_.clear();
                    return true;
                }
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        error_ = "Timed out waiting for camera frame";
        return false;
    }

    void close() {
        if (session) {
            [session stopRunning];
        }

        if (queue) {
            // Flush pending capture callbacks before tearing down delegate/output.
            dispatch_sync(queue, ^{});
        }

        if (output) {
            [output setSampleBufferDelegate:nil queue:nil];
        }

        if (session) {
            if (input) [session removeInput:input];
            if (output) [session removeOutput:output];
        }

        if (queue) {
#if !__has_feature(objc_arc)
            dispatch_release(queue);
#endif
            queue = nil;
        }

        if (delegate) {
            MINICV_OBJC_RELEASE(delegate);
            delegate = nil;
        }

        if (output) {
            MINICV_OBJC_RELEASE(output);
            output = nil;
        }

        if (session) {
            MINICV_OBJC_RELEASE(session);
            session = nil;
        }

        input = nil;
        opened_ = false;

        {
            std::lock_guard<std::mutex> lock(ctx.mtx);
            ctx.frame = Image();
            ctx.fresh = false;
        }
    }

    bool is_open() const {
        return opened_;
    }

    int width() const {
        return width_;
    }

    int height() const {
        return height_;
    }

    std::string error() const {
        return error_;
    }
};

// ----------------------------------------------------------------------------
// Stub camera implementation
// ----------------------------------------------------------------------------

#else

class Camera::Impl {
public:
    std::string error_ =
#if defined(__APPLE__)
        "macOS camera capture requires compiling this file as Objective-C++ "
        "with AVFoundation. For example, compile with -x objective-c++ -fobjc-arc "
        "and link -framework AVFoundation -framework CoreVideo -framework CoreMedia.";
#else
        "Camera capture is not implemented on this platform.";
#endif

    bool open(int, int, int) {
        return false;
    }

    bool open_path(const std::string&, int, int) {
        return false;
    }

    bool read(Image&) {
        return false;
    }

    void close() {
    }

    bool is_open() const {
        return false;
    }

    int width() const {
        return 0;
    }

    int height() const {
        return 0;
    }

    std::string error() const {
        return error_;
    }
};

#endif // camera backend

// ----------------------------------------------------------------------------
// Camera public methods
// ----------------------------------------------------------------------------

Camera::Camera() : impl_(new Impl()) {}

Camera::~Camera() = default;

bool Camera::open(int index, int width, int height) {
    return impl_->open(index, width, height);
}

bool Camera::open(const std::string& device, int width, int height) {
    return impl_->open_path(device, width, height);
}

bool Camera::read(Image& frame) {
    return impl_->read(frame);
}

void Camera::close() {
    impl_->close();
}

bool Camera::is_open() const {
    return impl_->is_open();
}

int Camera::width() const {
    return impl_->width();
}

int Camera::height() const {
    return impl_->height();
}

std::string Camera::error() const {
    return impl_->error();
}

} // namespace minicv

#endif // MINICV_IMPLEMENTATION