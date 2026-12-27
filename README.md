
minicv
#####
a vision library for accessing camera.

g++ -std=c++17 -O2 main.cpp -o cam -pthread


clang++ -std=c++17 -O2 -x objective-c++ -fobjc-arc camtest.cpp -o camtest -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation

clang++ -std=c++17 -O2 -x objective-c++ -fobjc-arc  -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation main.cpp -o cam


For macOS, if you use CMake, you may want to rename the implementation file to .mm, for example:

// main.mm
#define MINICV_IMPLEMENTATION
#include "minicv.h"

clang++ -std=c++17 -O2 main.mm -o cam \
  -framework AVFoundation -framework CoreVideo -framework CoreMedia -framework Foundation



On Linux, your user may need permission to access /dev/video0, for example by being in the video group.
On macOS, camera permission is required. For a bundled app, add NSCameraUsageDescription to Info.plist. For a terminal executable, macOS may still require permission for the terminal app.
This currently avoids MJPG decoding. Many webcams output MJPG by default, but Linux V4L2 often also supports YUYV. If your camera only provides MJPG, you would need to add a JPEG decoder, for example by embedding stb_image.h.
Windows is currently a stub. If you want, the next step would be adding a Media Foundation backend.