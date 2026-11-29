// Weightless contract for --bg-full-frame.
//
// Fixture is 1024x736 (the non-square size WarpForm hit): opaque white canvas,
// subject rectangle [211,640) x [97,480) in RGB (180,40,20). The threshold matte
// (min(RGB) < 232) is 1 on that rectangle and 0 everywhere else.
//
// Default threshold_cutout is the historical square bbox crop:
//   span = max(639-211, 479-97) = 428
//   half = (int)((428/2 + 1) * 1.10f) = 236
//   side = 472
// tests/bg_full_frame_cli.sh locks the same 472 for the CLI's --bg-only output.
//
//   trellis-test-bg-full-frame
//   trellis-test-bg-full-frame write <png>
//   trellis-test-bg-full-frame check <src.png> <cutout.png>
#include "preprocess.h"
#include "stb_image.h"
#include "stb_image_write.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kW = 1024;
constexpr int kH = 736;
constexpr int kX0 = 211, kY0 = 97, kX1 = 640, kY1 = 480;
constexpr int kCrop = 472;

bool is_subject(int x, int y) {
    return x >= kX0 && x < kX1 && y >= kY0 && y < kY1;
}

std::vector<unsigned char> make_fixture() {
    std::vector<unsigned char> rgba((size_t)kW * kH * 4, 255);
    for (int y = kY0; y < kY1; ++y) {
        for (int x = kX0; x < kX1; ++x) {
            const size_t i = ((size_t)y * kW + x) * 4;
            rgba[i + 0] = 180;
            rgba[i + 1] = 40;
            rgba[i + 2] = 20;
            rgba[i + 3] = 255;
        }
    }
    return rgba;
}

int check_full(const std::vector<unsigned char>& src, int sw, int sh,
               const std::vector<unsigned char>& cut, int cw, int ch) {
    if (sw != kW || sh != kH) {
        std::fprintf(stderr, "source is %dx%d, expected %dx%d\n", sw, sh, kW, kH);
        return 1;
    }
    if (cw != sw || ch != sh) {
        std::fprintf(stderr, "cutout is %dx%d, source is %dx%d\n", cw, ch, sw, sh);
        return 1;
    }
    if (src.size() != (size_t)sw * sh * 4 || cut.size() != src.size()) {
        std::fprintf(stderr, "RGBA size mismatch: src %zu cut %zu\n", src.size(), cut.size());
        return 1;
    }
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            const size_t i = ((size_t)y * sw + x) * 4;
            const unsigned char ea = is_subject(x, y) ? 255 : 0;
            if (cut[i] != src[i] || cut[i + 1] != src[i + 1] || cut[i + 2] != src[i + 2] ||
                cut[i + 3] != ea) {
                std::fprintf(stderr,
                             "mismatch at (%d,%d): cutout %u %u %u %u, source rgb %u %u %u, "
                             "expected alpha %u (%s)\n",
                             x, y, cut[i], cut[i + 1], cut[i + 2], cut[i + 3],
                             src[i], src[i + 1], src[i + 2], ea,
                             is_subject(x, y) ? "subject" : "background");
                return 1;
            }
        }
    }
    return 0;
}

std::vector<unsigned char> load_rgba(const char* path, int& w, int& h) {
    int ch = 0;
    unsigned char* img = stbi_load(path, &w, &h, &ch, 4);
    if (!img) {
        std::fprintf(stderr, "cannot load %s\n", path);
        w = h = 0;
        return {};
    }
    std::vector<unsigned char> out(img, img + (size_t)w * h * 4);
    stbi_image_free(img);
    return out;
}

int write_fixture(const char* path) {
    const std::vector<unsigned char> rgba = make_fixture();
    if (!stbi_write_png(path, kW, kH, 4, rgba.data(), kW * 4)) {
        std::fprintf(stderr, "failed to write %s\n", path);
        return 1;
    }
    std::printf("wrote %s (%dx%d)\n", path, kW, kH);
    return 0;
}

int check_files(const char* src_path, const char* cut_path) {
    int sw = 0, sh = 0, cw = 0, ch = 0;
    const std::vector<unsigned char> src = load_rgba(src_path, sw, sh);
    const std::vector<unsigned char> cut = load_rgba(cut_path, cw, ch);
    if (src.empty() || cut.empty()) return 1;
    if (check_full(src, sw, sh, cut, cw, ch)) return 1;
    std::printf("PASS: %s is %dx%d and alpha matches the subject in %s\n",
                cut_path, cw, ch, src_path);
    return 0;
}

int self_test() {
    const char* path = "/tmp/trellis-bg-full-frame.png";
    const std::vector<unsigned char> src = make_fixture();
    if (!stbi_write_png(path, kW, kH, 4, src.data(), kW * 4)) {
        std::fprintf(stderr, "failed to write %s\n", path);
        return 1;
    }

    int w = 0, h = 0;
    const std::vector<unsigned char> full = trellis::threshold_full_frame(path, w, h);
    if (check_full(src, kW, kH, full, w, h)) {
        std::remove(path);
        return 1;
    }

    int sz = 0;
    const std::vector<unsigned char> crop = trellis::threshold_cutout(path, sz);

    // The CLI asks for both outputs in one matte pass when --bg-full-frame is
    // combined with --dump-bg on a real generation.
    std::vector<unsigned char> square, both;
    int side = 0, bw = 0, bh = 0;
    const bool both_ok = trellis::background_cutouts(
        path, false, nullptr, 0, true, square, side, true, both, bw, bh);
    std::remove(path);
    if (!both_ok || check_full(src, kW, kH, both, bw, bh) || side != kCrop ||
        square.size() != (size_t)kCrop * kCrop * 4) {
        std::fprintf(stderr, "background_cutouts did not return both the %dx%d frame and the %d crop\n",
                     kW, kH, kCrop);
        return 1;
    }
    if (sz != kCrop || crop.size() != (size_t)kCrop * kCrop * 4) {
        std::fprintf(stderr, "default crop changed: got %d (%zu bytes), expected %dx%d\n",
                     sz, crop.size(), kCrop, kCrop);
        return 1;
    }
    // Corner of this fixture's crop is background, so the historical path stores
    // premultiplied black. Full-frame stores the original white with alpha 0.
    if (crop[0] != 0 || crop[1] != 0 || crop[2] != 0 || crop[3] != 0) {
        std::fprintf(stderr, "default crop no longer premultiplies background (rgba %u %u %u %u)\n",
                     crop[0], crop[1], crop[2], crop[3]);
        return 1;
    }
    std::printf("PASS: full frame %dx%d RGBA, alpha aligned, default crop %dx%d\n",
                w, h, sz, sz);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 1) return self_test();
    if (argc == 3 && std::strcmp(argv[1], "write") == 0) return write_fixture(argv[2]);
    if (argc == 4 && std::strcmp(argv[1], "check") == 0) return check_files(argv[2], argv[3]);
    std::fprintf(stderr,
                 "usage: %s\n       %s write <png>\n       %s check <src.png> <cutout.png>\n",
                 argv[0], argv[0], argv[0]);
    return 2;
}
