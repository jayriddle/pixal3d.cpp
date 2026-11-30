#include "preprocess.h"
#include "birefnet.h"
#include "trellis_model.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

namespace trellis {

std::vector<float> normalize_cutout(const std::vector<unsigned char>& rgb, int sz, int S) {
    const size_t pixels = (size_t)sz * sz;
    const int channels = rgb.size() == pixels * 4 ? 4 : 3;
    if (sz <= 0 || S <= 0 || rgb.size() != pixels * channels) return {};
    std::vector<unsigned char> rs((size_t)S*S*channels);
    stbir_resize_uint8(rgb.data(), sz, sz, 0, rs.data(), S, S, 0, channels);
    const float mean[3] = {0.485f,0.456f,0.406f}, std[3] = {0.229f,0.224f,0.225f};
    std::vector<float> out((size_t)3*S*S);
    for (int c = 0; c < 3; ++c) for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) {
        float v = rs[((size_t)y*S + x)*channels + c] / 255.0f;
        out[((size_t)c*S + y)*S + x] = (v - mean[c]) / std[c];
    }
    return out;
}

// alpha [W*H] (>0.8 = foreground) -> bbox crop (10% margin) + premultiplied square RGBA uint8.
static std::vector<unsigned char> alpha_to_cutout(const unsigned char* rgba, int W, int H,
                                                  const std::vector<float>& alpha, int& sz) {
    int xmin = W, ymin = H, xmax = -1, ymax = -1;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
        if (alpha[(size_t)y*W + x] > 0.8f) { xmin=std::min(xmin,x); ymin=std::min(ymin,y); xmax=std::max(xmax,x); ymax=std::max(ymax,y); }
    if (xmax < 0) { xmin=0; ymin=0; xmax=W-1; ymax=H-1; }
    int cx=(xmin+xmax)/2, cy=(ymin+ymax)/2;
    int half=(int)((std::max(xmax-xmin, ymax-ymin)/2 + 1) * 1.10f);
    sz = 2*half;
    std::vector<unsigned char> crop((size_t)sz*sz*4, 0);
    for (int y = 0; y < sz; ++y) for (int x = 0; x < sz; ++x) {
        int sx=cx-half+x, sy=cy-half+y;
        if (sx<0||sy<0||sx>=W||sy>=H) continue;
        float a = std::clamp(alpha[(size_t)sy*W + sx], 0.0f, 1.0f);
        const size_t dst = ((size_t)y*sz + x)*4;
        for (int c = 0; c < 3; ++c) crop[dst + c] = (unsigned char)(rgba[((size_t)sy*W + sx)*4 + c] * a);
        crop[dst + 3] = (unsigned char)std::lround(255.0f * a);
    }
    return crop;
}

bool image_has_alpha(const std::string& path) {
    int W, H, ch;
    unsigned char* img = stbi_load(path.c_str(), &W, &H, &ch, 4);
    if (!img) return false;
    bool has_alpha = false;
    for (size_t i = 0; i < (size_t)W * H; ++i) if (img[4*i+3] < 250) { has_alpha = true; break; }
    stbi_image_free(img);
    return has_alpha;
}

// alpha: use existing alpha if the image has one and isn't all opaque; else white-bg removal.
static bool rgba_has_alpha(const unsigned char* rgba, int W, int H) {
    for (size_t i = 0; i < (size_t)W * H; ++i) if (rgba[4*i+3] < 250) return true;
    return false;
}

static std::vector<float> threshold_alpha(const unsigned char* rgba, int W, int H, bool has_alpha) {
    std::vector<float> alpha((size_t)W * H);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        if (has_alpha) alpha[i] = rgba[4*i+3] / 255.0f;
        else { int mn = std::min({rgba[4*i], rgba[4*i+1], rgba[4*i+2]}); alpha[i] = mn < 232 ? 1.0f : 0.0f; }
    }
    return alpha;
}

// BiRefNet is evaluated at its fixed square size, but its matte is resized
// back to the source dimensions before cropping or full-frame compositing.
// Applying it to the 1024x1024 inference image would permanently squash non-square inputs.
static bool birefnet_alpha(const unsigned char* rgba, int W, int H, const Model& bm, int gpu,
                           std::vector<float>& alpha) {
    const int R = 1024;
    std::vector<unsigned char> r1024((size_t)R*R*4);
    stbir_resize_uint8(rgba, W, H, 0, r1024.data(), R, R, 0, 4);
    const float mean[3] = {0.485f,0.456f,0.406f}, std[3] = {0.229f,0.224f,0.225f};
    std::vector<float> chw((size_t)3*R*R);
    for (int c = 0; c < 3; ++c) for (int i = 0; i < R*R; ++i)
        chw[(size_t)c*R*R + i] = (r1024[(size_t)i*4 + c] / 255.0f - mean[c]) / std[c];
    std::vector<float> logits = birefnet_matte(bm, chw, gpu);   // [R*R]
    std::vector<float> alpha1024((size_t)R*R);
    for (size_t i = 0; i < alpha1024.size(); ++i) alpha1024[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    alpha.resize((size_t)W*H);
    return stbir_resize_float(alpha1024.data(), R, R, 0, alpha.data(), W, H, 0, 1) != 0;
}

// Straight RGBA at the source resolution. RGB is copied byte-for-byte. When the
// matte is the image's own alpha, that byte is copied too; otherwise alpha is
// the float matte quantized onto these same pixels. No crop, no resize, no premultiply.
static std::vector<unsigned char> alpha_to_full_frame(const unsigned char* rgba, int W, int H,
                                                      const std::vector<float>& alpha,
                                                      bool keep_src_alpha) {
    std::vector<unsigned char> out((size_t)W * H * 4);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        out[4*i + 0] = rgba[4*i + 0];
        out[4*i + 1] = rgba[4*i + 1];
        out[4*i + 2] = rgba[4*i + 2];
        if (keep_src_alpha) {
            out[4*i + 3] = rgba[4*i + 3];
        } else {
            float a = std::clamp(alpha[i], 0.0f, 1.0f);
            out[4*i + 3] = (unsigned char)std::lround(255.0f * a);
        }
    }
    return out;
}

static void clear_cutout_sizes(bool want_square, int& square_sz, bool want_full, int& full_w, int& full_h) {
    if (want_square) square_sz = 0;
    if (want_full) { full_w = 0; full_h = 0; }
}

bool background_cutouts(const std::string& path, bool use_birefnet, const Model* bm, int gpu,
                        bool want_square, std::vector<unsigned char>& square, int& square_sz,
                        bool want_full, std::vector<unsigned char>& full, int& full_w, int& full_h) {
    const char* tag = use_birefnet ? "birefnet_cutout" : "preprocess";
    int W = 0, H = 0, ch = 0;
    unsigned char* img = stbi_load(path.c_str(), &W, &H, &ch, 4);
    if (!img || W <= 0 || H <= 0) {
        fprintf(stderr, "%s: cannot load %s\n", tag, path.c_str());
        if (img) stbi_image_free(img);
        clear_cutout_sizes(want_square, square_sz, want_full, full_w, full_h);
        return false;
    }
    std::vector<float> alpha;
    bool keep_src_alpha = false;
    if (use_birefnet) {
        if (!bm) {
            fprintf(stderr, "birefnet_cutout: model not loaded\n");
            stbi_image_free(img);
            clear_cutout_sizes(want_square, square_sz, want_full, full_w, full_h);
            return false;
        }
        if (!birefnet_alpha(img, W, H, *bm, gpu, alpha)) {
            stbi_image_free(img);
            clear_cutout_sizes(want_square, square_sz, want_full, full_w, full_h);
            return false;
        }
    } else {
        keep_src_alpha = rgba_has_alpha(img, W, H);
        alpha = threshold_alpha(img, W, H, keep_src_alpha);
    }
    if (want_square) square = alpha_to_cutout(img, W, H, alpha, square_sz);
    else square_sz = 0;
    if (want_full) {
        full = alpha_to_full_frame(img, W, H, alpha, keep_src_alpha);
        full_w = W;
        full_h = H;
    } else {
        full.clear();
        full_w = 0;
        full_h = 0;
    }
    stbi_image_free(img);
    return true;
}

std::vector<unsigned char> threshold_cutout(const std::string& path, int& sz) {
    std::vector<unsigned char> square, full;
    int fw = 0, fh = 0;
    if (!background_cutouts(path, false, nullptr, 0, true, square, sz, false, full, fw, fh)) {
        sz = 0;
        return {};
    }
    return square;
}

std::vector<unsigned char> threshold_full_frame(const std::string& path, int& w, int& h) {
    std::vector<unsigned char> square, full;
    int sz = 0;
    if (!background_cutouts(path, false, nullptr, 0, false, square, sz, true, full, w, h)) {
        w = h = 0;
        return {};
    }
    return full;
}

std::vector<float> preprocess_image(const std::string& path, int S) {
    int sz;
    std::vector<unsigned char> crop = threshold_cutout(path, sz);
    if (crop.empty()) return {};
    return normalize_cutout(crop, sz, S);
}

std::vector<unsigned char> birefnet_cutout(const std::string& path, const Model& bm, int gpu, int& sz) {
    std::vector<unsigned char> square, full;
    int fw = 0, fh = 0;
    if (!background_cutouts(path, true, &bm, gpu, true, square, sz, false, full, fw, fh)) {
        sz = 0;
        return {};
    }
    return square;
}

std::vector<unsigned char> birefnet_full_frame(const std::string& path, const Model& bm, int gpu,
                                               int& w, int& h) {
    std::vector<unsigned char> square, full;
    int sz = 0;
    if (!background_cutouts(path, true, &bm, gpu, false, square, sz, true, full, w, h)) {
        w = h = 0;
        return {};
    }
    return full;
}

} // namespace trellis
