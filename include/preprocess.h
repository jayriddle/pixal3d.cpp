// Image preprocessing for TRELLIS.2: load -> white-bg removal -> square crop ->
// premultiply on black -> resize -> ImageNet normalize -> [3,S,S] torch CHW.
#pragma once
#include <vector>
#include <string>

namespace trellis {
struct Model;
// Returns [3*S*S] float in torch CHW order (== ggml [S,S,3,1]), or empty on failure.
std::vector<float> preprocess_image(const std::string& path, int S = 512);

// Non-neural background removal: existing alpha if present, else white-bg threshold;
// bbox-crop + premultiply on transparent black -> square RGBA uint8 cutout (size in `sz`).
std::vector<unsigned char> threshold_cutout(const std::string& path, int& sz);

// Same matte as threshold_cutout, composited onto the original canvas: `w` x `h` match
// the input, RGB bytes are copied unchanged, and alpha is the matte at those pixels.
// No bbox crop, no square resize, no premultiply.
std::vector<unsigned char> threshold_full_frame(const std::string& path, int& w, int& h);

// True when the image carries a real (not all-opaque) alpha channel, i.e. it is
// pre-matted and needs no background removal.
bool image_has_alpha(const std::string& path);

// BiRefNet background removal: run the matte, restore it to the source aspect ratio, then
// bbox-crop and premultiply -> square RGBA uint8 cutout
// (size returned in `sz`). bm = loaded birefnet model, gpu = device for the deform kernel.
std::vector<unsigned char> birefnet_cutout(const std::string& path, const Model& bm, int gpu, int& sz);

// Same BiRefNet matte as birefnet_cutout (1024 square inference, alpha resampled back
// onto the source grid) without the bbox crop. Output is source `w` x `h` RGBA,
// RGB copied unchanged, alpha the resampled matte. No premultiply.
std::vector<unsigned char> birefnet_full_frame(const std::string& path, const Model& bm, int gpu,
                                               int& w, int& h);

// One matte pass. `want_square` fills the historical premultiplied bbox crop (`square_sz`
// is its side). `want_full` fills the source-resolution straight RGBA (`full_w` x `full_h`).
// Either output may be skipped. `bm` is required only when `use_birefnet` is true.
bool background_cutouts(const std::string& path, bool use_birefnet, const Model* bm, int gpu,
                        bool want_square, std::vector<unsigned char>& square, int& square_sz,
                        bool want_full, std::vector<unsigned char>& full, int& full_w, int& full_h);

// Resize a square RGB/RGBA-uint8 cutout to SxS, ImageNet-normalize -> [3,S,S] torch CHW.
std::vector<float> normalize_cutout(const std::vector<unsigned char>& rgb, int sz, int S);
} // namespace trellis
