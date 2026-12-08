// SPDX-License-Identifier: GPL-2.0-or-later
// spartanport: PNG pictures for the overlay (save list icons), decoded by FFmpeg to RGBA8.

#pragma once

#include <cstddef>
#include <vector>

namespace OrbisPng
{

/* A decoded picture: rgba holds width * height * 4 bytes, rows top to bottom. */
struct Image {
    int width = 0, height = 0;
    std::vector<unsigned char> rgba;
};

/* Decodes a PNG (up to 64 MiB, 4096 pixels a side); false, and `out` empty, when it is not one FFmpeg
 * can decode. */
bool DecodeRgba(const unsigned char *data, size_t size, Image &out);
/* Reads the file and decodes it; false when it is missing or bad. */
bool LoadRgba(const char *path, Image &out);

} // namespace OrbisPng
