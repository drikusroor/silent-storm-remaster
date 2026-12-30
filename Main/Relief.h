#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Optional linear R8 sidecars. 128 is the original surface, 255 is the top.
// S2H1 (regular) or S2R1 (wheel tracks): magic, little-endian uint16 width and height, float depth / tile
// width, then all mip levels, tightly packed down to and including 1x1.
namespace S2Relief {
inline int DiffuseID(int resourceID) { return resourceID & ~0x01000000; }

inline int Quality() {
#if defined(__ANDROID__)
    return 0;
#else
    static const int quality = [] {
        const char* value = std::getenv("S2_RELIEF");
        if (!value) return 1;
        // Old prototype launchers used 2 for the self-shadowing variant.
        return (!std::strcmp(value, "1") || !std::strcmp(value, "2")) ? 1 : 0;
    }();
    return quality;
#endif
}

inline unsigned MipBytes(unsigned w, unsigned h) {
    unsigned size = 0;
    while (w > 1 || h > 1) {
        size += w * h;
        if (w > 1) w /= 2;
        if (h > 1) h /= 2;
    }
    return size + 1;
}

struct Map {
    float depth = 0;
    bool terrainPatch = false;
    bool tracks = false;
    std::vector<unsigned char> pixels;

    bool Read(FILE* file, unsigned width, unsigned height) {
        return ReadData([file](void* dest, unsigned size, bool last) {
            return file && std::fread(dest, 1, size, file) == size &&
                (!last || (std::fgetc(file) == EOF && !std::ferror(file)));
        }, width, height);
    }

    template<class Reader>
    bool ReadData(Reader read, unsigned width, unsigned height) {
        pixels.clear();
        terrainPatch = false;
        tracks = false;
        depth = 0;
        unsigned char header[12];
        if (!read(header, sizeof(header), false)) return false;
        const bool road = std::memcmp(header, "S2R1", 4) == 0;
        if (!road && std::memcmp(header, "S2H1", 4) != 0) return false;
        const unsigned w = header[4] + 256u * header[5], h = header[6] + 256u * header[7];
        float scale;
        std::memcpy(&scale, header + 8, 4);
        if (!w || !h || w > 4096 || h > 4096 || (w & (w-1)) || (h & (h-1)) ||
            width != w || height != h || !(scale > 0 && scale <= 0.1f)) return false;
        pixels.resize(MipBytes(w,h));
        if (!read(pixels.data(), static_cast<unsigned>(pixels.size()), true)) {
            pixels.clear();
            return false;
        }
        depth = scale;
        tracks = road;
        return true;
    }

    void FinishTerrain(unsigned size) {
        terrainPatch = true;
        // A projected road can have an entirely transparent corner or be
        // covered by a later layer. Leave these patches on the original shader.
        bool flat = true;
        for (auto v : pixels) if (v != 128) { flat = false; break; }
        if (flat) {
            pixels.clear();
            return;
        }
        pixels.resize(MipBytes(size,size));
        unsigned char* src = pixels.data();
        for (; size > 1; size /= 2) {
            unsigned char* dst = src + size*size;
            for (unsigned y = 0; y < size; y += 2)
                for (unsigned x = 0; x < size; x += 2) {
                    const unsigned char* p = src + y*size + x;
                    *dst++ = (p[0] + p[1] + p[size] + p[size+1] + 2) / 4;
                }
            src += size*size;
        }
    }
};
} // namespace S2Relief
