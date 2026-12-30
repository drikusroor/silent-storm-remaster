#pragma once
#include <cstdlib>
#include <cstring>

namespace S2Grass {
inline bool Enabled() {
#if defined(__ANDROID__)
    return false;
#else
    static const bool enabled = []{
        const char* value = std::getenv("S2_GRASS");
        return !value || std::strcmp(value, "1") == 0;
    }();
    return enabled;
#endif
}

// Only use the reviewed grass sheets, never hay bales or arbitrary mod layers.
inline bool Sheet(int id) { return id == 1906 || id == 1978 || id == 2599; }

// Only add shoots from complete UV cells. The older 6x6 reference to the
// 4x4 flower sheet cuts stems across cells. Keep all authored blades intact.
inline unsigned ShootLimit(int id, int side) {
    if (!Sheet(id)) return 0;
    if (id == 2599) return side == 4 ? 1u : 0u;
    return side == (id == 1978 ? 2 : 4) ? 3u : 0u;
}

// Each base blade gets its own sequence. Generating new shoots must not move
// the authored ones, alter the painted spot texture or advance the game RNG.
inline unsigned Mix(unsigned key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    return key ^ (key >> 16);
}
inline float Unit(unsigned key) { return (Mix(key) >> 8) * (1.f / 16777216.f); }
inline float Fade(float projected, float order) {
    float x = (projected - 0.045f - 0.062f*order) / 0.08f;
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    return x*x*(3-2*x);
}
}
