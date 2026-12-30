#pragma once

// Called after present, while no draw is using a temporary resource. Keep
// the normal DG retention window unless the texture pool needs headroom.
void TrimDGHistory(unsigned usedTextures, unsigned maxTextures);
