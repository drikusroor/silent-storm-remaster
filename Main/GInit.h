#ifndef __GInit_H_
#define __GInit_H_
#if _MSC_VER > 1000
#pragma once
#endif // _MSC_VER > 1000

namespace NGScene
{
const int N_MAX_SKY_TEXTURES = 4;
// Used by registration, menu reset and the renderer before a profile is loaded.
#if defined(__ANDROID__)
constexpr int DEFAULT_ANISOTROPY = 1;
constexpr int DEFAULT_ANTIALIASING = 0;
constexpr int DEFAULT_ANDROID_GRAPHICS = 1; // Low, with shadows and decals.
#else
constexpr int DEFAULT_ANISOTROPY = 16;
constexpr int DEFAULT_ANTIALIASING = 1; // FXAA
#endif
////////////////////////////////////////////////////////////////////////////////////////////////////
bool SetModeFromConfig( bool bRecreate = false );   // retail @0x1292e0 takes the gfx_recreate flag
void GetConfiguredVideoMode( int *pModeX, int *pModeY );   // WIDESCREEN (Sentinels-style "WxH" gfx_resolution)
bool CanRenderShadows();
bool CanCacheLighting();
bool CanCalcAmbient();
bool UsePrecisePointShadows();
int GetDepthTexResolution();
int GetCLSkyTexturesNumber();
int GetCLCubeResolution();
}
#endif
