#include "StdAfx.h"
#include "GParticleInfo.h"
#include "GParticleFormat.h"
#include "GGrass.h"
#include "GrassDetail.h"
#include "GResource.h"
#include "CrownNormals.h"
#include "../MiscDll/Commands.h"
#include "Bound.h"
#include "DG.h"
#include "GfxBuffers.h"
#include "GTexture.h"
#include "../Misc/BasicShare.h"
#include "../DBFormat/DataFormat.h"
#include <cstdio>
#include <cstdlib>

static CVec3 NormalizedDif( const CVec3 &a, const CVec3 &b ) { CVec3 d( a - b ); Normalize(&d); return d; }
////////////////////////////////////////////////////////////////////////////////////////////////////
namespace	NGScene
{
static float fRandomShifts[12] = { 0.02f, -0.05f, 0.07f, -0.12f, 0, 0.03f, 0.08f, -0.04f };
////////////////////////////////////////////////////////////////////////////////////////////////////
void GetTransparentTexturePlace( STransparentTexturePlace *pRes, NGfx::CTexture *pTex, float fMargin )
{
	NGfx::STexturePlaceInfo place;
	CObj<NGfx::CTexture> pHolder = NGfx::GetTextureContainer( pTex, &place );
	ASSERT( NGfx::HasSameContainer( NGfx::GetTransparentTextureCache(), pHolder ) );
	if ( !NGfx::HasSameContainer( NGfx::GetTransparentTextureCache(), pHolder ) )
	{
		memset( pRes, 0, sizeof(*pRes) );
		return;
	}
	float fU1 = 1.0f / place.size.x;
	float fV1 = 1.0f / place.size.y;
	float fUStart = ( place.place.x1 + fMargin ) * fU1;
	float fVStart = ( place.place.y1 + fMargin ) * fV1;
	float fUFinish = ( place.place.x2 - fMargin ) * fU1;
	float fVFinish = ( place.place.y2 - fMargin ) * fV1;
	NGfx::CalcTexCoords( &pRes->vUVs[0], fUStart, fVStart );//fVFinish );
	NGfx::CalcTexCoords( &pRes->vUVs[1], fUFinish, fVStart );//fVFinish );
	NGfx::CalcTexCoords( &pRes->vUVs[2], fUFinish, fVFinish );//fVStart );
	NGfx::CalcTexCoords( &pRes->vUVs[3], fUStart, fVFinish );//fVStart );
}
////////////////////////////////////////////////////////////////////////////////////////////////////
static void GetGrassTexturePlace( vector<STransparentTexturePlace> *pRes, int nGrass, NGfx::CTexture *pTex )
{
	STransparentTexturePlace toSplit;
	// Steam 0x541185: split the whole sheet, then inset each grass cell.
	GetTransparentTexturePlace( &toSplit, pTex, 0 );
	NGfx::STexturePlaceInfo place;
	CObj<NGfx::CTexture> pHolder = NGfx::GetTextureContainer( pTex, &place );
	NGfx::SShortTextureUV margin;
	NGfx::CalcTexCoords( &margin, 0.5f / place.size.x, 0.5f / place.size.y );
	int nUStart = toSplit.vUVs[0].nU;
	int nUSize = toSplit.vUVs[1].nU - nUStart;
	int nVStart = toSplit.vUVs[0].nV;
	int nVSize = toSplit.vUVs[2].nV - nVStart;
	CTPoint<int> uvShift[4];
	ASSERT( nGrass > 0 );
	int nElSizeU = nUSize / nGrass;
	int nElSizeV = nVSize / nGrass;
	uvShift[0] = CTPoint<int>( margin.nU, nElSizeV - margin.nV );
	uvShift[1] = CTPoint<int>( nElSizeU - margin.nU, nElSizeV - margin.nV );
	uvShift[2] = CTPoint<int>( nElSizeU - margin.nU, margin.nV );
	uvShift[3] = CTPoint<int>( margin.nU, margin.nV );
	pRes->resize( nGrass * nGrass );
	for ( int k = 0; k < pRes->size(); ++k )
	{
		int nCornerU  = (k % nGrass) * nElSizeU;
		int nCornerV  = (k / nGrass) * nElSizeV;
		STransparentTexturePlace &res = (*pRes)[k];
		for ( int i = 0; i < 4; ++i )
		{
			int nU = nCornerU + uvShift[i].x;
			int nV = nVSize - ( nCornerV + uvShift[i].y );
			res.vUVs[i].nU = nUStart + nU;
			res.vUVs[i].nV = nVStart + nV;
		}
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
static void InitTexturePlaces( vector<STransparentTexturePlace> *pRes, 
	const vector<CObj<CPtrFuncBase<NGfx::CTexture> > > &tex )
{
	for ( int k = 0; k < pRes->size(); ++k )
	{
		CDGPtr<CPtrFuncBase<NGfx::CTexture> > pTex( tex[k] );
		if ( !IsValid( pTex ) )
			continue;
		pTex.Refresh();
		GetTransparentTexturePlace( &(*pRes)[k], pTex->GetValue() );
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
// rain build: like the above but also writes a per-entry validity flag (1=resolved, 0=skipped)
// so the rain renderer can gate each sprite without inspecting the place itself.
static void InitTexturePlaces( vector<STransparentTexturePlace> *pRes, vector<char> *pFlags,
	const vector<CObj<CPtrFuncBase<NGfx::CTexture> > > &tex )
{
	for ( int k = 0; k < pRes->size(); ++k )
	{
		CDGPtr<CPtrFuncBase<NGfx::CTexture> > pTex( tex[k] );
		if ( !IsValid( pTex ) )
		{
			(*pFlags)[k] = 0;
			continue;
		}
		(*pFlags)[k] = 1;
		pTex.Refresh();
		GetTransparentTexturePlace( &(*pRes)[k], pTex->GetValue() );
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
// CStandardParticleEffect
////////////////////////////////////////////////////////////////////////////////////////////////////
const int N_SIN_TABLE_PERIOD = 512;
const float F_SIN_TABLE_MULT = N_SIN_TABLE_PERIOD / FP_2PI;
static float fSinTable[ N_SIN_TABLE_PERIOD * 2];
struct SSinCosTableInit
{
	SSinCosTableInit()
	{
		for ( int k = 0; k < N_SIN_TABLE_PERIOD * 2 - 1; ++k )
			fSinTable[k] = sin ( k * FP_2PI / N_SIN_TABLE_PERIOD );
	}
} sinCosTable;
inline void FastSinCos( float fAngle, float *pfSin, float *pfCos )
{
	float fA = fAngle * F_SIN_TABLE_MULT;
	int n = Float2Int( fA - 0.5f );
	float fResidual = fA - n;
	n &= N_SIN_TABLE_PERIOD - 1;
	*pfSin = fSinTable[n] + ( fSinTable[n+1] - fSinTable[n] ) * fResidual;
	n += N_SIN_TABLE_PERIOD / 4;
	*pfCos = fSinTable[n] + ( fSinTable[n+1] - fSinTable[n] ) * fResidual;
}
bool CrownLightingEnabled()
{
#if defined(__ANDROID__)
	return false;
#else
	static const bool enabled = [] {
		const char *value = std::getenv( "S2_CROWNS" );
		return !value || (value[0] == '1' && value[1] == 0);
	}();
	return enabled;
#endif
}

externA5 CBasicShare<STextureKey, CFileTexture, STextureKeyHash> shareTextures;

void CStandardParticleEffect::InitCrown( int instanceID )
{
	crownInstance = instanceID;
	const NDb::CParticleInstance *instance = NDb::GetParticleInstance(instanceID);
	if ( !instance || !instance->pParticle )
		return;
	crownParticle = instance->pParticle->GetRecordID();
	crownSlots.resize( Min(int(textures.size()), NDb::CParticleInstance::N_CROWN_BUMPS) );

	static CResourceTracker resources("Textures");
	for ( int slot = 0; slot < crownSlots.size(); ++slot )
	{
		if ( !IsValid(instance->pTextures[slot]) )
			continue;
		SCrownSlot &s = crownSlots[slot];
		s.color = instance->pTextures[slot]->GetRecordID();
		s.normal = instance->crownBumpIDs[slot];
		if ( !s.normal )
		{
			s.normal = S2Crown::InheritedNormal( *instance, slot );
			s.inherited = s.normal != 0;
		}
		// The shader is calibrated to B_UK_Tree_00. An unsupported or missing
		// texture must never become a checkerboard or another slot's normal.
		const auto *map = s.normal == 699 ? NDb::GetTexture(s.normal) : nullptr;
		if ( map && map->nWidth == 64 && map->nHeight == 64 && !map->bIsDXT &&
			resources.DoesExist(s.normal) )
			s.texture = shareTextures.Get( STextureKey(s.normal, STextureKey::TK_TRANSPARENT) );
	}
}

void CStandardParticleEffect::ShadeCrown( const CParticlesInfo &info, const CVec3 &sun )
{
	// These effects have static centres, animated only by spinning the
	// billboards. Reuse the visibility factors across camera motion.
	if ( info.nParticles < 1 || info.nParticles > 768 )
		return;
	CVec3 local( sun * CVec3(transform._11, transform._21, transform._31),
		sun * CVec3(transform._12, transform._22, transform._32),
		sun * CVec3(transform._13, transform._23, transform._33) );
	if ( local * local < 1e-8f )
		return;
	Normalize( &local );
	const CVec3 change = local - cachedSun;
	if ( crownLight.size() == info.nParticles && change * change < 0.00001f )
		return;
	cachedSun = local;
	crownLight.assign( info.nParticles, CVec2(1,1) );
	vector<float> radius2( info.nParticles, 0 );
	for ( int i = 0; i < info.nParticles; ++i )
	{
		const SParticle &p = info.particles[i];
		if ( p.pos.nKeys != 1 || p.scale.nKeys != 1 || p.sprite.nKeys != 1 )
			return;
		const unsigned int slot = p.sprite.keys[0].value;
		if ( slot >= textures.size() || !IsValid(textures[slot]) )
			continue;
		const CVec2 &size = p.scale.keys[0].value;
		radius2[i] = 0.25f * fabs(size.x * size.y);
	}
	float total = 0;
	int count = 0;
	for ( int i = 0; i < info.nParticles; ++i )
	{
		if ( radius2[i] <= 0 ) continue;
		float sky = 0, blocked = 0;
		const CVec3 &centre = info.particles[i].pos.keys[0].value;
		for ( int j = 0; j < info.nParticles; ++j )
		{
			if ( i == j || radius2[j] <= 0 ) continue;
			const CVec3 offset = info.particles[j].pos.keys[0].value - centre;
			const float distance2 = offset * offset;
			const float h = offset * local;
			const float lateral2 = Max(0.0f, distance2 - h * h);
			const float spread = 0.48f * radius2[j] + 0.2f * radius2[i];
			if ( h > 0 && lateral2 < 6 * spread )
				blocked += radius2[j] / spread * expf(-lateral2 / spread);
			if ( offset.z > 0 && distance2 > 1e-8f )
				sky += radius2[j] / (distance2 + radius2[j]) * offset.z / sqrtf(distance2);
		}
		const float direct = expf(-0.32f * blocked);
		const float value = 0.30f + 0.35f * expf(-0.18f * sky) + 0.63f * direct;
		crownLight[i] = CVec2( value, direct );
		total += value;
		++count;
	}
	if ( count )
		for ( int i = 0; i < info.nParticles; ++i )
			if ( radius2[i] > 0 )
				crownLight[i].x = Clamp( crownLight[i].x * count / total, 0.60f, 1.38f );
}

static bool CrownMap( const CStandardParticleEffect::SCrownSlot &slot, STransparentTexturePlace *uv )
{
	if ( !IsValid(slot.texture) ) return false;
	CDGPtr<CPtrFuncBase<NGfx::CTexture> > tex( slot.texture );
	tex.Refresh();
	NGfx::CTexture *texture = tex->GetValue();
	NGfx::STexturePlaceInfo region;
	CObj<NGfx::CTexture> holder = NGfx::GetTextureContainer( texture, &region );
	if ( !IsValid(holder) || !NGfx::HasSameContainer(NGfx::GetTransparentTextureCache(), holder) ||
		region.place.x2 - region.place.x1 != 64 || region.place.y2 - region.place.y1 != 64 )
		return false;
	// The 64px normal is sampled through LOD 3 only. Inset half of that
	// level's texel to avoid a neighbouring diffuse rectangle.
	GetTransparentTexturePlace( uv, texture, 4.0f );
	return true;
}

static void CrownDirection( STransparentTexturePlace *place, const STransparentTexturePlace &uv,
	const CVec2 &sun, float sine, float cosine, const CVec2 &scale, float direct )
{
	// Double-sided leaves. Project sunlight into this rotated sprite's
	// tangent plane. Normal Y points against increasing texture V.
	const float x = (sun.x * cosine + sun.y * sine) * (scale.x < 0 ? -1 : 1);
	const float y = (sun.x * sine - sun.y * cosine) * (scale.y < 0 ? -1 : 1);
	const int sx = Clamp( Float2Int(15 * x * direct) + 16, 1, 31 );
	const int sy = Clamp( Float2Int(15 * y * direct) + 16, 1, 31 );
	for ( int j = 0; j < 4; ++j )
	{
		// D3DCOLOR is decoded as RGBA by the backend. Keep the 11-bit
		// coordinates intact, storing three low UV bits next to each direction.
		const unsigned u = uv.vUVs[j].nU, v = uv.vUVs[j].nV;
		place->crown[j] = ((u >> 3) << 16) | ((v >> 3) << 8) |
			((u & 7) << 5) | sx | ((((v & 7) << 5) | sy) << 24);
	}
}

static DWORD ShadeFoliage( DWORD color, float gain )
{
	const auto channel = [gain]( DWORD c ) -> DWORD {
		return Min(255, Float2Int( float(c & 255) * gain ));
	};
	return (color & 0xff000000u) | (channel(color >> 16) << 16) |
		(channel(color >> 8) << 8) | channel(color);
}


// Additional colour-pass sprites only on the reviewed Tree01, Tree02 and
// BigTree clouds. Lower density on Model1, never repair gaps in Model2.
static float CrownTwigDensity( int particle )
{
	switch ( particle )
	{
	case 74: case 89: case 115: return 0.44f;
	case 75: case 90: case 116: return 0.15f;
	default: return 0;
	}
}

static void AddCrownTwig( IParticleOutput *output, unsigned seed, float size, const CVec3 &pos,
	const CVec2 &scale, const CVec2 &pivot, float halfScale, float angle, DWORD color,
	STransparentTexturePlace place, const STransparentTexturePlace &normal, const CVec2 &sun, float direct )
{
	// Stable staggered thresholds in fractions of the viewport height. No
	// change to the original sprite or to the game RNG on a buffer replay.
	float projected = output->ProjectedScale(pos) * size;
	float fade = Clamp((projected - 0.032f - 0.021f*S2Grass::Unit(seed+1)) / 0.043f, 0.f, 1.f);
	fade = fade * fade * (3.f - 2.f * fade);
	DWORD alpha = DWORD((color >> 24) * fade * 0.82f + 0.5f);
	if ( !alpha ) return;

	// Anchor the new centre in world space. Keep the small leaf cluster
	// close to its surviving parent, even as the camera rotates.
	CVec3 offset( S2Grass::Unit(seed+2)-0.5f, S2Grass::Unit(seed+3)-0.5f, S2Grass::Unit(seed+4)-0.5f );
	CVec3 centre = pos + offset * (0.44f * size);
	float ratio = 0.35f + 0.13f*S2Grass::Unit(seed+5);
	float sine, cosine;
	FastSinCos( angle + (S2Grass::Unit(seed+6)-0.5f)*2.8f, &sine, &cosine );
	const auto &orientation = output->GetOrientationInfo();
	CVec3 quad[4];
	for ( int i = 0; i < 4; ++i )
	{
		float x = ((i == 1 || i == 2 ? 1.f : -1.f) - pivot.x) * scale.x * halfScale * ratio;
		float y = ((i > 1 ? 1.f : -1.f) - pivot.y) * scale.y * halfScale * ratio;
		quad[i] = centre + orientation.vBasic[0] * (cosine*x - sine*y)
			+ orientation.vBasic[1] * (sine*x + cosine*y);
	}
	CrownDirection( &place, normal, sun, sine, cosine, scale, direct );
	output->AddParticle( quad, (color & 0x00ffffffu) | (alpha << 24), place, centre * orientation.vDepth );
	static const bool trace = std::getenv("S2_CROWNS_TRACE") != nullptr;
	if ( trace )
	{
		static int remaining = 12;
		if ( remaining > 0 )
		{
			--remaining;
			std::fprintf(stderr, "[crowns] twig projected=%.3f fade=%.2f ratio=%.2f alpha=%u\n",
				projected, fade, ratio, unsigned(alpha) );
		}
	}
}

static void WrapParticlePosition( CVec3 *pPos, const CVec3 &center, const CVec2 &wrap )
{
	if ( wrap.x != 0 )
	{
		pPos->x += Float2Int( (center.x - pPos->x) / wrap.x ) * wrap.x;
		pPos->y += Float2Int( (center.y - pPos->y) / wrap.y ) * wrap.y;
	}
}
void CStandardParticleEffect::AddParticles( IParticleOutput *pRender )
{
	if ( !IsValid(pInfo) )
		return;
	pInfo.Refresh();
	CParticlesInfo *pParticles = pInfo->GetValue();
	if ( !pParticles )
		return;

	const SParticleOrientationInfo &orientation = pRender->GetOrientationInfo();
	vector<STransparentTexturePlace> texturePlaces( textures.size() );
	vector<char> texValid( textures.size() );
	InitTexturePlaces( &texturePlaces, &texValid, textures );
	const bool crown = crownInstance && pRender->crownSun * pRender->crownSun > 0;
	const float twigDensity = crown && NGlobal::GetVar("gfx_crown_twigs",1).GetInt() ?
		CrownTwigDensity(crownParticle) : 0;
	vector<STransparentTexturePlace> normals;
	vector<char> hasNormal;
	CVec2 sun(0,0);
	if ( crown )
	{
		ShadeCrown( *pParticles, pRender->crownSun );
		normals.resize( crownSlots.size() );
		hasNormal.resize( crownSlots.size() );
		for ( int i = 0; i < crownSlots.size(); ++i )
			hasNormal[i] = CrownMap( crownSlots[i], &normals[i] );
		sun = CVec2( pRender->crownSun * orientation.vBasic[0], pRender->crownSun * orientation.vBasic[1] );
	}
	// Retail 0x541472: repeat around the camera's intersection with the z=0 plane.
	CVec3 wrapCenter = orientation.vBasic[3];
	if ( vWrap.x != 0 && orientation.vBasic[2].z != 0 )
	{
		wrapCenter.x -= wrapCenter.z / orientation.vBasic[2].z * orientation.vBasic[2].x;
		wrapCenter.y -= wrapCenter.z / orientation.vBasic[2].z * orientation.vBasic[2].y;
	}

	int nCycleEnd = int( fEndCycle * pParticles->fFrameRate );
	for ( int nFrame = 0; nFrame < frames.size(); ++nFrame )
	{
		const SParticleFrame &frame = frames[nFrame];
		int nTime = int( frame.fT );
		vector<unsigned char> filtered;
		if ( IsValid(pFilter) )
		{
			// Retail 0x54157d..0x54177a filters world positions separately for each cycle.
			vector<CVec3> positions( pParticles->nParticles, CVec3(1, 1, 100000) );
			for ( int n = 0; n < pParticles->nParticles; ++n )
			{
				const SParticle &part = pParticles->particles[n];
				if ( nTime < part.nTStart || nTime >= part.nTEnd ||
					(!frame.bLastCycle && part.nTStart > nCycleEnd) )
					continue;
				part.pos.GetValue( frame.fT, &positions[n] );
				WrapParticlePosition( &positions[n], wrapCenter, vWrap );
				transform.RotateHVector( &positions[n], positions[n] );
			}
			pFilter->Filter( &positions, &filtered );
		}
		for ( int n = 0; n < pParticles->nParticles; ++n )
		{
			if ( !filtered.empty() && filtered[n] != 0 )
				continue;
			const SParticle &part = pParticles->particles[n];
			if ( nTime >= part.nTStart && nTime < part.nTEnd &&
				(frame.bLastCycle || part.nTStart <= nCycleEnd) )
			{
				const SParticleFrame &frame = frames[ nFrame ];

				CVec3 pos;
				float rot;	
				CVec2 scale;
				short sprite;
				unsigned int nSprite;
				DWORD dwColor;

				part.pos.GetValue( frame.fT, &pos );
				part.rot.GetValue( frame.fT, &rot );
				part.scale.GetValue( frame.fT, &scale );
				part.color.GetValue( frame.fT, &dwColor );
				part.sprite.GetValue( frame.fT, &sprite );
				nSprite = sprite;
				if ( nSprite >= textures.size() || !texValid[nSprite] )
					continue;

				WrapParticlePosition( &pos, wrapCenter, vWrap );
				transform.RotateHVector( &pos, pos );

				// geometry
				float fSin, fCos;
				FastSinCos( rot, &fSin, &fCos );
				//float fCos = cos(rot), fSin = sin(rot);

				//CVec2 v[4];
				float fHalfScale = fScale * 0.5f;
				float fScaleX = scale.x * fHalfScale, fScaleY = scale.y * fHalfScale;
				float fPivotX = - fScaleX * pivot.x, fPivotY = -fScaleY * pivot.y;
				float fTPivotX = fCos * fPivotX - fSin * fPivotY;
				float fTPivotY = fSin * fPivotX + fCos * fPivotY;
				float fTScaleXX = fCos * fScaleX;
				float fTScaleXY = fSin * fScaleX;
				float fTScaleYX = -fSin * fScaleY;
				float fTScaleYY = fCos * fScaleY;
				//v[0].x = fPivotX - fScaleX;  v[0].y = fPivotY - fScaleY;
				//v[1].x = fPivotX + fScaleX;  v[1].y = fPivotY - fScaleY;
				//v[2].x = fPivotX + fScaleX;  v[2].y = fPivotY + fScaleY;
				//v[3].x = fPivotX - fScaleX;  v[3].y = fPivotY + fScaleY;
				float fZShiftScale = fHalfScale * ( fabs(scale.x) + fabs(scale.y) );
				int nRnd = ( n * n + nFrame ) & 7, nRndStep = n|1;

				CVec3 vPos[4];
#define ONE_VERTEX( N, xx, yy )\
				{\
				float x = fTPivotX + xx * fTScaleXX + yy * fTScaleYX;\
				float y = fTPivotY + xx * fTScaleXY + yy * fTScaleYY;\
				float fDZ = fRandomShifts[ nRnd ] * fZShiftScale;\
				vPos[N].x = pos.x + x * orientation.vBasic[0].x + y * orientation.vBasic[1].x + fDZ * orientation.vBasic[2].x;\
				vPos[N].y = pos.y + x * orientation.vBasic[0].y + y * orientation.vBasic[1].y + fDZ * orientation.vBasic[2].y;\
				vPos[N].z = pos.z + x * orientation.vBasic[0].z + y * orientation.vBasic[1].z + fDZ * orientation.vBasic[2].z;\
				nRnd = ( nRnd + nRndStep ) & 7;\
				}
				ONE_VERTEX( 0, -1 , -1 )
				ONE_VERTEX( 1,  1 , -1 )
				ONE_VERTEX( 2,  1 ,  1 )
				ONE_VERTEX( 3, -1 ,  1 )
#undef ONE_VERTEX
				if ( crown && nSprite < crownSlots.size() )
				{
					const CVec2 lighting = n < crownLight.size() ? crownLight[n] : CVec2(1,1);
					dwColor = ShadeFoliage( dwColor, lighting.x );
					if ( hasNormal[nSprite] )
						CrownDirection( &texturePlaces[nSprite], normals[nSprite], sun, fSin, fCos, scale, lighting.y );
					SCrownSlot &s = crownSlots[nSprite];
					if ( !s.traced )
					{
						s.traced = !IsValid(s.texture) || hasNormal[nSprite];
						if ( std::getenv("S2_CROWNS_TRACE") )
							std::fprintf(stderr, "[crowns] instance=%d particle=%d slot=%u color=%d normal=%d source=%s active=%d sun=%.2f,%.2f shade=%.2f direct=%.2f\n",
								crownInstance, crownParticle, nSprite, s.color, s.normal,
								s.inherited ? "same-sprite" : s.normal ? "db" : "none",
								int(hasNormal[nSprite]), sun.x, sun.y, lighting.x, lighting.y );
					}
				}
				pRender->AddParticle( vPos, dwColor, texturePlaces[nSprite], pos * orientation.vDepth );
				if ( twigDensity > 0 && nSprite < hasNormal.size() && hasNormal[nSprite] )
				{
					unsigned seed = S2Grass::Mix(unsigned(crownParticle)*0x9e3779b9u ^ unsigned(n));
					if ( S2Grass::Unit(seed) < twigDensity )
					{
						const float size = fabsf(fScale) * Max(fabsf(scale.x), fabsf(scale.y));
						AddCrownTwig( pRender, seed, size, pos, scale, pivot, fHalfScale, rot, dwColor,
							texturePlaces[nSprite], normals[nSprite], sun, n < crownLight.size() ? crownLight[n].y : 1.f );
					}
				}
			}
		}
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
// CGrassParticleEffect
////////////////////////////////////////////////////////////////////////////////////////////////////
void CGrassParticleEffect::AddParticles( IParticleOutput *pRender )
{
	const SParticleOrientationInfo &orientation = pRender->GetOrientationInfo();
	vector<STransparentTexturePlace> texturePlaces( textures.size() );
	if ( nGrassSize )
	{
		ASSERT( textures.size() == 1 );
		if ( textures.empty() )
			return;
		CDGPtr<CPtrFuncBase<NGfx::CTexture> > pTex( textures[0] );
		if ( !IsValid( pTex ) )
			return;
		pTex.Refresh();
		GetGrassTexturePlace( &texturePlaces, nGrassSize, pTex->GetValue() );
	}
	const int original = baseCount < 0 ? int(positions.size()) : baseCount;
	const bool detail = original < int(positions.size()) && pRender->projectionY > 0 && HDDetailAvailable() &&
		NGlobal::GetVar("gfx_grass_detail",1).GetInt() != 0;
	int added = 0;
	for ( int nParticle = 0; nParticle < (detail ? int(positions.size()) : original); ++nParticle )
	{
		const bool shoot = nParticle >= original;
		CVec3 pos = positions[ nParticle ];
		float rot = 0;
		int nSprite;
		unsigned int nSeed;
		std::memcpy(&nSeed, &pos.x, sizeof(nSeed));
		nSeed ^= unsigned(nParticle) * 713u;
		float fade = 1.f;
		if ( shoot )
		{
			nSeed = S2Grass::Mix(nSeed);
			fade = S2Grass::Fade(pRender->ProjectedScale(pos),S2Grass::Unit(nSeed));
			if ( fade < 0.015f ) continue;
			rot = (S2Grass::Unit(nSeed+1)-0.5f)*0.43f;
			++added;
		}

		float fRandom = GetPseudoRandomForBlade( nParticle );
		float fAmp = waveAmps[ nParticle ];
		if ( fAmp > 0 )
			rot += fAmp * sin( fRandom * FP_2PI + fTEffect * (5 + fRandom * 10) );
		nSprite = (int)( nSeed % (nGrassSize * nGrassSize ) );
		//nSprite = (int)( random.Get() & 0xffffff ) % (nGrassSize * nGrassSize );

		// geometry
		float fCos = cos(rot);
		float fSin = sin(rot);

		CVec2 v[4];
		float fHalfScale = 0.5f * ( 1 - fRandom * fScaleRange );
		if ( shoot ) fHalfScale *= (0.50f + 0.30f*S2Grass::Unit(nSeed+2)) * (0.70f + 0.30f*fade);
		v[0] = fHalfScale * CVec2( - fXPivot - 1, - fYPivot - 1 );
		v[1] = fHalfScale * CVec2( - fXPivot + 1, - fYPivot - 1 );
		v[2] = fHalfScale * CVec2( - fXPivot + 1, - fYPivot + 1 );
		v[3] = fHalfScale * CVec2( - fXPivot - 1, - fYPivot + 1 );

		CVec3 dir = pos - orientation.vBasic[3];
		float fCamDist = dir * orientation.vBasic[2];
		if ( fabsf(fCamDist) < 0.0001f ) continue;
		CVec3 vPos[4];
		for ( int i = 0; i < 4; ++i )
		{
			float x = v[i].x * scale.x, y = v[i].y * scale.y;
			float xrot = fCos * x - fSin * y;
			float yrot = fSin * x + fCos * y;
			vPos[i] = dir + xrot * orientation.vBasic[0] + yrot * orientation.vBasic[1];
			vPos[i] *= (fCamDist - yrot) / fCamDist;
			vPos[i] += orientation.vBasic[3];
		}
		DWORD dwColor = colors[nParticle].color | 0xff000000; // set alpha to 1
		if ( shoot ) dwColor = (dwColor & 0x00ffffff) | (DWORD(244.f*fade+0.5f)<<24);
		pRender->AddParticle( vPos, dwColor, texturePlaces[nSprite], pos * orientation.vDepth );
	}
	if ( detail && std::getenv("S2_GRASS_TRACE") && original )
	{
		static unsigned count = 0;
		if ( count++ < 12 || count % 300 == 0 )
			std::fprintf(stderr, "Grass base=%d extra=%d max=%d zoom=%.4f\n",original,added,
				int(positions.size())-original,pRender->ProjectedScale(positions[0]));
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
// CExplosionParticleEffect
////////////////////////////////////////////////////////////////////////////////////////////////////
void CExplosionParticleEffect::AddParticles( IParticleOutput *pRender )
{
	if ( !IsValid(pInfo) )
		return;
	pInfo.Refresh();
	if ( !pInfo->GetValue() )
		return;
	const SParticleOrientationInfo &orientation = pRender->GetOrientationInfo();
	vector<STransparentTexturePlace> texturePlaces( textures.size() );
	InitTexturePlaces( &texturePlaces, textures );
	const SParticle &part = pInfo->GetValue()->particles[0];
	for ( int nParticle = 0; nParticle < positions.size(); ++nParticle )
	{
		CVec3 pos;
		float rot;	
		CVec2 scale;
		short sprite;
		DWORD dwColor;

		float fTime = fTimes[nParticle];
		part.pos.GetValue( fTime, &pos );
		part.rot.GetValue( fTime, &rot );
		part.scale.GetValue( fTime, &scale );
		part.color.GetValue( fTime, &dwColor );
		part.sprite.GetValue( fTime, &sprite );

		pos += positions[nParticle];

		// geometry
		float fCos = cos(rot);
		float fSin = sin(rot);

		CVec2 v[4];
		float fHalfScale = 0.5f;
		v[0] = fHalfScale * CVec2( - pivot.x - 1, - pivot.y - 1 );
		v[1] = fHalfScale * CVec2( - pivot.x + 1, - pivot.y - 1 );
		v[2] = fHalfScale * CVec2( - pivot.x + 1, - pivot.y + 1 );
		v[3] = fHalfScale * CVec2( - pivot.x - 1, - pivot.y + 1 );

		CVec3 vPos[4];
		for ( int i = 0; i < 4; ++i )
		{
			int nRnd = ( nParticle * nParticle + (nParticle|1) * i ) & 7;
			float x = v[i].x * scale.x, y = v[i].y * scale.y;
			float xrot = fCos * x - fSin * y;
			float yrot = fSin * x + fCos * y;
			vPos[i] = pos + xrot * orientation.vBasic[0] + yrot * orientation.vBasic[1] + fRandomShifts[ nRnd ] * orientation.vBasic[2];
		}
		pRender->AddParticle( vPos, dwColor, texturePlaces[sprite], pos * orientation.vDepth );
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
// CRainParticleEffect
////////////////////////////////////////////////////////////////////////////////////////////////////
void CRainParticleEffect::AddParticles( IParticleOutput *pRender )
{
	const float FP_DROP_W = 0.033f;		// streak half-width
	const float FP_DROP_H = 1.75f;		// streak length along the fall direction
	const SParticleOrientationInfo &orientation = pRender->GetOrientationInfo();
	vector<STransparentTexturePlace> texturePlaces( textures.size() );
	vector<char> texValid( textures.size() );
	InitTexturePlaces( &texturePlaces, &texValid, textures );
	for ( int nParticle = 0; nParticle < positions.size(); ++nParticle )
	{
		const CVec3 &pos = positions[nParticle];
		CVec3 dif = pos - orientation.vBasic[3];				// pos - camera
		if ( dif * orientation.vDepth < 0 )					// cull: keep only drops in front of the camera
		{
			const CVec3 &dir = directions[nParticle];
			// screen-perpendicular width vector = ( dif.y, -dif.x, 0 ), length FP_DROP_W
			float perpx = dif.y, perpy = -dif.x, perpz = 0;
			float fScale = FP_DROP_W / sqrt( perpx * perpx + perpy * perpy + perpz * perpz );
			perpx *= fScale; perpy *= fScale; perpz *= fScale;
			CVec3 vPos[4];
			vPos[0] = pos;
			vPos[1].x = pos.x + perpx; vPos[1].y = pos.y + perpy; vPos[1].z = pos.z + perpz;
			vPos[2].x = vPos[1].x + dir.x * FP_DROP_H;
			vPos[2].y = vPos[1].y + dir.y * FP_DROP_H;
			vPos[2].z = vPos[1].z + dir.z * FP_DROP_H;
			vPos[3].x = pos.x + dir.x * FP_DROP_H;
			vPos[3].y = pos.y + dir.y * FP_DROP_H;
			vPos[3].z = pos.z + dir.z * FP_DROP_H;
			int nSprite = faces[nParticle];			// signed-char sprite index
			if ( texValid[nSprite] )
				pRender->AddParticle( vPos, 0xffffffff, texturePlaces[nSprite], pos * orientation.vDepth );
		}
	}
}
////////////////////////////////////////////////////////////////////////////////////////////////////
}
////////////////////////////////////////////////////////////////////////////////////////////////////
using namespace NGScene;
BASIC_REGISTER_CLASS(CStandardParticleEffect)
BASIC_REGISTER_CLASS(CParticleEffect)
