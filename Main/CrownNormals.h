#pragma once
#include "../DBFormat/DataFormat.h"

namespace S2Crown
{
// Original sprite ID, not its position in the texture array, identifies
// the lookup. Some bush variants permute the same sprites or repeat one.
inline int InheritedNormal( const NDb::CParticleInstance &instance, int slot )
{
	if ( slot < 0 || slot >= 4 || !instance.bIsCrown ||
		instance.light != NDb::CParticleInstance::L_LIT || !instance.pParticle ||
		!IsValid(instance.pTextures[slot]) )
		return 0;
	for ( int id : instance.crownBumpIDs )
		if ( id ) return 0; // A partial assignment is intentional.

	const int particle = instance.pParticle->GetRecordID();
	const int id = instance.GetRecordID();
	const int color = instance.pTextures[slot]->GetRecordID();
	int source = 0, index = slot;
	if ( particle == 74 || particle == 89 || particle == 115 )
	{
		// Tree01, Tree02 and BigTree already use identical Model1 slots.
		source = color >= 687 && color <= 690 ? 74 :
			color >= 3367 && color <= 3370 ? 1546 : 0;
	}
	else if ( particle == 104 && (id == 36 || (id >= 975 && id <= 977)) )
	{
		// Bush01 Model1 only binds the first two sprites. Slots 2 and
		// 3 in that record, and any unrecognised art, stay unassigned.
		if ( color != 6130 && color != 6131 ) return 0;
		source = 133;
		index = color - 6130;
	}
	else if ( (particle == 104 && id >= 1531 && id <= 1534 && slot < 3) ||
		(particle == 314 && id == 4246) )
	{
		// These leaf clusters are the actual UK tree textures.
		constexpr int leaves[4] = { 687, 688, 690, 689 };
		index = particle == 314 ? slot : id - 1531;
		if ( color != leaves[index] ) return 0;
		source = 74;
	}
	const auto *other = source ? NDb::GetParticleInstance(source) : nullptr;
	if ( !other || !other->bIsCrown || other->light != NDb::CParticleInstance::L_LIT ||
		other->pTextures[index] != instance.pTextures[slot] || other->crownBumpIDs[index] != 699 )
		return 0;
	return other->crownBumpIDs[index];
}
}
