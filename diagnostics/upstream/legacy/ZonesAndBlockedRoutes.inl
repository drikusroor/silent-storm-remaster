// A zone save carries the campaign its players and residents point at. The live
// campaign must replace those references when the zone is loaded again.
static void ZoneCampaignReferences(const char* databasePath, const char* resourcePath, bool reentry)
{
    struct PlayerCampaign
    {
        CPtr<NRPG::CGlobalGame> game;
        int operator&(CStructureSaver& saver) { saver.Add(6, &game); return 0; }
    };
    CObj<NRPG::CGlobalGame> live;
    CObj<NWorld::CWorld> world = FixtureWorld(databasePath, resourcePath, true, &live);
    auto visit = [&]() {
        CMemoryStream zone;
        { CStructureSaver writer(zone, CStructureSaver::WRITE); writer.Add(2, &world); }
        const int size = zone.GetSize();
        zone.Seek(0);
        world = nullptr;
        { CStructureSaver reader(zone, CStructureSaver::READ); reader.Add(2, &world); }
        Require(IsValid(world), "zone save did not restore its world");
        return size;
    };
    visit();
    // The first save still held the campaign it was created with; a loaded zone gets a new one.
    live = NRPG::CreateGlobalGame(1);
    if (reentry)
        world->CreateRestored(live);
    else
        world->RestoreRuntimeCaches(live);

    vector<CPtr<NWorld::CPlayer>> players;
    world->GetPlayersList(&players);
    CPtr<NWorld::CPlayer> dead;
    CStructureNetworkContext worldReferences;
    auto worldFields = BorrowedObjectFields(world, &worldReferences);
    { CStructureSaver reader(worldFields, CStructureSaver::READ, &worldReferences); reader.Add(35, &dead); }
    Require(!players.empty() && IsValid(dead), "zone fixture lacks its players or the deployed dead units player");
    players.push_back(dead);
    int stalePlayers = 0, staleUnits = 0;
    for (auto player : players) {
        CStructureNetworkContext references;
        auto fields = BorrowedObjectFields(player, &references);
        PlayerCampaign campaign;
        { CStructureSaver reader(fields, CStructureSaver::READ, &references); reader.Add(6, &campaign.game); }
        stalePlayers += campaign.game != live;
    }
    list<CPtr<NWorld::CUnitServer>> units;
    world->GetAllUnits(&units);
    for (auto unit : units)
        staleUnits += unit->GetUnitRPG()->GetGlobalGame() != live.GetPtr();
    std::printf("zone campaign references: reentry=%d players=%u stale=%d units=%u stale=%d\n", int(reentry),
        unsigned(players.size()), stalePlayers, unsigned(units.size()), staleUnits);
    std::fflush(stdout);
    Require(!units.empty(), "zone fixture lacks resident units");
    Require(stalePlayers == 0, "a restored zone left its players on the saved campaign");
    Require(staleUnits == 0, "a restored zone left its units on the saved campaign");
}
S2_TEST(UpstreamZoneReentryCampaign, Game().Timeout(60)) { ZoneCampaignReferences(t.Database(), t.Resources(), true); }
S2_TEST(UpstreamZoneSaveLoadCampaign, Game().Timeout(60)) { ZoneCampaignReferences(t.Database(), t.Resources(), false); }
