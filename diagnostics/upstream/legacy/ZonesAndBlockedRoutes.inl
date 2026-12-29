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

// The shipped input.cfg binds N to "nextenemy".
static void NextEnemyShippedBinding(const char* databasePath, const char* resourcePath, const char* command)
{
    NativeDisplayContext cleanup;
    cleanup.Initialize(databasePath, resourcePath, "Silent Storm next enemy binding regression");
    NGame::InitLoadingScreen();
    CObj<NRPG::CGlobalGame> game = NRPG::CreateGlobalGame(-1);
    game->players.push_back(NRPG::CreateGlobalPlayer(vector<int>{54}));
    CObj<NGame::CICBeginMission> enter = new NGame::CICBeginMission(NDb::GetTemplVariant(810)->pTemplate->GetRecordID(), 810, vector<string>(), game);
    enter->Exec();
    CObj<NGame::CMission> mission = dynamic_cast<NGame::CMission*>(NMainLoop::GetCurrentInterfaceForHarness());
    Require(mission, "next-enemy fixture did not open a tactical mission");
    while (NMainLoop::HaveInterfaceCommand())
        CObj<NMainLoop::CInterfaceCommand> pending = NMainLoop::TakeInterfaceCommandForHarness();
    auto* world = dynamic_cast<NWorld::CWorld*>(mission->GetWorld());
    auto* player = mission->GetActivePlayer();
    world->GivePlayerTurn(dynamic_cast<NWorld::CPlayer*>(player->GetPlayer()));
    player->Update(true);
    vector<CPtr<NGame::IUnitTracker>> party;
    player->GetUnits(&party);
    Require(!party.empty(), "next-enemy fixture lacks its party");
    auto* observer = dynamic_cast<NWorld::CUnitServer*>(party.front()->GetUnit());
    vector<CPtr<NWorld::CUnit>> units;
    world->GetAllUnits(&units);
    NWorld::CPlayer* hostile = nullptr;
    for (auto unit : units)
        if (unit->CanFight() && world->GetDiplomacyState(player->GetPlayer(), unit->GetPlayer()) == NDb::DS_ENEMY)
            hostile = dynamic_cast<NWorld::CPlayer*>(unit->GetPlayer());
    Require(hostile, "next-enemy fixture lacks a hostile player");
    auto* network = world->GetPathNetwork();
    vector<NAI::SPathPlace> places;
    network->GetNearPlaces(SSphere(observer->GetPosition().GetCP(), 4.f), &places);
    CObj<NWorld::CUnitServer> enemy;
    for (auto place : places) {
        place.SetPose(NAI::CM_STAND);
        auto position = observer->GetPosition();
        position.pos.p = place;
        if (!network->IsPassable(place) || network->IsLocked(place) || fabs(position.GetCP() - observer->GetPosition().GetCP()) < 2.f)
            continue;
        CObj<NRPG::IUnitMission> rpg = NRPG::CreateUnit(observer->GetUnitRPG()->GetRPGUnit()->GetPers());
        enemy = new NWorld::CUnitServer(world, rpg, rpg->GetModel(), hostile, position);
        world->AddUnit(enemy);
        break;
    }
    Require(enemy, "next-enemy fixture has no free tile near its observer");
    mission->SetCheatVisibility(true);
    world->UpdateVisible(true);
    mission->Select(observer);
    player->Update(true);
    vector<CPtr<NGame::IUnitTracker>> selected;
    mission->GetSelectedUnits(&selected);
    Require(selected.size() == 1, "next-enemy fixture could not select one soldier");
    list<CPtr<NWorld::CUnit>> visible;
    selected[0]->GetVisibleEnemiesList(&visible);
    Require(!visible.empty(), "next-enemy fixture soldier sees no enemy");
    ICamera::SCameraPos before, after;
    mission->GetCamera()->GetPlacement(&before);
    before.ptAnchor = observer->GetPosition().GetCP() + CVec3(30, 30, 0);
    mission->GetCamera()->SetPlacement(before);
    NInput::SEvent event;
    while (NInput::GetEvent(&event)) {}
    NInput::PostEvent(command);
    Require(NInput::GetEvent(&event), "next-enemy command was not posted");
    mission->ProcessEvent(event);
    mission->GetCamera()->GetPlacement(&after);
    bool focused = false;
    for (auto unit : visible)
        focused = focused || fabs(after.ptAnchor - unit->GetPosition().GetCP()) < 1.5f;
    std::printf("next enemy: command=%s visible=%u anchor=%.2f,%.2f -> %.2f,%.2f\n", command, unsigned(visible.size()),
        before.ptAnchor.x, before.ptAnchor.y, after.ptAnchor.x, after.ptAnchor.y);
    std::fflush(stdout);
    NMainLoop::DoneInterface();
    Require(focused, "the next enemy command did not move the camera to a visible enemy");
}
S2_TEST(NativeNextEnemyShippedBinding, Game().InGameDirectory().UserProfile().Label("extended").Label("native-display").Timeout(120))
{
    NextEnemyShippedBinding(t.Database(), t.Resources(), "nextenemy");
}
S2_TEST(NativeNextEnemyRetailCommand, Game().InGameDirectory().UserProfile().Label("extended").Label("native-display").Timeout(120))
{
    NextEnemyShippedBinding(t.Database(), t.Resources(), "next_enemy");
}
