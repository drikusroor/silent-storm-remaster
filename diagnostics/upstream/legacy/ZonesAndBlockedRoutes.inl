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

// A prone body also reserves the tiles before and behind it. Route finding ignores moving
// squadmates, so two soldiers may be sent to lie down on adjacent tiles. On arrival each
// blocks the other's last pose change, and the same-tile route finder returns that blocked
// step again. The orders must end instead of rerouting forever.
static void ProneOnAdjacentTiles(const char* databasePath, const char* resourcePath)
{
    CObj<NRPG::CGlobalGame> game;
    auto world = FixtureWorld(databasePath, resourcePath, true, &game);
    auto* source = UpstreamTests::MovementPolicyActor(world);
    auto* network = world->GetPathNetwork();
    auto* owner = dynamic_cast<NWorld::CPlayer*>(source->GetPlayer());
    world->GivePlayerTurn(owner);
    vector<NAI::SPathPlace> places, targets, starts;
    network->GetNearPlaces(SSphere(source->GetPosition().GetCP(), 12.f), &places);
    auto standing = [&](NAI::SPathPlace place) {
        place.SetPose(NAI::CM_STAND);
        return network->GetPassability(place) == NAI::AIP_YES && !network->IsLocked(place, true);
    };
    auto reachable = [&](const NAI::SPathPlace& place) {
        CObj<NAI::CPath> path = NWorld::FindPath(network, source, source->GetPosition().pos.p,
            vector<NAI::SPathPlace>{place}, nullptr, true, NAI::PF_USE_POSEDIR);
        return IsValid(path) && path->points.size() > 1;
    };
    auto shifted = [](NAI::SPathPlace place, int x, int y) {
        place.SetXY(place.GetX() + x, place.GetY() + y);
        return place;
    };
    // The far soldier walks up to its tile while the near one steps next to that tile.
    for (auto place : places) {
        if (!place.IsIntegral() || place.IsFinal() || place.GetX() < 5 || place.GetY() < 5) continue;
        place.SetMoving(0);
        for (int direction = 0; direction < 8; direction += 2) {
            const int dx = NAI::nMoveShift[direction][0], dy = NAI::nMoveShift[direction][1];
            place.SetDirection(direction);
            targets = {place, shifted(place, dx, dy)};
            starts = {shifted(place, -4 * dx, -4 * dy), shifted(place, 2 * dx, 2 * dy)};
            auto lying = place;
            lying.SetPose(NAI::CM_LAY);
            bool free = network->GetPassability(lying) == NAI::AIP_YES && NAI::IsBigLockerPassable(network, lying) && reachable(lying);
            for (int step = -4; step <= 2; ++step)
                free = free && standing(shifted(place, step * dx, step * dy));
            if (free) break;
            targets.clear();
        }
        if (!targets.empty()) break;
    }
    Require(targets.size() == 2, "prone fixture lacks a free straight line of tiles");
    for (auto& start : starts) start.SetPose(NAI::CM_STAND);
    for (auto& target : targets) target.SetPose(NAI::CM_LAY);
    vector<CObj<NWorld::CUnitServer>> pair;
    for (const auto& start : starts) {
        auto position = source->GetPosition();
        position.pos.p = start;
        CObj<NRPG::IUnitMission> rpg = NRPG::CreateUnit(source->GetUnitRPG()->GetRPGUnit()->GetPers());
        CObj<NWorld::CUnitServer> unit = new NWorld::CUnitServer(world, rpg, rpg->GetModel(), owner, position);
        world->AddUnit(unit);
        unit->SetPosition(position);
        rpg->StartNewTurn(position.GetCP());
        pair.push_back(unit);
    }
    world->GetTime()->Set(1000);
    for (int i = 0; i < 2; ++i) {
        auto target = pair[i]->GetPosition().pos;
        target.p = targets[i];
        CObj<NWorld::CCmdPath> command = new NWorld::CCmdPath(target, NAI::PF_USE_POSEDIR);
        Require(pair[i]->CanDo(command) == NWorld::UCR_OK, "prone destination was refused before the move");
        pair[i]->Do(new NWorld::CCmdSetCommand(pair[i], command));
        pair[i]->Do(new NWorld::CCmdSetCommand(pair[i], new NWorld::CCmdContinue));
        Require(pair[i]->IsPerformingAction(), "prone fixture soldier did not start moving");
    }
    int ticks = 0;
    for (; ticks < 1200 && world->IsAction(); ++ticks) {
        world->GetTime()->Set(world->GetTime()->GetValue() + 50);
        for (auto unit : pair) unit->Segment();
    }
    for (int i = 0; i < 2; ++i) {
        const auto at = pair[i]->GetPosition().pos.p;
        std::printf("prone on adjacent tiles: unit=%d ticks=%d busy=%d at=%u,%u target=%u,%u pose=%d/%d AP=%d\n", i, ticks,
            int(pair[i]->IsPerformingAction()), at.GetX(), at.GetY(), targets[i].GetX(), targets[i].GetY(), int(at.GetPose()),
            int(targets[i].GetPose()), pair[i]->GetAP());
    }
    std::fflush(stdout);
    Require(ticks < 1200, "soldiers sent to lie down on adjacent tiles never finished their orders");
    for (int i = 0; i < 2; ++i) {
        const auto at = pair[i]->GetPosition().pos.p;
        Require(at.GetX() == targets[i].GetX() && at.GetY() == targets[i].GetY(), "a soldier did not reach its tile");
        Require(at.GetPose() == targets[i].GetPose(), "a soldier did not take the ordered pose on its own tile");
    }
}
S2_TEST(UpstreamProneOnAdjacentTiles, Game().Timeout(60)) { ProneOnAdjacentTiles(t.Database(), t.Resources()); }

#if defined(__APPLE__)
// Trackpad gestures reach the mission camera through the ordinary input queue.
static void MacTrackpadCamera(const char* databasePath, const char* resourcePath)
{
    NativeDisplayContext cleanup;
    cleanup.Initialize(databasePath, resourcePath, "Silent Storm trackpad camera regression");
    Require(NInput::InitInput(true), "trackpad fixture requires native input");
    struct InputCleanup { ~InputCleanup() { NMainLoop::DoneInterface(); NInput::DoneInput(); } } inputCleanup;
    NGame::InitLoadingScreen();
    CObj<NRPG::CGlobalGame> game = NRPG::CreateGlobalGame(-1);
    game->players.push_back(NRPG::CreateGlobalPlayer(vector<int>{54}));
    CObj<NGame::CICBeginMission> enter = new NGame::CICBeginMission(
        NDb::GetTemplVariant(810)->pTemplate->GetRecordID(), 810, vector<string>(), game);
    enter->Exec();
    CObj<NGame::CMission> mission = dynamic_cast<NGame::CMission*>(NMainLoop::GetCurrentInterfaceForHarness());
    Require(mission, "trackpad fixture did not open a tactical mission");
    auto drain = [&]() {
        int gestures = 0;
        NInput::PumpMessages(true, true);
        NInput::SEvent event;
        while (NInput::GetEvent(&event)) {
            gestures += event.mMessage.cType == NInput::CT_TOUCH_CAMERA;
            mission->GetCamera()->ProcessEvent(event);
        }
        return gestures;
    };
    STime time = 100000;
    ICamera::SCameraPos start;
    mission->GetCamera()->Update(time);
    mission->GetCamera()->GetPlacement(&start);
    auto apply = [&](const S2Platform::TrackpadGesture& gesture) {
        mission->GetCamera()->SetPlacement(start);
        drain();
        S2Platform::AddTrackpadGesture(gesture);
        Require(drain() == 1, "a trackpad gesture did not become one camera event");
        for (int frame = 0; frame < 60; ++frame) mission->GetCamera()->Update(time += 16);
        ICamera::SCameraPos result;
        mission->GetCamera()->GetPlacement(&result);
        return result;
    };
    S2Platform::TrackpadGesture idle, spread, pinched, clockwise, pan;
    idle.yaw = 1e-6f;
    spread.Pinch(0.3);
    pinched.Pinch(-0.3);
    clockwise.Twist(-20);
    pan.panX = 60;
    const auto rest = apply(idle), closer = apply(spread), farther = apply(pinched), turned = apply(clockwise), moved = apply(pan);
    std::printf("trackpad camera: rod=%.3f spread=%.3f pinch=%.3f yaw=%.3f twist=%.3f pan=%.3f\n", rest.fRod, closer.fRod,
        farther.fRod, rest.fYaw, turned.fYaw, fabs(moved.ptAnchor - rest.ptAnchor));
    std::fflush(stdout);
    Require(fabs(closer.fRod) < fabs(rest.fRod) && fabs(farther.fRod) > fabs(rest.fRod), "pinching did not zoom the camera");
    Require(fabs(turned.fYaw - rest.fYaw) > 0.01f, "twisting did not turn the camera");
    Require(fabs(moved.ptAnchor - rest.ptAnchor) > 0.05f, "two-finger scrolling did not pan the camera");
    Require(!S2Platform::TakeTrackpadGesture(), "a consumed gesture stayed pending");
}
S2_TEST(NativeMacTrackpadCamera, Game().InGameDirectory().UserProfile().Label("extended").Label("native-display").Timeout(120))
{
    MacTrackpadCamera(t.Database(), t.Resources());
}
#endif
