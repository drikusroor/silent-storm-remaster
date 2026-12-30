# Publish releases

[Русский](releasing.md) · [Home](../README.en.md)

## Engine

1. Tag the commit with a tag beginning with `v` and push the tag to the repository. Use a hyphen in the tag for a prerelease.
2. Wait for [Engine CI and release](../.github/workflows/engine-release.yml) to finish. The workflow builds and checks the three desktop engine archives and the Android APK. By default it takes the three [launcher](launcher.en.md) archives from the previous release. It publishes everything in one release with `SHA256SUMS`.
3. Check the assets and installation links on the [Releases page](https://github.com/mrartanis/silent-storm-remaster/releases). If an upload stops at a draft, rerun the workflow.

The launcher is rebuilt only if the message of any commit since the previous release contains `[rebuild-launcher]`. Add the marker when you change the launcher, its build, or the bundled extractors. If launcher files changed without the marker, the workflow shows a warning and reuses the previous archives.

For test archives, run **Engine CI and release** manually for the engine or **Desktop launcher** for the launcher. Download the archives from that run.

When changing network formats or replication in a way that breaks compatibility, increment the protocol version on the second line of [network-version.txt](../network-version.txt). The third line identifies the game data family.

## HD pack

1. For HD v0.3, use a verified v0.2 base and the reviewed overlays. Place corrected textures and shrub sprites under `../approved/res-hd/Textures`, height maps under `../approved/res-hd/relief`, and the reports from `build_quality.py` and `bush_sprites.py` in `../approved`. The update builder checks the approved height and color hashes, both texture aliases and the final archives. It leaves the original game data and base pack untouched. Install Python 3.11+, Pillow, NumPy, SciPy and 7-Zip.
2. Run the commands from the repository root. Use a fresh staging folder and replace `vNEXT` with the new version.

```powershell
python assets/terrain-hd/build_hd_update.py --base ../hd-v0.2/res-hd --layer ../approved/res-hd --quality ../approved/quality.json --bush ../approved/bush-audit.json --output ../hd-release-stage/res-hd
Copy-Item LICENSE.md ../hd-release-stage/HD-LICENSE.md
Set-Location ../hd-release-stage
7z a -t7z -mx=9 -m0=Delta:4 -m1=LZMA2:d=1024m:fb=273:mf=bt4:mc=1024 -ms=on -mmt=2 -mtm=off -v1900m silent-storm-hd-vNEXT.7z 'res-hd/Textures*.res' res-hd/manifest.json HD-LICENSE.md
7z t silent-storm-hd-vNEXT.7z.001
```

3. Create `hd-vNEXT-index.json` using the [index format example](../data/hd-runtime/hd-v0.3-index.json). Record the tag, volume names and sizes, and SHA-256 hashes for the volumes, manifest, and `res-hd` payloads. Verify the hashes against the extracted archive and prepare `SHA256SUMS`.
4. Create a draft with the tag `hd-vNEXT` in `mrartanis/silent-storm-remaster`. Upload every volume, the index, the license, and `SHA256SUMS`. Publish it as a stable release with `--latest=false` so the latest release link continues to point to the engine.
5. After publishing, update the index, `HD-LICENSE.md` and `SHA256SUMS` in `data/hd-runtime`. Pin the index name in `packaging/prepare_hd.py` and `.github/workflows/hd-storage.yml`. Verify cache preparation from a fresh checkout. Store the volumes only in GitHub Releases.

## HD sources

Frozen PNGs are published separately from the playable pack, in `assets-hd-sources-*` releases.
Do not use the `hd-` prefix: the installer treats those releases as ready-to-play packs.

1. Keep a backup of every ZIP and verify sizes, SHA-256, and contents against `data/hd-sources/manifest.json`. Run `python packaging/restore_hd_sources.py --archive-dir /path/to/archives --verify-only` to check every PNG without restoring it.
2. Keep the path/checksum manifest in Git. Pin the repository, release tag, and manifest SHA-256 in `data/hd-sources/release.json`. Each ZIP must be smaller than 2 GiB and must stay outside Git and LFS.
3. Create a draft `assets-hd-sources-vNEXT` release. Upload all ZIPs, `manifest.json`, `release.json`, the bilingual `HD-SOURCES-README.md` from `data/hd-sources/README.md`, `HD-LICENSE.md` from `LICENSE.md`, and `SHA256SUMS`. Include all assets except `SHA256SUMS` itself in the checksum list.
4. Compare uploaded file sizes and SHA-256 hashes through the Releases API by release ID (`/repos/{owner}/{repo}/releases/{id}`): looking up a draft by tag may return 404. Then publish a stable release with `--latest=false`. Check downloading and restoration before removing the old LFS pointers.

Removing pointers or LFS rules does not free server-side quota: old objects remain in GitHub storage. Contact GitHub Support to purge them; do not delete the repository just to reclaim storage. Keep the verified source backup.
