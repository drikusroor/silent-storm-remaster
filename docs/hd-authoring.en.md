# HD textures for builds and authoring

[Русский](hd-authoring.md) · [Build from source](build.en.md) · [Install for play](install.en.md#add-hd-textures)

## Prepare the prebuilt pack for CMake

Install Python 3.11+ and 7-Zip. Run this command once from the repository root.

```sh
python packaging/prepare_hd.py --download
```

The script downloads missing [HD v0.2](https://github.com/mrartanis/silent-storm-remaster/releases/tag/hd-v0.2) volumes to `data/hd-runtime`, checks their SHA-256 hashes against the pinned index and verifies the files extracted into `data/res-hd`. For offline setup, put both volumes next to the index and omit `--download`. Keep only the index, licence and checksums in Git.

With `S2_BUILD_HD_TEXTURES=ON`, CMake places the pack next to the engine and reuses the cache. On the same drive, the cache and build may use hard links to the same files. Edit the sources and rebuild the pack in a separate directory.

## Restore the source textures for authoring

The seven PNG ZIP archives are stored in the separate [assets-hd-sources-v0.1 release](https://github.com/mrartanis/silent-storm-remaster/releases/tag/assets-hd-sources-v0.1), not Git LFS. They total 12.54 GiB and are needed only for texture authoring, not playing or ordinary engine builds. The manifest in `data/hd-sources` maps PNGs to their original paths and records their checksums. `release.json` pins the release and manifest SHA-256. Exact prompts and metadata are stored in [assets/terrain-hd](../assets/terrain-hd).

```sh
python packaging/restore_hd_sources.py --download --verify-only
python packaging/restore_hd_sources.py
```

The script downloads missing archives only with `--download`, caches them in `data/hd-sources`, and checks sizes and the SHA-256 hashes of every ZIP and PNG. Without `--download` it never uses the network. You can download the ZIPs manually or use a backup: `python packaging/restore_hd_sources.py --archive-dir /path/to/archives --verify-only`. Corrupt ZIPs are not replaced automatically; move them aside before downloading again.

Git ignores downloaded ZIPs and restored PNGs. Modified PNGs are never overwritten. To restore them to a separate directory, pass `--root /absolute/path`. Follow the [HD release guide](releasing.en.md#hd-pack) to update the prebuilt pack.
