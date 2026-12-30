# Install on desktop

[Русский](install.md)

## Install the engine

1. Open the [latest release](https://github.com/mrartanis/silent-storm-remaster/releases/latest) and download the archive for your platform.
2. Find your installed copy of **Silent Storm 1.2** from Steam or GOG. In Gold Edition, use the base Silent Storm game. In Steam, open **Properties → Installed Files → Browse** to find the game folder.
3. Create a separate folder for the remaster. Copy `game.db`, `start.cfg`, `tree.mma`, and the complete `cfg`, `res`, and `scripts` folders into it.
4. Extract the contents of the folder in the engine archive alongside `game.db`. Keep all supplied libraries, fonts, and `network-version.txt` with the engine.

| Platform | Archive | Launch |
| --- | --- | --- |
| Windows 10/11 x64 | `*-windows-x64.zip` | Open `Play.cmd`. |
| Linux x64, Ubuntu 24.04 or a compatible system with glibc 2.39+ | `*-linux-x64.tar.gz` | Run `./Play.sh` from the game folder. |
| macOS 15+ on Apple silicon | `*-macos-arm64.tar.gz` | Open `Play.command` in Finder. |

On Linux, install the Vulkan driver for your GPU. On Ubuntu 24.04, install these system libraries as well.

```sh
sudo apt install libgsf-1-114 libpng16-16t64 zlib1g libx11-6 libxi6 libgl1 libvulkan1
```

## Add HD textures

Close the game. Install Python 3.11+ and [7-Zip](https://www.7-zip.org/). Downloading and extracting the current pack takes about 12 GB of free space. Open a terminal in the game folder. If your engine archive does not include `prepare_hd.py`, save the [installer script](https://raw.githubusercontent.com/mrartanis/silent-storm-remaster/HEAD/packaging/prepare_hd.py) there.

```powershell
py -3 prepare_hd.py --game-dir .
```

On Linux and macOS, use `python3 prepare_hd.py --game-dir .`. The script finds the latest stable HD release, downloads every volume, verifies the checksums, and installs `res-hd`. Use **HD Textures** in the game's graphics settings to switch texture sets.

**Engine versions v0.8 and v0.8.1 require [HD pack v0.3](https://github.com/mrartanis/silent-storm-remaster/releases/tag/hd-v0.3) for HD mode.** If you have v0.2, update the pack along with the engine. Surface relief, wheel ruts, extra grass and canopy lighting follow the **HD Textures** setting. You can play with original textures without installing the pack.

## Updates and saves

Close the game and extract the new engine archive over the installed files, including `network-version.txt`. Run the installer again to update the HD pack.

| Platform | Saves and settings |
| --- | --- |
| Windows | `%LOCALAPPDATA%\Silent Storm Reconstruction` |
| Linux | `$XDG_DATA_HOME/silent-storm-reconstruction` or `~/.local/share/silent-storm-reconstruction` |
| macOS | `~/Library/Application Support/Silent Storm Reconstruction` |

Set the `S2_USER_DATA_DIR` environment variable to use a different folder for saves and settings.

In **Settings → Gameplay → Convenience**, you can disable weapon comparisons
in tooltips and the F1 keyboard reference. Both are enabled by default. Pick up
a weapon into the character's backpack, keep the current weapon active, and
hover over the picked-up weapon to compare them. Comparison before picking up
a weapon from the ground is not available yet. Hold Shift for extra stats.
On Android, touch and hold the weapon;
the extra stats appear immediately, without Shift. Estimated damage per AP compares snap
and aimed shots against an exposed, unarmored target; it does not replace
the hit chance against a particular enemy.

Other turns run at normal speed by default. The same menu offers ×2, ×3 and
×4 for enemy and ally turns in single-player turn-based play. Your own turns,
real time, scripted sequences and network matches retain normal speed.
On Mac, Command + 0–9, Command + `=` / `-` and Command + `.` act as numpad
keys. You can disable these aliases in the same menu. On a Mac trackpad, pinching
zooms the camera and twisting two fingers turns it. Two-finger scrolling also zooms
by default; the same menu can switch it to panning the map. A mouse wheel always
zooms. The reference shows
current bindings; if F1 already has another assignment, open it with the
**Keyboard reference…** button in Convenience settings.

Starting with v0.8.1, new profiles start with FXAA and anisotropic filtering set to **Maximum** (up to 16×). Updating preserves your choices. To apply the new defaults to an existing profile, restore the defaults in the graphics settings.

You can also change the resolution, window mode, and VSync there. Open **Display and Interface** to change UI scaling and vector font settings.
