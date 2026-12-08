# OrbisPort

OrbisPort is an experimental native PS4 runtime and graphics research project focused on understanding and building an increasingly capable pipeline for **PM4-to-Vulkan conversion** and **PS4 unified memory emulation** on PC.

> **Update cadence:** This repository is updated weekly.

## Current Progress Milestones

### Running at up to 60 FPS

- **Bloodborne**
- **God of War III Remastered** (`CUSA01715` / `CUSA01623`)
- **Hollow Knight: Voidheart Edition** (`CUSA13632`)
- **The Last of Us Remastered** (`CUSA00552` / `CUSA00556`)

### Latest Milestones

- **Marvel's Spider-Man** (`CUSA02299`): Renders correctly in gameplay at **15+ FPS**.
- **Ghost of Tsushima** (`CUSA13323`): Boots past the game loading screen and enters gameplay at **2–5 FPS**.

## Architecture Highlights

- **Native Guest Execution:** Loads decrypted PS4 game folders (`eboot.bin` + `sce_module`) or unencrypted `.pkg` images directly without extraction, resolving imports against OrbisPort's HLE runtime and the game's own PRX modules.
- **PM4-to-Vulkan Pipeline:** Two-stage command processing (`DrawPipe`) separates PM4 register/packet parsing (Stage A) from Vulkan command buffer recording (Stage B), alongside speculative draw preparation, async shader/pipeline compilation, and async compute scheduling.
- **Memory Emulation & Coherence:** Page-fault-driven CPU/GPU memory coherence with deferred and stale readbacks, false-sharing store emulation beside GPU buffers, physical memory aliasing, GPU growing memory management (GMM) for 4 GiB+ GPUs, and per-game CPU write-signal hooks (`config/hooks/`).

## How to Build

### Prerequisites (Windows)

Install [MSYS2](https://www.msys2.org/) and open the **MSYS2 CLANG64** shell (or ensure its `bin` directory is on your `PATH`), then install the required packages:

```bash
pacman -S --needed \
  mingw-w64-clang-x86_64-clang \
  mingw-w64-clang-x86_64-lld \
  mingw-w64-clang-x86_64-cmake \
  mingw-w64-clang-x86_64-ninja \
  mingw-w64-clang-x86_64-pkgconf \
  mingw-w64-clang-x86_64-vulkan-headers \
  mingw-w64-clang-x86_64-vulkan-loader \
  mingw-w64-clang-x86_64-shaderc \
  mingw-w64-clang-x86_64-glslang \
  mingw-w64-clang-x86_64-sdl3 \
  mingw-w64-clang-x86_64-ffmpeg \
  mingw-w64-clang-x86_64-fmt \
  mingw-w64-clang-x86_64-boost \
  mingw-w64-clang-x86_64-tsl-robin-map \
  mingw-w64-clang-x86_64-zydis \
  mingw-w64-clang-x86_64-xxhash \
  mingw-w64-clang-x86_64-zlib \
  mingw-w64-clang-x86_64-libdeflate \
  mingw-w64-clang-x86_64-openssl
```

### Configure & Compile

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

The build produces `build/orbisport.exe` and automatically copies `config/` and the required runtime DLLs next to the executable so it runs standalone from standard `cmd`, PowerShell, or Windows Explorer without extra setup.

To build the CPU-side loader/runtime without the Vulkan GPU backend, pass `-DORBIS_GPU=OFF`.

## How to Run

OrbisPort automatically identifies the game from `param.sfo` (`TITLE_ID`) and loads the matching configuration from `config/games/*.ini` and write-signal hooks from `config/hooks/*.hooks`. No batch wrapper scripts are required.

### Option 1: Drag and Drop

Drag and drop a `.pkg` file or a dumped game folder onto `orbisport.exe` in Windows Explorer.

### Option 2: Command Prompt (`cmd`)

```bat
orbisport.exe "path\to\game.pkg"
```

Or with a dumped game folder and optional update package/folder:

```bat
orbisport.exe "path\to\game_folder" --update "path\to\patch.pkg"
```

### CLI Options

| Flag | Description |
|---|---|
| `--update <folder \| patch.pkg>` | Mount an update/patch package or folder on top of the base game |
| `--check` | Link only: report which imports are HLE, GPU, native, or stubbed, then exit |
| `--stubs log \| stop` | `log` (default) logs first stub call and returns `0`; `stop` halts on first stub |
| `--timeout <seconds>` | Stop execution after `<seconds>` and dump diagnostic traces (`0` = never) |

### User Settings

- User overrides are stored in `orbisport.ini` (located next to `orbisport.exe` or overridden via `ORBIS_CONFIG`).
- Precedence order: built-in defaults `<` `config/games/<game>.ini` `<` `orbisport.ini` / environment variables.

## Repository Structure

```text
├── cmake/          CMake deployment helpers
├── config/
│   ├── games/      Per-game default INI profiles (matched automatically by TITLE_ID)
│   └── hooks/      Per-game CPU write-signal hook definitions
├── external/       Vendored third-party libraries (sirit, fsr-vulkan, imgui, half, LibAtrac9, etc.)
└── src/
    ├── common/     Shared utilities, NID hashing, environment helpers
    ├── games/      Per-title runtime patches
    ├── gpu/        shadPS4 video core, shader recompiler, and OrbisPort Vulkan/memory shim
    ├── hle/        PS4 kernel and system library HLE implementations
    ├── loader/     PKG/PFS virtual filesystem, ELF/SELF relocation, dynamic linker, config loader
    └── runtime/    Fault handling, SSE4a emulation, unified memory helpers, profiler
```

## Credits

OrbisPort builds on the work of these projects. Code taken or ported from them is marked in the
source (`spartanport:`, `bbport:`, `ported:ps4_core`, and comments naming the project).

### Ports and Emulators

- [shadPS4](https://github.com/shadps4-emu/shadPS4): the video core and shader recompiler under
  `src/gpu/shadps4` (commit b4e7ae7 plus backported fixes, see `src/gpu/VENDOR.txt`).
- [SpartanPort](https://github.com/FelipePrado0/SpartanPort) by FelipePrado0 (God of War III): the
  GPU layer and shim under `src/gpu`, the approach of running the game's own code natively, and much
  of the runtime.
- [bbport / bloodborne_pc](https://github.com/deadinside28/bloodborne_pc) (Bloodborne): the port
  SpartanPort's GPU tree descends from.
- [iss_pc](https://github.com/HayatoG/iss_pc) and [ps4_core](https://github.com/HayatoG/ps4_core)
  by HayatoG (inFAMOUS Second Son): kernel queries, module and process services, motion sensors,
  message dialogs and the bulk write merge.
- tlou_pc by HayatoG (The Last of Us Remastered): the US 1.11 time limit fix.
- [tlou-remastered-pc](https://github.com/ravencaio/tlou-remastered-pc) by ravencaio (The Last of
  Us Remastered): MUBUF ADDR64 loads in the shader recompiler, frames in flight, fault manager fixes,
  the job sleep patch and the keep-writable ranges.
- shadps4_dlss bridge by IFreemz: the C interface to an optional DLSS DLL
  (`src/gpu/shim/gow3/orbis_dlss_bridge.h`, MIT).

### Libraries

- [Dear ImGui](https://github.com/ocornut/imgui): HUD overlay and dialogs.
- [sirit](https://github.com/shadps4-emu/sirit) with [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers): SPIR-V emission.
- [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK): FSR upscaling.
- [LibAtrac9](https://github.com/Thealexbarney/LibAtrac9): ATRAC9 audio decoding.
- [half](https://half.sourceforge.net/), [magic_enum](https://github.com/Neargye/magic_enum),
  [miniz](https://github.com/richgel999/miniz), [xbyak](https://github.com/herumi/xbyak).
- [SDL3](https://www.libsdl.org/), [FFmpeg](https://ffmpeg.org/), [Vulkan](https://www.vulkan.org/)
  and [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator),
  [Boost](https://www.boost.org/), [{fmt}](https://github.com/fmtlib/fmt),
  [robin-map](https://github.com/Tessil/robin-map), [Zydis](https://github.com/zyantific/zydis),
  [xxHash](https://github.com/Cyan4973/xxHash), [zlib](https://zlib.net/),
  [libdeflate](https://github.com/ebiggers/libdeflate), [OpenSSL](https://www.openssl.org/).
- [DejaVu fonts](https://dejavu-fonts.github.io/).

## Legal & Disclaimer

This project is provided strictly for educational and research purposes (studying PM4-to-Vulkan translation and PlayStation 4 memory emulation). It does not include any copyrighted game files, firmware, keys, or proprietary assets.

You are solely responsible for your own actions and for ensuring compliance with all applicable laws in your jurisdiction, including using only legally obtained backups that you own. If you believe any content in this repository requires removal, please contact the repository owner via GitHub.

---

<sub>Author verification (SHA-256, salted): `77bc0f6b2550c20b6409a48e6fdd1026a103f0b8f93518430eb9792c70e37fdf`</sub>
