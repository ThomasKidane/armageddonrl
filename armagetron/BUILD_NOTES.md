# Armagetron Advanced — Build Notes

## Source

- **Upstream:** <https://github.com/ArmagetronAd/armagetronad> (mirror of GitLab `gitlab.com/armagetronad/armagetronad`)
- **Default branch:** `trunk`
- **License:** GPL-2.0
- **Language:** C++ (≈85%), autotools build system

## Dependencies

### Runtime

| Library | Purpose |
|---------|---------|
| Boost (thread) | Threading helpers |
| libxml2 ≥ 2.6 | Map/resource XML parsing |
| protobuf | Network protocol serialization |
| SDL 2.x | Window, input, audio (client only) |
| SDL_image 2.x | Texture loading (client only) |
| SDL_mixer 2.x | Sound mixing (client only) |
| FreeType 2 | Font loading (client only) |
| FTGL | Font rendering (client only) |
| OpenGL / Mesa | Rendering (client only) |
| libpng, zlib | Image compression |

### Build-time only

| Tool | Purpose |
|------|---------|
| autoconf, automake, libtool | Build system |
| g++ (or clang++) | C++ compiler |
| bison | Parser generator (`vParser.cpp`) |
| pkg-config | Dependency detection |
| protobuf-compiler (`protoc`) | `.proto` → C++ codegen |
| python3 | Misc build scripts |

## Build steps — Linux (Ubuntu 22.04+)

### 1. Install dependencies

```bash
sudo apt-get update && sudo apt-get install -y \
  autoconf automake libtool bison pkg-config g++ make python3 \
  libboost-all-dev libxml2-dev libprotobuf-dev protobuf-compiler \
  libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev \
  libfreetype-dev libftgl-dev libglew-dev
```

### 2. Bootstrap (generate configure from configure.ac)

```bash
cd armagetron
./bootstrap.sh
```

### 3a. Build — full client (with rendering)

```bash
mkdir build && cd build
../configure --prefix="$HOME/.local"
make -j$(nproc)
# Optional: make install
```

### 3b. Build — dedicated server (headless, no SDL/GL)

This is the starting point for RL_MODE since it already skips rendering.

```bash
mkdir build-ded && cd build-ded
../configure --prefix="$HOME/.local" --disable-glout
make -j$(nproc)
```

The `--disable-glout` flag sets `DEDICATED` at compile time, which guards out
all SDL, OpenGL, sound, and rendering code. The dedicated binary is exactly
the headless game simulation we need for RL.

### 4. Run

```bash
# Client:
./src/armagetronad_main

# Dedicated server:
./src/armagetronad_main   # (the dedicated build produces the same binary name)
```

## Build on Windows

The `win32/` directory contains Code::Blocks project files. However, for
RL work we will build and train on Linux. Windows is only needed if you
want to visually inspect replays in the client build.

## Docker (quick sanity check)

```bash
docker build -t armagetronad .
# Builds a dedicated server image using the Dockerfile at repo root.
```

## Key build-time defines

| Define | Set by | Effect |
|--------|--------|--------|
| `DEDICATED` | `--disable-glout` | Strips all rendering, SDL, sound. Pure simulation. |
| `RL_MODE` | `--enable-rlmode` | TCP bridge, lockstep sim, state extraction. Implies `DEDICATED`. |
| `ENABLE_ZONESV2` | configure auto-detect | Enables zone v2 system |
| `DEBUG` | `DEBUGLEVEL >= 1` | Enables assertions, debug grid, extra checks |

## RL_MODE build

The recommended workflow uses Docker:

```bash
# From the Retrocycles project root (not armagetron/):
docker build -f Dockerfile.rl -t arma-rl .
docker run --rm --network=host arma-rl
# Prints RL_PORT=<port> then blocks waiting for Python client
```

Or manually on Linux:

```bash
cd armagetron
./bootstrap.sh
mkdir build-rl && cd build-rl
../configure --prefix="$HOME/.local" --enable-rlmode --disable-sysinstall --disable-useradd
make -j$(nproc)
./src/armagetronad_main   # prints RL_PORT=<port>
```

### What `--enable-rlmode` does

1. Sets `DEDICATED` (strips rendering) AND `RL_MODE` compile flags.
2. Adds `gRLBridge.cpp` to the build (TCP server + state extraction).
3. Replaces the normal dedicated-server loop in `gArmagetron.cpp` with
   `sg_RLGameLoop()` — a lockstep loop controlled by the Python client.

## Notes

- The `DEDICATED` build is our foundation for RL_MODE. It already runs the
  game loop without any graphics. `RL_MODE` adds on top:
  - Lockstep simulation controlled by TCP commands
  - Replaces AI/human input with bridge-injected actions
  - Emits egocentric observation state after each tick
- `protobuf` is used only for the network protocol (multiplayer sync), not
  for the game simulation itself. For RL_MODE in standalone/local mode we
  can ignore the network layer entirely.

