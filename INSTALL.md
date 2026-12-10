# Installing Cascadia

Choose an installation path for your engine:

| Goal | How | Needs |
| --- | --- | --- |
| Run it on Intel hardware | **Prebuilt bundle** (below) | an Intel driver; (Linux GPU) the runtime stack |
| Try it / develop / CI | **Stub mode** build | Rust only |
| Build real inference yourself | **OpenVINO mode** build | Rust + C++ toolchain + OpenVINO GenAI SDK + (Linux) GPU runtime |
| Run GGUF models on Intel GPUs | **SYCL llama.cpp build** (below) | Rust + Intel oneAPI + patched `llama-server` + Intel GPU driver |

After any install, run **`cascadia doctor`**. Its OpenVINO and sycl-llama sections check their separate runtime prerequisites.

---

## Prebuilt binaries (recommended)

Each [GitHub Release](https://github.com/labscommunity/cascadia/releases) ships self-contained bundles with the OpenVINO runtime included — no SDK install, no `INTEL_OPENVINO_DIR`:

- **Windows** — `cascadia-<ver>-windows-x86_64.zip`: unzip, run `cascadia.exe doctor`. Needs only a current Intel graphics driver (the OpenCL/GPU runtime ships inside it).
- **Linux** — `cascadia-<ver>-linux-x86_64.tar.gz`: untar, run `./cascadia doctor`. Bundled libraries load from `lib/` beside the binary. Needs glibc 2.35+ (Ubuntu 22.04 or newer), the OpenCL ICD loader even for CPU-only use (`sudo apt install ocl-icd-libopencl1` — `libopenvino_genai.so` imports `libOpenCL.so.1`, so without it the binary does not start) and, for GPU inference, the Intel GPU runtime stack below (the bundle has no scripts — use the `apt-get` block, or `scripts/setup-openvino.sh` from a source checkout).

The binary is not installed on your PATH — run it as `./cascadia` from the unpacked directory, or add that directory to PATH.

### Which OpenVINO version is inside, and choosing another

Every bundle carries one OpenVINO GenAI release. The default is the newest **stable** release validated on our fleet — the `OV_VERSION` pin in `.github/workflows/release.yml` (currently 2026.5.0.0). `cascadia doctor` prints it under `OpenVINO GenAI`, together with the runtime build string the loader actually picked up.

Because OpenVINO's C++ ABI is not stable across releases, the runtime cannot be swapped underneath a binary: a bundle built for 2026.5 will not load 2026.4.1 libraries. Picking a different OpenVINO version therefore means picking a bundle (or a source build) made for it:

- **Variant bundles.** A release may ship extra bundles named `cascadia-<ver>-<os>-x86_64-ov<openvino-version>.*` (for example `…-ov<version>beta1.zip` for a beta) next to the default ones. They are the same cascadia built against that SDK — pick one when you need a newer or pre-release OpenVINO (a model family that only loads on a beta, say). Maintainers publish them by setting the repository variable `OV_EXTRA_VERSIONS` (comma-separated versions) before a release.
- **A one-off build.** Maintainers can run the `release` workflow by hand (Actions → release → *Run workflow*) with `ov_version` set to any version Intel has published, and `dry_run` ticked to get the bundles as workflow artifacts without touching a release.
- **From source.** `python3 scripts/ov_sdk.py fetch <version> --dest <dir>` downloads and verifies any published SDK (stable, `…beta1`, or a `….devYYYYMMDD` nightly) and prints the directory to use as `INTEL_OPENVINO_DIR`; see "OpenVINO GenAI SDK" below.

Version strings are Intel's archive versions exactly as they appear in the file names on <https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/>: `2026.5.0.0` (stable), `<version>beta1` (beta), `2026.5.0.0.dev20260925` (nightly).

Python is not needed for inference. It is needed only for `cascadia shard` — which works from the prebuilt binary too: the Python exporters are compiled into it and extracted at run time (see "Export-time Python" below).

---

## GGUF inference with sycl-llama

This engine works in the default Rust build; it does not require OpenVINO.

**Prebuilt patched `llama-server`.** Each release ships it next to the
OpenVINO bundles, with its SYCL, oneMKL and Unified Runtime libraries beside
the executable, so no oneAPI install is needed:

- `cascadia-llama-sycl-<ver>-linux-x86_64.tar.gz` — needs the Intel GPU driver
  with its Level Zero loader (`libze_loader.so.1`) and OpenCL ICD.
- `cascadia-llama-sycl-<ver>-windows-x86_64.zip` — needs the Intel GPU driver
  and the Microsoft VC++ redistributable. A release can be missing this zip;
  the release log names it when it is.

```bash
tar -xzf cascadia-llama-sycl-<ver>-linux-x86_64.tar.gz
export CASCADIA_LLAMA_BIN="$PWD/cascadia-llama-sycl/llama-server"
cascadia run /path/to/model.gguf --engine sycl-llama --elastic --api 127.0.0.1:8080
```

On Windows, unzip it and `set CASCADIA_LLAMA_BIN=%CD%\cascadia-llama-sycl\llama-server.exe`.
`HOST-DEPENDENCIES.txt` in the zip lists the DLLs it expects from the system.

**Building it yourself.** Install Intel oneAPI and the Intel GPU driver first,
then build both executables:

```bash
cargo install --path crates/cascadia --locked
scripts/build-llama-stream.sh ~/llama-stream
source /opt/intel/oneapi/setvars.sh
export CASCADIA_LLAMA_BIN=~/llama-stream/build/bin/llama-server
cascadia doctor
cascadia run /path/to/model.gguf --engine sycl-llama --elastic --api 127.0.0.1:8080
```

The OpenVINO release bundles do not include this child executable; it ships
as the separate `cascadia-llama-sycl-*` assets above.
To build on Windows, use `scripts\build-llama-stream-windows.bat` from a VS 2022 Developer
Command Prompt with Intel oneAPI installed. See [the engine guide](docs/engines/sycl-llama.md)
for GPU selection, weight budgets, limitations and runtime setup.

---

## Stub mode (no OpenVINO)

The fast path. Builds on macOS / Linux / Windows with nothing but Rust. The OpenVINO-backed engines return a clean runtime error; the `mock` engine works, so you can exercise the full API, transport, and multi-stage plumbing. The same build also runs `sycl-llama` once a patched `llama-server` is available (see above).

```bash
rustup default stable        # need 1.89+
cargo build --release -p cascadia
./target/release/cascadia doctor
```

---

## OpenVINO mode (real inference)

Three things have to be in place. `cascadia doctor` verifies all three.

### 1. C++ build toolchain

The FFI shim (`cascadia-ov-genai-shim`) compiles C++ against the OpenVINO GenAI headers.

- **Linux:** `g++` ≥ 12 (`sudo apt install g++`) **and an OpenCL loader** (`sudo apt install ocl-icd-libopencl1`) — `libopenvino_genai.so` imports OpenCL, so the final link fails without it.
- **Windows:** Visual Studio 2022 Build Tools; build from a *Developer Command Prompt for VS 2022*

The SDK keeps TBB outside `runtime/lib/intel64`. If the link fails on `tbb::detail::…`, put it on the linker's search path:

```bash
export LIBRARY_PATH="$INTEL_OPENVINO_DIR/runtime/3rdparty/tbb/lib:$INTEL_OPENVINO_DIR/runtime/lib/intel64"
```

### 2. OpenVINO GenAI SDK

Download the **OpenVINO GenAI 2026.2+** archive for your platform from Intel:

- Archives: <https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/>
- Or the Intel download center: <https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/download.html>

Pick the build matching your OS (e.g. `openvino_genai_ubuntu24_2026.5.0.0_x86_64.tar.gz`). Extract it and point `INTEL_OPENVINO_DIR` at the **extracted SDK root** — the directory that contains `runtime/`, `setupvars.sh`, etc.:

```bash
export INTEL_OPENVINO_DIR=/opt/intel/openvino_genai_2026.5.0.0
```

Or let the repo's resolver do it — it knows Intel's archive layout (stable, `beta/`, `nightly/`), proves the archive exists, checks the published sha256, and prints the SDK root. Any published version works, including a beta:

```bash
export INTEL_OPENVINO_DIR="$(python3 scripts/ov_sdk.py fetch 2026.5.0.0 --dest "$HOME/openvino/2026.5.0.0")"
#                                       or a beta (<version>beta1) / nightly (<version>.devYYYYMMDD)
```

(`--os`/`--dist` default to this host; pass `--dist ubuntu22|ubuntu24|ubuntu26` on other Linux flavours. On Windows: `python scripts\ov_sdk.py fetch 2026.5.0.0 --dest C:\openvino\2026.5.0.0`.) The release bundles are built the same way from the `OV_VERSION` pin in `.github/workflows/release.yml`.

> If you build with `--features openvino` and this isn't set (or points at the wrong place), the build now fails fast with an explanatory message instead of an opaque compile/link error.

### 3. (Linux GPU only) the GPU runtime stack

This is the step most people miss. OpenVINO GPU inference is **not** a single install — the GPU plugin needs the Intel Compute Runtime, OpenCL ICD, and Level-Zero loader, and your user must be in the `render` group. **Without these, OpenVINO silently sees only the CPU**, even with a working driver and a healthy `clinfo`.

From a source checkout, run the helper (Ubuntu 22.04 / 24.04):

```bash
./scripts/setup-openvino.sh
```

It adds Intel's graphics repo and installs the current driver. Use the repo, not the distro packages: Ubuntu 24.04 ships Compute Runtime 23.43, which predates Lunar Lake and Arc B — on that hardware OpenVINO may see no GPU at all.

From a release bundle (no `scripts/`), do the same by hand:

```bash
sudo apt-get install -y ca-certificates gnupg wget
wget -qO- https://repositories.intel.com/gpu/intel-graphics.key \
  | sudo gpg --yes --dearmor -o /usr/share/keyrings/intel-graphics.gpg
. /etc/os-release   # noble on 24.04, jammy on 22.04
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] \
https://repositories.intel.com/gpu/ubuntu $UBUNTU_CODENAME unified" \
  | sudo tee /etc/apt/sources.list.d/intel-gpu.list
sudo apt-get update
sudo apt-get install -y ocl-icd-libopencl1 intel-opencl-icd libze-intel-gpu1 libze1
sudo usermod -a -G render "$USER"   # then LOG OUT/IN — group changes don't apply to the current shell
```

The same package names work on 22.04 (jammy) and 24.04 (noble) from Intel's repo. Intel publishes it for Ubuntu only; on other distros install the equivalents by hand, and note that older Compute Runtimes may not enumerate recent Intel GPUs.

On **Windows** the OpenCL runtime ships inside the Intel graphics driver, so just install the latest driver and reboot. `scripts/setup-openvino.ps1` (source checkout) checks your driver, MSVC, and SDK env.

On **macOS** there is no Intel GPU runtime — use stub mode for dev only.

### Build and verify

```bash
INTEL_OPENVINO_DIR=/opt/intel/openvino_genai_2026.5.0.0 \
  cargo build --release -p cascadia --features openvino

./target/release/cascadia doctor   # should list a GPU device, not just CPU
```

The binary is statically linked apart from the OpenVINO dynamic libraries. To run it elsewhere, copy the binary plus `INTEL_OPENVINO_DIR/runtime/lib/intel64/` **and** `runtime/3rdparty/tbb/lib/` (Linux), or `runtime/bin/intel64/Release/` + `runtime/3rdparty/tbb/bin/` (Windows), onto the target's library path. TBB ships beside the runtime, not inside it, and `libopenvino` imports it.

### Web dashboard (optional, either mode)

The browser dashboard served at `/` by `--api` workers is compiled into the binary behind the `dashboard-embed` feature. It needs the SPA built first (Node 20+); without the feature, `/` serves a pointer page and only the JSON/API endpoints are live. Release bundles newer than v0.1.8 ship with it embedded.

```bash
cd crates/cascadia-dashboard/web && npm ci && npm run build && cd -
cargo build --release -p cascadia --features dashboard-embed        # stub mode
# or: --features openvino,dashboard-embed                           # real inference
```

`--release` is what actually embeds the assets: `rust-embed` reads `web/dist`
from disk at request time in debug builds, so a debug binary serves the UI
only while that directory is present and current.

If cargo stops with "`embed-spa` is enabled, but the dashboard SPA has not been built", run the npm step above — `web/dist/` is generated, not checked in.

---

## Export-time Python (only for `cascadia shard`)

Sharding a HuggingFace model into per-stage IRs runs a bundled Python exporter. This is needed **only** when you run `cascadia shard` — not at inference time, and not on workers. Install once, anywhere with the RAM:

```bash
pip install -r tools/requirements.txt   # from a source checkout
```

From a release bundle there is no `tools/` directory: run `cascadia doctor` (or `cascadia shard`) and it prints the exact pinned `pip install` line for the exporter compiled into that binary.

`nncf` is optional (INT4 quantization); without it, sharding falls back to FP16 — `cascadia shard` warns when it is missing. `cascadia doctor` reports whether the core export packages (torch / openvino / transformers) are present.

Exporting a **whole-model** IR for `--engine ov-genai` is a different job and uses Intel's exporter, not this one — `pip install "optimum-intel[openvino]"`, see [docs/engines/ov-genai.md](docs/engines/ov-genai.md).

---

## Docker (reference image)

A `Dockerfile` bundles the OpenVINO + Level-Zero stack so you can skip the host install. GPU inference requires passing the host GPU in (`--device /dev/dri`) and a matching host driver. See the header comments in `Dockerfile`.

---

## Troubleshooting

Run `cascadia doctor` first — it diagnoses most of these. See also the README's **Troubleshooting** section for runtime issues (config.json, peer connect timeouts, Windows SSH).

### Windows: GPU memory budget on 32 GB AI PCs

On an Intel iGPU two different settings decide how much model a process can hold on the GPU, and the one OpenVINO reports is not the one that is enforced:

| registry value (DWORD, percent of RAM) | read by | what it changes |
|---|---|---|
| `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\<adapter index>\GMM\GpuSystemMemoryPinninglimit` | Intel's user-mode driver / compute runtime | what OpenVINO *reports* as `GPU_DEVICE_TOTAL_MEM_SIZE` |
| `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager\SystemPartitionCommitLimitPercentage` | dxgkrnl's video memory manager | the WDDM shared segment and the per-process video-memory **budget** — what can actually be resident |

Intel's INF installs the second one at 57; the Intel Graphics Software "Shared GPU Memory Override" slider writes both. A box that had only the GMM key raised reports a 24.8 GiB OpenVINO total while WDDM lets a process keep 17.2 GiB resident, and a model sized to the OpenVINO number pages: Qwen3.6-35B whole decoded at 1.7–1.9 tok/s inside the 17.2 GiB budget and at 30–34 tok/s once the budget was 26 GiB. **85 is the measured setting for 32 GB boxes** (26.8 GiB segment / 26.1 GiB budget, 4.8 GB left for Windows); set the commit-limit value, then **reboot** — the segment is sized at boot:

```powershell
# Run as Administrator, then reboot.
reg add "HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager" /v SystemPartitionCommitLimitPercentage /t REG_DWORD /d 85 /f
```

`cascadia doctor` reports the result: per GPU it prints the WDDM shared segment and per-process budget next to OpenVINO's `GPU_DEVICE_TOTAL_MEM_SIZE`, and warns (`⚠ GPU memory — OpenVINO total … exceeds the WDDM per-process budget …`) when the OpenVINO total is larger. For an integrated GPU the warning also names the registry value above. `cascadia profile-stages` places against the smaller of the two numbers on Windows. If it cannot find the budget of a GPU, it logs a warning and uses the OpenVINO total, which can be more than the budget allows. A cached profile keeps the numbers it was measured with: after you change the budget or see this warning, run it again with `--force`.
