# RX 7800 XT (`gfx1101`) Personal Fork — Agent Entry Point (`pengin0503/Strata`)

> **STOP AND READ FIRST (for `agy` and all coding/benchmark agents):**
> Before touching code, writing patches, or running benchmarks on this fork, read these two authoritative files in order:
> 1. **[`docs/RX7800XT_MEASURED_LEDGER.md`](docs/RX7800XT_MEASURED_LEDGER.md)** — Every measured win, **every confirmed failure / do-not-retry trap**, Windows HIP build pitfalls, and the active optimization backlog.
> 2. **[`docs/NEXT_ACTION.md`](docs/NEXT_ACTION.md)** — The **single active runbook** for what to build and measure next on the Windows 11 PC.

## Hard Target & Non-Negotiable Invariants
- **Only Target Hardware (stock-clocked, NO GPU/CPU/RAM overclocking):**
  - GPU: **AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, 64 MiB Infinity Cache, 16 GB VRAM / Safe HIP Cap `14848 MiB` = `14.50 GiB`)**
  - CPU: **AMD Ryzen 7 9700X (8C/16T Zen 5, AVX-512; iGPU handles display output)**
  - RAM: **32 GB DDR5-5600** | OS: **Windows 11** | ROCm: **TheRock / ROCm 10.2 (`K:\Strata\.rocm-win`)**
- **Absolute Engineering Rules:**
  1. **`GPU_MAX_HW_QUEUES` MUST BE UNSET** for Qwen4-35B-A3B (`=1` degrades 16K prefill by **-38.1%**; NEVER `=6` per TheRock #9306).
  2. **All new optimization switches MUST default OFF (opt-in)** until proven faster with acceptable KLD on real hardware.
  3. **Accuracy gates:** Exact paths `ΔKLD = 0` (bit-identical greedy tokens); non-exact paths `ΔKLD ≤ 0.004` (hard cap `0.006`).
  4. **Zero-Spill & Zero extra SSD wear:** No AMDGPU flat-scratch register spills; `0 B` additional SSD write/read burden on Qwen4-35B-A3B.
  5. **`ink_*` / `inkling2` files untouched** unless explicitly requested.
  6. **Consolidated PR workflow, NO GitHub Releases or git tags.**
  7. **Never re-test confirmed dead ends** (`STRATA_QSA_SEL_BATCH=64`, `STRATA_L2_PF=2`, post-hoc `alesha-v3` looping on Qwen4-35B-A3B, 7-worker CPU pool, `lm_head_lora_proj_b_kernel MAX_T=8`, global `STRATA_EXP_MODE=7` on `p16k`, DFlash2 on `ja`, `STRATA_RDNA3_BF16_FA=1`, `STRATA_GDN_MMA=1 + STRATA_GDN_CHUNKED=1`, `--spec 4`) without a new architectural reason — see `docs/RX7800XT_MEASURED_LEDGER.md`.
  8. **Always persist cross-chat memory:** Log new measured results (wins AND failures) into `docs/RX7800XT_MEASURED_LEDGER.md`, and keep the **Snapshot below** and `docs/NEXT_ACTION.md` updated at the end of every session so new chats inherit all experience automatically.

## Current State & Local Assets Snapshot (Auto-Loaded Every Chat — Updated 2026-12-07)
- **Active Branch / Head:** `rx7800xt-opt` (PR #20 merged; summary in `docs/RX7800XT_2026-12-07_SUMMARY.md`).
- **Best Measured Records (`SC117 GSQ-RCO IQ3_XXS + PLE Q5_1`, `--expert-cache 7650` = `8,768 slots` / 85.6% VRAM):**
  - `ja` 32K (no LoRA): **`126.42 tok/s`** | `ja` 32K (GPU LoRA): **`109.73 tok/s`** | `code` 32K (GPU LoRA): **`161.03 tok/s`** | `p16k` (GPU LoRA): **`3,904.19 tok/s`** (chunk **`4,092.4`**).
  - Recommended opt-in flags: `STRATA_EXP_MODE_DEC=7` (decode-only LDS MoE `gate/up`+`down`), `STRATA_DECODE_MEGA_FUSE=1`, `STRATA_QSA_DECODE_PERMLANE=1`, `STRATA_GDN_STATE_VEC2=1`, `STRATA_PF_HC_FUSE=1`, `STRATA_GDN_CHUNKED=1`, `STRATA_GDN_FUSE_GFX11=1`.
- **Verified Local Paths (check these first; do NOT assume assets are missing):**
  - Primary binary: `K:\Strata\build-gfx1101-verify\strata.exe` | Standalone q4-lite: `K:\Strata\build-q4lite-standalone\strata-q4-lite.exe`
  - PR #20 IQ3_XXS stack: `D:\Models\Qwen4-35B-A3B-PR20\` (`qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf`, `pack-iq3xxs`, `qwen4-35b-a3b-multilingual-fix.lhl`, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf`)
  - MTP & optimal profile: `K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4` and `K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin`
  - Other local models: `D:\Models\Gemma4`, `D:\Models\MiniCPM5-15B-A2.5B`, `K:\Qwen4-35B-A3B\UD-IQ3_S`, `K:\Models\Qwen4-Balanced-Abliterated` (measured `64.79 / 68.54 tok/s` — slower than `IQ3_XXS`).
- **Windows 11 Build / Run / Git Pitfalls:**
  - Always prepend `K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin;K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin` to `PATH` (prevents `0xC06D007E`), plus Windows SDK `mt.exe` dir for `ninja`.
  - Use `git -c http.sslBackend=openssl push ...` to avoid Windows schannel `SEC_E_UNTRUSTED_ROOT`.
  - Never kill `strata.exe` mid-run (degrades WDDM SDMA until PC reboot).

---

# AGENTS.md

Version 0.2.24, engine 0.1.70. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.24-windows-x64-setup.exe`, `Strata-0.2.24-linux-x64.AppImage`, `Strata-0.2.24-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
