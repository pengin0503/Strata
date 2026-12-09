# ASUS TUF GAMING B650-PLUS WIFI — Ryzen 7 9700X iGPU Display + Headless RX 7800 XT BIOS Guide

**Last Updated**: `2026-12-09`  
**Motherboard**: **ASUS TUF GAMING B650-PLUS WIFI** (Socket AM5, AMD B650, UEFI AMI BIOS)  
**CPU / iGPU**: AMD Ryzen 7 9700X (integrated Radeon Graphics `gfx1036`, 2 CUs)  
**dGPU (Compute Target)**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM)  
**Confirmed Operating Policy**: Permanent motherboard **DisplayPort 1.4** wiring (no PC gaming currently planned) + Ubuntu 24.04.5 LTS default workspace `~/Strata`, dedicating **`15872 MiB` (`15.50 GiB`)** of headless VRAM to Strata on the RX 7800 XT.

---

## 1. Rear I/O Port Confirmation (Physical Wiring)

According to the official ASUS TUF GAMING B650-PLUS WIFI specifications ([Tech Specs](https://www.asus.com/motherboards-components/motherboards/tuf-gaming/tuf-gaming-b650-plus-wifi/techspec/)), the rear I/O panel provides:

- **1 x DisplayPort 1.4** (supports up to 8K@60Hz) — **recommended permanent port for your DP cable**
- **1 x HDMI 2.1** (supports up to 4K@60Hz)

### Safe Physical Swap Sequence
1. Power off the PC completely (do **not** hot-swap while changing primary display topology in BIOS).
2. Unplug the DisplayPort cable from the **RX 7800 XT** rear bracket.
3. Plug the DisplayPort cable into the **ASUS TUF GAMING B650-PLUS WIFI** motherboard rear **DisplayPort 1.4** port.
4. Keep the RX 7800 XT fully seated and powered (both 8-pin PCIe power cables connected); leave all video ports on the RX 7800 XT empty.
5. Power on and tap **`Del`** or **`F2`** repeatedly to enter UEFI BIOS.

---

## 2. Exact ASUS UEFI BIOS Settings (`TUF GAMING B650-PLUS WIFI`)

Press **`F7`** inside EZ Mode to switch to **Advanced Mode**, then apply the following settings:

### A. Force Integrated Graphics Active Alongside dGPU
On ASUS AM5 B650 boards, installing a discrete GPU (RX 7800 XT) can auto-disable the Ryzen 7 9700X iGPU unless explicitly enabled:

1. Navigate to **`Advanced` → `NB Configuration`** (on some BIOS revisions: **`Advanced` → `AMD CBS` → `NBIO Common Options` → `GFX Configuration`**).
2. Set **`Integrated Graphics`** (or **`iGPU Configuration`**) to **`Force`** (or **`UMA_SPECIFIED`**).
3. Set **`UMA Frame Buffer Size`** to **`512M`** (reserves only 512 MiB of the 32 GB DDR5-5600 RAM for desktop compositing, leaving ~31.5 GB for Strata host KV/MTP buffers).
4. Set **`Primary Video Device`** to **`IGFX Video`** (ensures BIOS POST, GRUB boot menu, and Ubuntu Wayland/Xorg initialize on the motherboard DisplayPort 1.4 output).

### B. Verify PCIe / Resizable BAR (for RX 7800 XT Compute)
1. Navigate to **`Advanced` → `PCI Subsystem Settings`**.
2. Confirm **`Above 4G Decoding`** = **`Enabled`**.
3. Confirm **`Re-Size BAR Support`** = **`Enabled`** (allows full 16 GiB BAR aperture access under Linux `amdgpu` / KFD).

### C. Save & Exit
1. Press **`F10`** (`Save Changes & Reset`) and confirm **`OK`**.
2. Verify that the ASUS TUF logo and GRUB dual-boot menu now appear cleanly on the monitor attached to the motherboard DisplayPort.

---

## 3. Dual-Boot Impact (Windows 11 vs. Ubuntu 24.04.5 LTS)

| OS | Behavior with Permanent DP on Motherboard (9700X iGPU) | Recommended Strata Cap | Notes |
| :--- | :--- | :---: | :--- |
| **Ubuntu 24.04.5 LTS (ROCm 10.2)** | Desktop renders on 9700X iGPU; RX 7800 XT is **100% headless compute** | **`15872 MiB` (`15.50 GiB`)** | Preferred permanent Day-1 target (`[Linux-ROCm10.2-headless]`, `~/Strata`) |
| **Windows 11 (WDDM)** | Desktop renders on iGPU; no cable swap needed for everyday use | **`14848 MiB` (`14.50 GiB`)** | Keep Win11 WDDM safe cap unchanged; if gaming resumes later, move DP back to RX 7800 XT or use Win11 GPU preference |

> **Important**: Never cross-apply `15872 MiB` to Windows 11 WDDM, and never benchmark Ubuntu headless under `14848 MiB` unless running a controlled A/B baseline.

---

## 4. Ubuntu 24.04.5 LTS Post-Swap Verification (`~/Strata`)

After booting into Ubuntu 24.04.5 LTS, verify that the RX 7800 XT (`gfx1101`) is detected as a headless compute device with zero display allocations:

```bash
cd ~/Strata

# 1. Confirm ROCm 10.2 environment and Agent 2 = gfx1101
bash tools/ROCM-ENV-DOCTOR-LINUX.sh

# 2. Confirm 9700X iGPU display + headless RX 7800 XT (15872 MiB)
bash tools/DETECT-GFX1101-HEADLESS-LINUX.sh

# 3. Inspect DRM connectors (card with DP-1 connected should be iGPU, not RX 7800 XT)
for p in /sys/class/drm/card*-*/status; do echo "$p: $(cat "$p")"; done

# 4. Confirm RX 7800 XT idle VRAM usage is near 0 MiB
amd-smi static --vram
```

Expected result from `tools/DETECT-GFX1101-HEADLESS-LINUX.sh`:
- Profile selected: **`[Linux-ROCm10.2-headless]`**
- Recommended cap: **`STRATA_HIP_SAFE_CAP_MIB=15872`** (`15.50 GiB`)

---

## 5. Troubleshooting

- **Black screen on motherboard DP after swapping**: Power off, move DP back to RX 7800 XT once, enter BIOS (`Del`), set `Integrated Graphics = Force`, `UMA Frame Buffer Size = 512M`, `Primary Video Device = IGFX Video`, press `F10`, power off, then move DP to the motherboard DisplayPort 1.4 port.
- **Ubuntu picks RX 7800 XT for GNOME/Wayland anyway**: Verify `Primary Video Device = IGFX Video` in BIOS and check `lspci -nn | grep -E "VGA|Display"`. Ensure no dummy plug or secondary cable is attached to the RX 7800 XT.
- **Cross-Reference**: See [`RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md`](RX7800XT_WAVE5_AUTO_PIPELINE_GUIDE.md), [`RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md`](RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md), and [`NEXT_ACTION.md`](NEXT_ACTION.md).
