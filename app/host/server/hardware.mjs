/**
 * Hardware detection.
 *
 * Real probes, cross-platform, never fatal: if a command is missing we fall back
 * to Node's os module and a CPU-only verdict. The onboarding wizard shows exactly
 * what was found.
 */
import os from 'node:os';
import { readFile } from 'node:fs/promises';
import { parseCpuTopology, parseWindowsProcessors, parseNvidiaDevices, detectDrmGpus } from './device-probes.mjs';
import { CONTEXT_TOKENS, VARIANTS, footprint } from './catalog.mjs';
import { MODELS_DIR, diskFreeGb, diskTotalGb } from './store.mjs';
import { probe, round } from './util.mjs';
import { utf8Script } from './powershell-utf8.mjs';
import { DX_ADAPTERS_SCRIPT, RX_7800_XT_SAFE_HIP_CAP_GB, RX_7800_XT_SAFE_HIP_CAP_MIB, isRx7800Xt, parseDxAdapters, windowsOtherGpus } from './windows-gpu.mjs';

const GIB = 1024 ** 3;
const KIB_PER_GIB = 1024 ** 2;
const CACHE_TTL_MS = 30_000;
const MEM_AVAIL_RE = /MemAvailable:\s+(\d+)/;
const PAGE_SIZE_RE = /page size of (\d+)/;
const VM_STAT_PAGES_RE = /Pages (?:free|inactive|speculative|purgeable):\s+(\d+)/g;
const LOCAL_SUFFIX_RE = /\.local$/;
const DISPLAY_RE = /display/i;
const APPLE_RE = /apple/i;
const AMD_RE = /amd|radeon/i;
const INTEL_RE = /intel/i;
const NVIDIA_RE = /nvidia/i;
const MB_RE = /MB/i;

const PS_BASE_ARGS = ['-NoProfile', '-NonInteractive', '-Command'];
const PS_CPU_SCRIPT = utf8Script('Get-CimInstance Win32_Processor | Select-Object DeviceID,SocketDesignation,Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress');
const PS_GPU_SCRIPT = utf8Script('Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json -Compress');

let cached = null;
let cachedAt = 0;

export function invalidate() {
  cached = null;
}

/**
 * The last detected hardware, synchronously.
 *
 * Callers that build config (the expert param list, for one) are synchronous and
 * cannot await a detection pass, but they still need to know how many cores the
 * machine has. Returns null before the first detection, so callers must have a
 * sensible fallback rather than assuming a machine shape.
 */
export function cachedHardware() {
  return cached ?? null;
}

function testHardware() {
  const raw = process.env.STRATA_TEST_HARDWARE;
  if (!raw) return null;
  try { const value = JSON.parse(raw); return value && typeof value === 'object' ? value : null; } catch { return null; }
}

export async function detect({ force = false } = {}) {
  const now = Date.now();
  if (!force && cached && now - cachedAt < CACHE_TTL_MS) return cached;

  const platform = process.platform;
  const arch = process.arch;
  // Tests only: STRATA_TEST_HARDWARE='{"totalGb":128,"freeGb":100,"gpus":[...]}' stands in for the probes, so a
  // test about routing or lifecycle does not depend on how much memory the machine running it has.
  const forced = testHardware();
  const forcedTotal = Number(forced?.totalGb);
  const totalGb = Number.isFinite(forcedTotal) && forcedTotal > 0 ? forcedTotal : os.totalmem() / GIB;
  // os.freemem() ignores reclaimable pages, which reads as "0 GB free" on macOS.
  const [freeGbProbe, cpu, gpus] = await Promise.all([
    forced?.freeGb !== undefined ? Promise.resolve(Number(forced.freeGb)) : availableMemoryGb(platform),
    detectCpu(platform),
    Array.isArray(forced?.gpus) ? Promise.resolve(forced.gpus) : detectGpus(platform, totalGb),
  ]);
  const rawFreeGb = Number.isFinite(freeGbProbe) ? freeGbProbe : os.freemem() / GIB;
  const freeGb = Math.max(0, Math.min(totalGb, Number.isFinite(rawFreeGb) ? rawFreeGb : 0));
  const accelerator = pickAccelerator(gpus, cpu, totalGb);

  const hw = {
    probedAt: new Date().toISOString(),
    host: {
      name: os.hostname().replace(LOCAL_SUFFIX_RE, ''),
      platform: platformLabel(platform),
      release: os.release(),
      arch,
      app: process.version,
    },
    cpu,
    processors: cpu.processors,
    memory: {
      totalGb: round(totalGb, 1),
      freeGb: round(freeGb, 1),
      usedGb: round(Math.max(0, totalGb - freeGb), 1),
      pressure: totalGb > 0 && freeGb / totalGb > 0.35 ? 'low' : totalGb > 0 && freeGb / totalGb > 0.18 ? 'medium' : 'high',
    },
    disk: {
      path: MODELS_DIR,
      totalGb: round(diskTotalGb(MODELS_DIR), 0),
      freeGb: round(diskFreeGb(MODELS_DIR), 0),
      modelsDir: MODELS_DIR,
    },
    gpus,
    accelerator,
    checks: [],
    verdict: { ok: true, headline: '', detail: '' },
    recommendedVariantId: '',
  };

  hw.checks = buildChecks(hw);
  hw.verdict = buildVerdict(hw);
  hw.recommendedVariantId = recommend(hw);

  cached = hw;
  cachedAt = Date.now();
  return hw;
}

/** Reclaimable memory, not just the free list. */
export async function availableMemoryGb(platform) {
  if (platform === 'linux') {
    try {
      const raw = await readFile('/proc/meminfo', 'utf8');
      const available = Number(MEM_AVAIL_RE.exec(raw)?.[1]);
      return Number.isFinite(available) && available > 0 ? available / KIB_PER_GIB : null;
    } catch { return null; }
  }
  if (platform !== 'darwin') return null;
  const out = await probe('vm_stat', []);
  if (!out) return null;
  const pageSize = Number(PAGE_SIZE_RE.exec(out)?.[1] ?? 4096);
  let reclaimable = 0;
  VM_STAT_PAGES_RE.lastIndex = 0;
  for (let m; (m = VM_STAT_PAGES_RE.exec(out)) !== null;) reclaimable += Number(m[1]);
  return reclaimable ? (reclaimable * pageSize) / GIB : null;
}

async function detectCpu(platform) {
  const logical = os.cpus(), threads = logical.length || 1;
  let model = logical[0]?.model?.trim() ?? 'Unknown processor';
  const ghz = round((logical[0]?.speed ?? 0) / 1000, 2);
  let processors = [];
  if (platform === 'darwin') {
    const [brand, physical, threadCount, packages] = await Promise.all([
      probe('sysctl', ['-n', 'machdep.cpu.brand_string']),
      probe('sysctl', ['-n', 'hw.physicalcpu']),
      probe('sysctl', ['-n', 'hw.logicalcpu']),
      probe('sysctl', ['-n', 'hw.packages']),
    ]);
    if (brand) model = brand;
    const cores = Number(physical), count = Number(packages), totalThreads = Number(threadCount) || threads;
    if (cores > 0 && count > 0 && cores % count === 0 && totalThreads % count === 0) {
      const logicalIds = count === 1 ? logical.map((_, index) => index) : null;
      processors = Array.from({ length: count }, (_, i) => ({
        id: `socket-${i}`, socket: String(i), model, cores: cores / count, threads: totalThreads / count, arch: process.arch, ghz,
        ...(logicalIds ? { logicalIds } : {}),
      }));
    }
  } else if (platform === 'linux') {
    const raw = await probe('lscpu', ['-b', '-p=CPU,CORE,SOCKET']);
    const names = new Map();
    try {
      for (const block of (await readFile('/proc/cpuinfo', 'utf8')).split(/\n\s*\n/)) {
        let physicalId = '', modelName = '';
        for (const line of block.split('\n')) {
          const i = line.indexOf(':');
          if (i < 0) continue;
          const k = line.slice(0, i).trim();
          if (k === 'physical id') physicalId = line.slice(i + 1).trim();
          else if (k === 'model name') modelName = line.slice(i + 1).trim();
        }
        if (physicalId && modelName) names.set(physicalId, modelName);
      }
    } catch {}
    processors = parseCpuTopology(raw, model, process.arch, ghz, names);
  } else if (platform === 'win32') {
    const raw = await probe('powershell.exe', [...PS_BASE_ARGS, PS_CPU_SCRIPT]);
    processors = parseWindowsProcessors(raw, process.arch);
  }
  const names = new Set();
  let totalCores = 0, totalThreads = 0;
  for (const p of processors) {
    names.add(p.model);
    totalCores += p.cores;
    totalThreads += p.threads;
  }
  const uniqueNames = [...names];
  return {
    model: uniqueNames.length === 1 ? uniqueNames[0] : uniqueNames.length > 1 ? uniqueNames.join(' + ') : model,
    cores: processors.length ? totalCores : threads,
    threads: processors.length ? totalThreads : threads,
    arch: process.arch,
    ghz,
    processors,
    topologyKnown: !!processors.length,
  };
}

async function detectGpus(platform, totalGb) {
  const gpus = [];

  if (platform === 'darwin') {
    const raw = await probe('system_profiler', ['SPDisplaysDataType', '-json'], 8000);
    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        const list = parsed?.SPDisplaysDataType ?? [];
        list.forEach((g, i) => {
          const name = g.sppci_model ?? g._name ?? 'Apple GPU';
          if (!name || DISPLAY_RE.test(name)) return;
          const cores = Number(g.sppci_cores) || 0;
          const isApple = APPLE_RE.test(name);
          const unified = isApple && process.arch === 'arm64';
          const vramText = String(g.sppci_vram ?? g.spdisplays_vram ?? '');
          gpus.push({
            id: `metal:${i}`,
            index: i,
            vendor: isApple ? 'apple' : AMD_RE.test(name) ? 'amd' : INTEL_RE.test(name) ? 'intel' : 'unknown',
            name: cores ? `${name} (${cores}-core GPU)` : name,
            // Apple silicon shares system memory; Metal's default wired limit is ~75%.
            vramGb: unified ? round(totalGb * 0.75, 1) : (Number.parseFloat(vramText) || 0) * (MB_RE.test(vramText) ? 1 / 1024 : 1),
            unified,
            backend: 'metal',
          });
        });
      } catch {
        /* fall through */
      }
    }
    if (!gpus.length && process.arch === 'arm64') {
      const chip = await probe('sysctl', ['-n', 'machdep.cpu.brand_string']);
      gpus.push({
        id: 'metal:0',
        index: 0,
        vendor: 'apple',
        name: chip || 'Apple silicon GPU',
        vramGb: round(totalGb * 0.75, 1),
        unified: true,
        backend: 'metal',
      });
    }
  }

  const smi = await probe('nvidia-smi', ['--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version', '--format=csv,noheader,nounits']);
  gpus.push(...parseNvidiaDevices(smi));
  if (platform === 'linux') {
    const drm = await detectDrmGpus();
    const normBus = (b) => typeof b === 'string' ? b.trim().toLowerCase().replace(/^00000000:/, '0000:') : '';
    const byBus = new Map();
    for (const g of gpus) {
      const key = normBus(g.busId);
      if (key) byBus.set(key, g);
    }
    for (const gpu of drm) {
      const key = normBus(gpu.busId);
      const existing = key ? byBus.get(key) : null;
      if (existing) {
        existing.sensorPath = gpu.sensorPath;
        continue;
      }
      if (gpu.vendor === 'amd' && gpu.sensorPath) {
        try {
          const devId = (await readFile(`${gpu.sensorPath}/device`, 'utf8')).trim().toLowerCase();
          if (devId) gpu.deviceId = devId;
          if (devId === '0x747e') gpu.arch = 'gfx1101';
        } catch {}
        if (!(Number(gpu.vramGb) > 0)) {
          try {
            const vramBytes = Number((await readFile(`${gpu.sensorPath}/mem_info_vram_total`, 'utf8')).trim());
            if (Number.isFinite(vramBytes) && vramBytes > 0) gpu.vramGb = round(vramBytes / GIB, 1);
          } catch {}
        }
      }
      gpus.push(gpu);
    }
    // Tag AMD integrated GPUs (e.g. Ryzen 7 9700X Raphael/Granite Ridge iGPU <= 4 GB) as unified
    // when a discrete GPU (>= 8 GB or PCI 0x747e) is present, and order discrete GPUs first.
    const hasDiscrete = gpus.some((g) => !g.unified && (g.vramGb >= 8 || g.deviceId === '0x747e'));
    if (hasDiscrete) {
      for (const g of gpus) {
        if (g.vendor === 'amd' && g.deviceId !== '0x747e' && g.vramGb <= 4) {
          g.unified = true;
        }
      }
    }
    gpus.sort((a, b) => Number(Boolean(a.unified)) - Number(Boolean(b.unified)) || (b.vramGb ?? 0) - (a.vramGb ?? 0));
  }
  if (platform === 'win32') {
    const raw = await probe('powershell.exe', [...PS_BASE_ARGS, PS_GPU_SCRIPT]);
    if (raw) try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') throw new Error('empty');
      const hasNvidia = gpus.some(g => g.vendor === 'nvidia');
      const rows = (Array.isArray(parsed) ? parsed : [parsed]).filter(row => row?.Name && !(hasNvidia && NVIDIA_RE.test(row.Name)));
      const dx = rows.length ? parseDxAdapters(await probe('powershell.exe', [...PS_BASE_ARGS, DX_ADAPTERS_SCRIPT], 8000)) : [];
      for (const card of windowsOtherGpus(rows, dx)) gpus.push({ ...card, index: gpus.length, unified: false, backend: 'vulkan' });
    } catch {}
  }
  for (let i = 0; i < gpus.length; i++) gpus[i].index = i;

  return gpus;
}

function pickAccelerator(gpus, cpu, totalGb) {
  let best = null;
  for (const g of gpus) {
    if (g?.backend !== 'cpu' && (!best || (Number(g.vramGb) || 0) > (Number(best.vramGb) || 0))) best = g;
  }
  if (best) {
    return {
      backend: best.backend,
      label: best.name,
      usableVramGb: best.vramGb,
      unified: best.unified,
      ...(isRx7800Xt(best) ? { safeHipCapMib: RX_7800_XT_SAFE_HIP_CAP_MIB, safeHipCapGb: RX_7800_XT_SAFE_HIP_CAP_GB } : {}),
    };
  }
  return {
    backend: 'cpu',
    label: `${cpu.model.split('@')[0].trim()} (CPU only)`,
    usableVramGb: round(totalGb * 0.5, 1),
    unified: true,
  };
}

function buildChecks(hw) {
  const checks = [];
  const accel = hw.accelerator;

  checks.push(
    accel.backend === 'cpu'
      ? {
          id: 'gpu',
          label: 'GPU and driver',
          state: 'warn',
          detail: 'No GPU accelerator found — Strata will run on the CPU',
          value: accel.label,
        }
      : {
          id: 'gpu',
          label: 'GPU and driver',
          state: 'pass',
          detail: 'Compatible GPU found',
          value: `${accel.label} · ${accel.backend}`,
        },
  );

  const total = hw.memory.totalGb;
  checks.push(
    total >= 32
      ? { id: 'memory', label: 'System memory', state: 'pass', detail: 'Enough for recommended model', value: `${Math.round(total)} GB` }
      : total >= 16
        ? { id: 'memory', label: 'System memory', state: 'pass', detail: 'Enough for the smallest model', value: `${Math.round(total)} GB` }
        : { id: 'memory', label: 'System memory', state: 'fail', detail: 'Below the 16 GB minimum', value: `${Math.round(total)} GB` },
  );

  const cores = hw.cpu.cores;
  checks.push(
    cores >= 8
      ? { id: 'cpu', label: 'CPU', state: 'pass', detail: 'Supported', value: `${cores} cores` }
      : cores >= 4
        ? { id: 'cpu', label: 'CPU', state: 'pass', detail: 'Supported, slower prompt reading', value: `${cores} cores` }
        : { id: 'cpu', label: 'CPU', state: 'warn', detail: 'Few cores — expect slow prompt reading', value: `${cores} cores` },
  );

  const free = hw.disk.freeGb;
  checks.push(
    free >= 60
      ? { id: 'storage', label: 'Free storage', state: 'pass', detail: 'Space available', value: `${Math.round(free)} GB free` }
      : free >= 25
        ? { id: 'storage', label: 'Free storage', state: 'pass', detail: 'Enough for one model', value: `${Math.round(free)} GB free` }
        : { id: 'storage', label: 'Free storage', state: 'warn', detail: 'Tight — pick the smallest variant', value: `${Math.round(free)} GB free` },
  );

  return checks;
}

function buildVerdict(hw) {
  const failed = hw.checks.filter((c) => c.state === 'fail');
  const warned = hw.checks.filter((c) => c.state === 'warn');
  if (failed.length) {
    return {
      ok: false,
      headline: 'This computer is below the minimum.',
      detail: `${failed.map((f) => f.label).join(' and ')} need attention before a model will fit.`,
    };
  }
  if (warned.length) {
    return {
      ok: true,
      headline: 'This computer can run Strata.',
      detail: `${warned.map((w) => w.label).join(' and ')} ${warned.length > 1 ? 'are' : 'is'} a limit — Strata will pick a lighter model.`,
    };
  }
  return {
    ok: true,
    headline: 'This computer can run Strata comfortably.',
    detail: 'Everything needed for the recommended model is present.',
  };
}

/**
 * Recommend the heaviest variant that still fits fast memory at the default
 * context, using the same footprint maths the tuning screen shows. When nothing
 * fits, fall back to the smallest tier rather than the biggest.
 */
function recommend(hw) {
  const usable = hw.accelerator.unified
    ? hw.memory.totalGb * 0.72
    : hw.accelerator.usableVramGb + hw.memory.totalGb * 0.35;
  const ctx = CONTEXT_TOKENS.recommended;

  let bestViable = null, bestViableGb = -1;
  let smallest = null, smallestGb = Infinity;
  for (const v of VARIANTS) {
    const totalGb = footprint(v, ctx).totalGb;
    if (totalGb <= usable && totalGb > bestViableGb) { bestViable = v; bestViableGb = totalGb; }
    if (totalGb < smallestGb) { smallest = v; smallestGb = totalGb; }
  }
  return bestViable?.id ?? smallest?.id ?? VARIANTS[0].id;
}

function platformLabel(platform) {
  return platform === 'darwin' ? 'macOS' : platform === 'win32' ? 'Windows' : platform === 'linux' ? 'Linux' : platform;
}
