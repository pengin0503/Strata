import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { api } from '../../lib/client';
import ja from '../../locales/rx7800xt-ja.json';

export type Rx7800XtHealthLevel = 'GREEN' | 'YELLOW' | 'ORANGE' | 'RED';

export interface Rx7800XtHealth {
  level: Rx7800XtHealthLevel;
  vramUsedGib?: number;
  vramBudgetGib?: number;
  zeroSsdOk?: boolean;
  sdmaInflight?: number;
  tMemC?: number | null;
  jpyPer1MOut?: number;
  updatedAt?: string;
}

const LazyRx7800XtDrawer = lazy(() =>
  import('./Rx7800XtDrawer').then((m) => ({ default: m.Rx7800XtDrawer })),
);

const DOT_COLORS: Record<Rx7800XtHealthLevel | 'OFFLINE', string> = {
  GREEN: '#22c55e',
  YELLOW: '#eab308',
  ORANGE: '#f97316',
  RED: '#ef4444',
  OFFLINE: '#94a3b8',
};

const LEVEL_LABELS: Record<Rx7800XtHealthLevel | 'OFFLINE', string> = {
  GREEN: ja.levelGreen,
  YELLOW: ja.levelYellow,
  ORANGE: ja.levelOrange,
  RED: ja.levelRed,
  OFFLINE: ja.levelOffline,
};

function normalizeLevel(raw: unknown): Rx7800XtHealthLevel {
  const upper = String(raw ?? '').toUpperCase();
  if (upper === 'GREEN' || upper === 'YELLOW' || upper === 'ORANGE' || upper === 'RED') return upper;
  return 'GREEN';
}

export function Rx7800XtHeaderPill() {
  const [health, setHealth] = useState<Rx7800XtHealth | null>(null);
  const [open, setOpen] = useState(false);

  const pollHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<Rx7800XtHealth>('/api/rx7800xt/health', signal);
      if (data && typeof data === 'object') {
        setHealth({ ...data, level: normalizeLevel(data.level) });
      }
    } catch {
      if (!signal?.aborted) setHealth(null);
    }
  }, []);

  useEffect(() => {
    let controller = new AbortController();
    let timer: ReturnType<typeof setInterval> | null = null;
    const tick = () => {
      controller.abort();
      controller = new AbortController();
      void pollHealth(controller.signal);
    };
    const start = () => { if (timer === null) { tick(); timer = setInterval(tick, 2000); } };
    const stop = () => { if (timer !== null) { clearInterval(timer); timer = null; } controller.abort(); };
    const onVis = () => (document.visibilityState === 'hidden' ? stop() : start());
    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') start();
    document.addEventListener('visibilitychange', onVis);
    return () => { document.removeEventListener('visibilitychange', onVis); stop(); };
  }, [pollHealth]);

  const level: Rx7800XtHealthLevel | 'OFFLINE' = health?.level ?? 'OFFLINE';
  const tooltip = ja.pillTooltip.replace('{0}', LEVEL_LABELS[level]);

  return (
    <>
      <button type="button" className="telemetry__chip" title={tooltip} aria-label={tooltip} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(true)} style={{ gap: 6 }}>
        <span aria-hidden="true" style={{ width: 8, height: 8, borderRadius: '50%', display: 'inline-block', flexShrink: 0, backgroundColor: DOT_COLORS[level] }} />
        <span>{ja.pillLabel}</span>
      </button>
      {open ? (
        <Suspense fallback={null}>
          <LazyRx7800XtDrawer open={open} onClose={() => setOpen(false)} health={health} onRefreshHealth={() => void pollHealth()} />
        </Suspense>
      ) : null}
    </>
  );
}
