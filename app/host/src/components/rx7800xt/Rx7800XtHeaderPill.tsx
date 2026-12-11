import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../../lib/client';
import { tr } from '../../lib/i18n';
import { useStore } from '../../lib/store';
import en from '../../locales/rx7800xt-en.json';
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

type Rx7800XtPillKey =
  | 'pillLabel'
  | 'pillTooltip'
  | 'levelGreen'
  | 'levelYellow'
  | 'levelOrange'
  | 'levelRed'
  | 'levelOffline';

const LEVEL_KEYS: Record<Rx7800XtHealthLevel | 'OFFLINE', Rx7800XtPillKey> = {
  GREEN: 'levelGreen',
  YELLOW: 'levelYellow',
  ORANGE: 'levelOrange',
  RED: 'levelRed',
  OFFLINE: 'levelOffline',
};

function formatTemplate(template: string, values?: readonly unknown[]): string {
  if (!values) return template;
  return template.replace(/\{(\d+)\}/g, (_, index) => String(values[Number(index)] ?? ''));
}

function rxText(language: string | undefined, key: Rx7800XtPillKey, values?: readonly unknown[]): string {
  if (!language || language === 'ja') {
    const translated = tr(en[key], values);
    const englishDefault = formatTemplate(en[key], values);
    return translated !== englishDefault ? translated : formatTemplate(ja[key], values);
  }
  return tr(en[key], values);
}

function normalizeLevel(raw: unknown): Rx7800XtHealthLevel {
  const upper = String(raw ?? '').toUpperCase();
  if (upper === 'GREEN' || upper === 'YELLOW' || upper === 'ORANGE' || upper === 'RED') return upper;
  return 'GREEN';
}

export function Rx7800XtHeaderPill() {
  const language = useStore((s) => s.language);
  const [health, setHealth] = useState<Rx7800XtHealth | null>(null);
  const [open, setOpen] = useState(false);
  const mountedRef = useRef(true);
  const manualControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      manualControllerRef.current?.abort();
      manualControllerRef.current = null;
    };
  }, []);

  const pollHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<Rx7800XtHealth>('/api/rx7800xt/health', signal);
      if (!mountedRef.current || signal?.aborted) return;
      if (data && typeof data === 'object') {
        setHealth({ ...data, level: normalizeLevel(data.level) });
      }
    } catch {
      if (mountedRef.current && !signal?.aborted) setHealth(null);
    }
  }, []);

  const refreshHealth = useCallback(() => {
    manualControllerRef.current?.abort();
    const controller = new AbortController();
    manualControllerRef.current = controller;
    void pollHealth(controller.signal);
  }, [pollHealth]);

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
    const hasDoc = typeof document !== 'undefined';
    const onVis = () => (hasDoc && document.visibilityState === 'hidden' ? stop() : start());
    if (!hasDoc || document.visibilityState !== 'hidden') start();
    if (hasDoc) document.addEventListener('visibilitychange', onVis);
    return () => { if (hasDoc) document.removeEventListener('visibilitychange', onVis); stop(); };
  }, [pollHealth]);

  const level: Rx7800XtHealthLevel | 'OFFLINE' = health?.level ?? 'OFFLINE';
  const levelLabel = rxText(language, LEVEL_KEYS[level]);
  const tooltip = rxText(language, 'pillTooltip', [levelLabel]);
  const pillLabel = rxText(language, 'pillLabel');

  return (
    <>
      <button type="button" className="telemetry__chip" title={tooltip} aria-label={tooltip} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(true)} style={{ gap: 6 }}>
        <span aria-hidden="true" style={{ width: 8, height: 8, borderRadius: '50%', display: 'inline-block', flexShrink: 0, backgroundColor: DOT_COLORS[level] }} />
        <span>{pillLabel}</span>
      </button>
      {open ? (
        <Suspense fallback={null}>
          <LazyRx7800XtDrawer open={open} onClose={() => setOpen(false)} health={health} onRefreshHealth={refreshHealth} />
        </Suspense>
      ) : null}
    </>
  );
}
