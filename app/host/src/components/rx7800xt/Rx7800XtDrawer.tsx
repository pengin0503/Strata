import { useCallback, useEffect, useId, useState } from 'react';
import { Btn, Dialog, Panel, PanelHead, Pill, Seg } from '../ui';
import { api } from '../../lib/client';
import ja from '../../locales/rx7800xt-ja.json';
import type { Rx7800XtHealth, Rx7800XtHealthLevel } from './Rx7800XtHeaderPill';

type DrawerTab = 'health' | 'tune' | 'tools';
type UltraKpiLevel = 'GREEN' | 'YELLOW' | 'RED' | 'UNKNOWN';
type GovernorState = 'normal' | 'guarded' | 'degraded' | 'critical';

interface ProfileItem { id: string; name: string; labelKey?: keyof typeof ja; active?: boolean; }
interface ProfilesResponse { activeId?: string; mtpEnabled?: boolean; mtpRefreshDate?: string; profiles: ProfileItem[]; }
interface BootCheckItem { id: string; label: string; ok: boolean; detail: string; }
interface BootCheckResponse { ok: boolean; items: BootCheckItem[]; }
interface TelemetryResponse {
  source?: string;
  tbp_watts?: number | null;
  t_mem_c?: number | null;
  vram_global_used_mib?: number | null;
  dxgi_budget_mib?: number | null;
  ladder_state?: string;
  session_jpy?: number;
}
interface BilingualText {
  ja: string;
  en: string;
}
interface UltraTelemetryAlert {
  id: string;
  kpi: string;
  code: string;
  severity: UltraKpiLevel;
  title: BilingualText;
  message: BilingualText;
  action: BilingualText;
}
interface UltraTelemetryResponse {
  schemaVersion?: string;
  overall?: {
    level?: UltraKpiLevel;
    scorePct?: number;
    achievedCount?: number;
    evaluatedCount?: number;
    totalKpis?: number;
    allGreen?: boolean;
    statusLabel?: BilingualText;
  };
  kpis?: {
    context?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetCtxTokens?: number;
      effectiveCtxTokens?: number | null;
      activeCtxTokens?: number | null;
      zeroSsdMaintained?: boolean;
    };
    cacheHit?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetHitRatePct?: number;
      hitRatePct?: number | null;
      topMissReason?: string | null;
    };
    thinkingReduction?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetReductionPct?: number;
      reductionPct?: number | null;
      nrpSavedTokens?: number | null;
      earlyExitCount?: number;
      qualityAlerts?: number;
    };
    vramPacking?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      vramCapGib?: number;
      vramCapMib?: number;
      vramUsedGib?: number | null;
      vramUsedMib?: number | null;
      packingPct?: number | null;
      expertResidencyPct?: number | null;
      capExceeded?: boolean;
    };
    hostRamHeadroom?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      totalRamGib?: number;
      freeRamGib?: number | null;
      greenMinFreeGib?: number;
    };
  };
  alerts?: UltraTelemetryAlert[];
  drawer?: {
    level?: UltraKpiLevel;
    achieved_kpis?: string;
    zero_ssd_ok?: boolean;
    ctx_tokens?: number | null;
    cache_hit_pct?: number | null;
    thinking_reduction_pct?: number | null;
    vram_packing_pct?: number | null;
    expert_residency_pct?: number | null;
    free_ram_gib?: number | null;
  };
  pareto?: {
    dominant?: boolean;
    tier?: string;
    label?: BilingualText;
  };
}
interface GovernorStatusResponse {
  state?: GovernorState;
  reserveMode?: 'default' | 'heavy_dev' | string;
  reservedFreeRamGiB?: number;
  cpuWorkers?: number;
  kvFormat?: string;
  kvSwitchProposed?: boolean;
  inferenceProcessPreserved?: boolean;
  telemetry?: {
    totalRamGiB?: number;
    freeRamGiB?: number;
    vramUsedGiB?: number;
  };
  invariants?: {
    zeroSsd?: boolean;
    vramSafe?: boolean;
    ramHeadroomOk?: boolean;
  };
}

const PROFILE_FALLBACK_KEYS: Record<string, keyof typeof ja> = {
  balanced_40_40_20: 'presetBalanced404020',
  vram_fast_256k: 'presetVramFast256k',
  max_ctx_1m: 'presetMaxCtx1m',
};

function profileLabel(profile: ProfileItem): string {
  if (profile.labelKey && ja[profile.labelKey]) return ja[profile.labelKey];
  const fallbackKey = PROFILE_FALLBACK_KEYS[profile.id];
  if (fallbackKey && ja[fallbackKey]) return ja[fallbackKey];
  return profile.name;
}

function pillTone(level?: Rx7800XtHealthLevel): 'accent' | 'warn' | 'danger' | 'plain' {
  if (level === 'GREEN') return 'accent';
  if (level === 'YELLOW' || level === 'ORANGE') return 'warn';
  if (level === 'RED') return 'danger';
  return 'plain';
}

function ultraLevelTone(level?: UltraKpiLevel): 'accent' | 'warn' | 'danger' | 'plain' {
  if (level === 'GREEN') return 'accent';
  if (level === 'YELLOW') return 'warn';
  if (level === 'RED') return 'danger';
  return 'plain';
}

function governorStateLabel(state?: GovernorState): string {
  if (state === 'normal') return ja.ultraGovernorNormal;
  if (state === 'guarded') return ja.ultraGovernorGuarded;
  if (state === 'degraded') return ja.ultraGovernorDegraded;
  if (state === 'critical') return ja.ultraGovernorCritical;
  return '—';
}

function formatTokensCompact(tokens?: number | null): string {
  if (tokens === null || tokens === undefined || !Number.isFinite(tokens)) return '—';
  if (tokens >= 1000 && tokens % 1000 === 0) return `${Math.round(tokens / 1000)}K`;
  return Math.round(tokens).toLocaleString('en-US');
}

function levelText(level?: Rx7800XtHealthLevel): string {
  if (level === 'GREEN') return ja.levelGreen;
  if (level === 'YELLOW') return ja.levelYellow;
  if (level === 'ORANGE') return ja.levelOrange;
  if (level === 'RED') return ja.levelRed;
  return ja.levelOffline;
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="row row--between" style={{ paddingBlock: 6 }}>
      <dt className="small muted">{label}</dt>
      <dd className="strong num" style={{ margin: 0 }}>{value}</dd>
    </div>
  );
}

export function Rx7800XtDrawer({
  open,
  onClose,
  health,
  onRefreshHealth,
}: {
  open: boolean;
  onClose: () => void;
  health: Rx7800XtHealth | null;
  onRefreshHealth: () => void;
}) {
  const panelId = useId();
  const [tab, setTab] = useState<DrawerTab>('health');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [profiles, setProfiles] = useState<ProfilesResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [bootCheck, setBootCheck] = useState<BootCheckResponse | null>(null);
  const [ultraTelemetry, setUltraTelemetry] = useState<UltraTelemetryResponse | null>(null);
  const [governorStatus, setGovernorStatus] = useState<GovernorStatusResponse | null>(null);

  const loadProfiles = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<ProfilesResponse>('/api/rx7800xt/profiles');
      if (!signal?.aborted) setProfiles(data);
    } catch {
      if (!signal?.aborted) setProfiles(null);
    }
  }, []);

  const loadTelemetry = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<TelemetryResponse>('/api/rx7800xt/telemetry');
      if (!signal?.aborted) setTelemetry(data);
    } catch {
      if (!signal?.aborted) setTelemetry(null);
    }
  }, []);

  const loadBootCheck = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<BootCheckResponse>('/api/rx7800xt/boot-check');
      if (!signal?.aborted) setBootCheck(data);
    } catch {
      if (!signal?.aborted) setBootCheck(null);
    }
  }, []);

  const loadUltraTelemetry = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<UltraTelemetryResponse>('/api/rx7800xt/ultra/telemetry', signal);
      if (!signal?.aborted) setUltraTelemetry(data);
    } catch {
      if (!signal?.aborted) setUltraTelemetry(null);
    }
  }, []);

  const loadGovernorStatus = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<GovernorStatusResponse>('/api/rx7800xt/governor/status', signal);
      if (!signal?.aborted) setGovernorStatus(data);
    } catch {
      if (!signal?.aborted) setGovernorStatus(null);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    const ac = new AbortController();
    setNotice('');
    setError('');
    if (tab === 'health') {
      void loadTelemetry(ac.signal);
      void loadBootCheck(ac.signal);
      void loadUltraTelemetry(ac.signal);
      void loadGovernorStatus(ac.signal);
    }
    if (tab === 'tools') void loadProfiles(ac.signal);
    return () => ac.abort();
  }, [open, tab, loadBootCheck, loadGovernorStatus, loadProfiles, loadTelemetry, loadUltraTelemetry]);

  async function runAction(fn: () => Promise<void>, okMessage: string) {
    if (busy) return;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      await fn();
      setNotice(okMessage);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const driveTempCheck = bootCheck?.items?.find((i) => i.id === 'strata_drive_temp');
  const driveTempValue = driveTempCheck
    ? (driveTempCheck.ok ? ja.metricDriveTempUnset : ja.metricDriveTempSet.replace('{0}', driveTempCheck.detail))
    : '—';
  const activeTabLabel = tab === 'health' ? ja.tabHealth : tab === 'tune' ? ja.tabTune : ja.tabTools;

  const ultraCtx = ultraTelemetry?.kpis?.context;
  const ultraCache = ultraTelemetry?.kpis?.cacheHit;
  const ultraThinking = ultraTelemetry?.kpis?.thinkingReduction;
  const ultraVram = ultraTelemetry?.kpis?.vramPacking;
  const ultraRam = ultraTelemetry?.kpis?.hostRamHeadroom;
  const ultraAlerts = ultraTelemetry?.alerts ?? [];

  const ultraZeroSsdOk =
    ultraCtx?.zeroSsdMaintained ??
    ultraTelemetry?.drawer?.zero_ssd_ok ??
    governorStatus?.invariants?.zeroSsd ??
    (health?.zeroSsdOk !== false);

  const effectiveCtxTokens = ultraCtx?.effectiveCtxTokens ?? ultraTelemetry?.drawer?.ctx_tokens ?? null;
  const targetCtxTokens = ultraCtx?.targetCtxTokens ?? 512_000;
  const ultraContextValue =
    effectiveCtxTokens !== null
      ? ja.ultraMetricContextValue
          .replace('{0}', formatTokensCompact(effectiveCtxTokens))
          .replace('{1}', formatTokensCompact(targetCtxTokens))
          .replace('{2}', ultraZeroSsdOk ? ja.ultraZeroSsdBadgeOk : ja.ultraZeroSsdBadgeWarn)
      : '—';

  const isFin = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
  const ultraVramUsedGib = ultraVram?.vramUsedGib ?? governorStatus?.telemetry?.vramUsedGiB ?? null;
  const ultraVramCapGib = isFin(ultraVram?.vramCapGib) && ultraVram.vramCapGib > 0 ? ultraVram.vramCapGib : 14.5;
  const ultraVramPackingPct = ultraVram?.packingPct ?? ultraTelemetry?.drawer?.vram_packing_pct ?? null;
  const ultraVramValue =
    isFin(ultraVramUsedGib)
      ? ja.ultraMetricVramValue
          .replace('{0}', ultraVramUsedGib.toFixed(2))
          .replace('{1}', ultraVramCapGib.toFixed(2))
          .replace('{2}', (isFin(ultraVramPackingPct) ? ultraVramPackingPct : (ultraVramUsedGib / ultraVramCapGib) * 100).toFixed(1))
      : '—';

  const cacheHitPct = ultraCache?.hitRatePct ?? ultraTelemetry?.drawer?.cache_hit_pct ?? null;
  const ultraCacheValue =
    isFin(cacheHitPct)
      ? ja.ultraMetricCacheHitValue.replace('{0}', cacheHitPct.toFixed(3))
      : '—';

  const thinkingReductionPct =
    ultraThinking?.reductionPct ?? ultraTelemetry?.drawer?.thinking_reduction_pct ?? null;
  const thinkingQualityAlerts = ultraThinking?.qualityAlerts ?? 0;
  const ultraThinkingValue =
    isFin(thinkingReductionPct)
      ? ja.ultraMetricThinkingValue
          .replace('{0}', thinkingReductionPct.toFixed(1))
          .replace('{1}', String(thinkingQualityAlerts))
      : '—';

  const govReserveMode = governorStatus?.reserveMode === 'heavy_dev' ? 'heavy_dev' : 'default';
  const govReservedFreeGib =
    isFin(governorStatus?.reservedFreeRamGiB) ? governorStatus.reservedFreeRamGiB : (govReserveMode === 'heavy_dev' ? 8.5 : 6.5);
  const govModeLabel =
    govReserveMode === 'heavy_dev' ? ja.ultraGovernorModeHeavyDev : ja.ultraGovernorModeDefault;
  const ultraGovernorValue = governorStatus?.state
    ? ja.ultraMetricGovernorValue
        .replace('{0}', governorStateLabel(governorStatus.state))
        .replace('{1}', govReservedFreeGib.toFixed(2))
        .replace('{2}', govModeLabel)
    : '—';

  const freeRamGib =
    governorStatus?.telemetry?.freeRamGiB ??
    ultraRam?.freeRamGib ??
    ultraTelemetry?.drawer?.free_ram_gib ??
    null;
  const totalRamGib = isFin(governorStatus?.telemetry?.totalRamGiB) ? governorStatus.telemetry.totalRamGiB : isFin(ultraRam?.totalRamGib) ? ultraRam.totalRamGib : 32.0;
  const ultraRamHeadroomValue =
    isFin(freeRamGib)
      ? ja.ultraMetricRamHeadroomValue
          .replace('{0}', freeRamGib.toFixed(2))
          .replace('{1}', totalRamGib.toFixed(2))
          .replace('{2}', govReservedFreeGib.toFixed(2))
      : '—';

  const ultraOverallLevel: UltraKpiLevel =
    ultraTelemetry?.overall?.level ?? ultraTelemetry?.drawer?.level ?? 'UNKNOWN';
  const ultraScoreBadgeText =
    ultraTelemetry?.overall?.evaluatedCount && ultraTelemetry.overall.evaluatedCount > 0
      ? ja.ultraScoreBadge
          .replace('{0}', String(ultraTelemetry.overall.achievedCount ?? 0))
          .replace('{1}', String(ultraTelemetry.overall.totalKpis ?? 5))
      : ja.ultraAwaiting;

  const paretoDominant =
    ultraTelemetry?.pareto?.dominant ?? Boolean(ultraTelemetry?.overall?.allGreen);

  return (
    <Dialog
      open={open}
      onClose={onClose}
      sheet
      wide
      title={ja.drawerTitle}
      headerActions={
        <span
          role="status"
          aria-live="polite"
          aria-label={ja.pillTooltip.replace('{0}', levelText(health?.level))}
        >
          <Pill tone={pillTone(health?.level)} dot>{levelText(health?.level)}</Pill>
        </span>
      }
      actions={
        <>
          <Btn
            size="sm"
            icon="refresh"
            disabled={busy}
            aria-label={ja.refresh}
            aria-busy={busy}
            onClick={() => {
              onRefreshHealth();
              if (tab === 'health') {
                void loadTelemetry();
                void loadBootCheck();
                void loadUltraTelemetry();
                void loadGovernorStatus();
              }
              if (tab === 'tools') void loadProfiles();
            }}
          >
            {ja.refresh}
          </Btn>
          <Btn variant="primary" aria-label={ja.close} onClick={onClose}>{ja.close}</Btn>
        </>
      }
    >
      <div className="stack" style={{ gap: 14 }}>
        <Seg<DrawerTab>
          value={tab}
          onChange={setTab}
          panelId={panelId}
          ariaLabel={ja.drawerTitle}
          options={[
            { value: 'health', label: ja.tabHealth, icon: 'shield' },
            { value: 'tune', label: ja.tabTune, icon: 'gauge' },
            { value: 'tools', label: ja.tabTools, icon: 'sliders' },
          ]}
        />
        {notice ? <p className="small" role="status" aria-live="polite" style={{ margin: 0 }}>{notice}</p> : null}
        {error ? <p className="small inline-error" role="alert" aria-live="assertive" style={{ margin: 0 }}>{error}</p> : null}
        <div
          id={panelId}
          role="tabpanel"
          aria-label={activeTabLabel}
          aria-busy={busy}
          tabIndex={0}
          className="stack"
          style={{ gap: 12 }}
        >
          {tab === 'health' ? (
            <>
              <section aria-label={ja.healthCardTitle}>
                <Panel pad>
                  <PanelHead title={ja.healthCardTitle} sub={ja.healthCardSub} icon="activity" />
                  <dl className="stack" style={{ gap: 2, marginTop: 8, marginBottom: 0 }}>
                    <MetricRow label={ja.metricVram} value={isFin(health?.vramUsedGib) ? `${health.vramUsedGib.toFixed(2)} / ${(isFin(health?.vramBudgetGib) ? health.vramBudgetGib : 14.5).toFixed(2)} GiB` : '—'} />
                    <MetricRow label={ja.metricZeroSsd} value={health?.zeroSsdOk === false ? ja.metricZeroSsdWarn : ja.metricZeroSsdOk} />
                    <MetricRow label={ja.metricSdma} value={health?.sdmaInflight ? ja.metricSdmaBusy.replace('{0}', String(health.sdmaInflight)) : ja.metricSdmaSafe} />
                    <MetricRow label={ja.metricTmem} value={isFin(health?.tMemC) ? `${health.tMemC.toFixed(1)} °C` : isFin(telemetry?.t_mem_c) ? `${telemetry.t_mem_c.toFixed(1)} °C` : '—'} />
                    <MetricRow label={ja.metricTbp} value={isFin(telemetry?.tbp_watts) ? `${telemetry.tbp_watts.toFixed(0)} W` : '—'} />
                    <MetricRow label={ja.metricCost} value={isFin(health?.jpyPer1MOut) ? ja.metricCostUnit.replace('{0}', health.jpyPer1MOut.toFixed(1)) : '—'} />
                    <MetricRow label={ja.metricSessionJpy} value={isFin(telemetry?.session_jpy) ? `${telemetry.session_jpy.toFixed(2)} 円` : '—'} />
                    <MetricRow label={ja.metricTelemetrySource} value={telemetry?.source ?? '—'} />
                    <MetricRow label={ja.metricDriveTempEnv} value={driveTempValue} />
                  </dl>
                </Panel>
              </section>
              <section aria-label={ja.ultraSectionTitle}>
                <Panel pad>
                  <div className="row row--between" style={{ gap: 8, flexWrap: 'wrap' }}>
                    <PanelHead title={ja.ultraSectionTitle} sub={ja.ultraSectionSub} icon="bolt" />
                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      <Pill tone={ultraLevelTone(ultraOverallLevel)} dot>{ultraScoreBadgeText}</Pill>
                      <Pill tone={ultraZeroSsdOk ? 'accent' : 'danger'}>
                        {ultraZeroSsdOk ? ja.ultraZeroSsdBadgeOk : ja.ultraZeroSsdBadgeWarn}
                      </Pill>
                      <Pill tone={paretoDominant ? 'accent' : 'plain'}>
                        {paretoDominant ? ja.ultraParetoBadgeDominant : ja.ultraParetoBadgePending}
                      </Pill>
                    </div>
                  </div>
                  <dl className="stack" style={{ gap: 2, marginTop: 8, marginBottom: 0 }}>
                    <MetricRow label={ja.ultraMetricContext512k} value={ultraContextValue} />
                    <MetricRow label={ja.ultraMetricVramCap} value={ultraVramValue} />
                    <MetricRow label={ja.ultraMetricCacheHit} value={ultraCacheValue} />
                    <MetricRow label={ja.ultraMetricThinkingSavings} value={ultraThinkingValue} />
                    <MetricRow label={ja.ultraMetricGovernorState} value={ultraGovernorValue} />
                    <MetricRow label={ja.ultraMetricRamHeadroom} value={ultraRamHeadroomValue} />
                  </dl>
                  <div style={{ marginTop: 10 }}>
                    <p className="small strong" style={{ margin: '0 0 6px' }}>{ja.ultraAlertsTitle}</p>
                    {ultraAlerts.length > 0 ? (
                      <div className="stack" style={{ gap: 8 }} role="status" aria-live="polite">
                        {ultraAlerts.map((alert) => (
                          <div key={alert.id} className="stack" style={{ gap: 2 }}>
                            <div className="row" style={{ gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
                              <Pill tone={ultraLevelTone(alert.severity)}>{alert.severity}</Pill>
                              <span className="small strong">{alert.title.ja}</span>
                              <span className="small muted">/ {alert.title.en}</span>
                            </div>
                            <p className="small" style={{ margin: 0 }}>{alert.message.ja}</p>
                            <p className="small muted" style={{ margin: 0 }}>{alert.message.en}</p>
                            <p className="small muted" style={{ margin: 0 }}>{alert.action.ja} / {alert.action.en}</p>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="small muted" style={{ margin: 0 }}>{ja.ultraAlertsNone}</p>
                    )}
                  </div>
                </Panel>
              </section>
              <section aria-label={ja.v0229StatusTitle}>
                <Panel pad>
                  <div className="row row--between">
                    <PanelHead title={ja.v0229StatusTitle} sub={ja.v0229StatusSub} icon="shield" />
                    <Pill tone="accent">{ja.v0229StatusBadge}</Pill>
                  </div>
                  <dl className="stack" style={{ gap: 2, marginTop: 8, marginBottom: 0 }}>
                    <MetricRow label={ja.metricDriveTempEnv} value={driveTempValue} />
                    <MetricRow label={ja.v0229Pr8737Label} value={ja.v0229Pr8737Value} />
                    <MetricRow label={ja.v0229BaseW9KldLabel} value={ja.v0229BaseW9KldValue} />
                    <MetricRow label={ja.v0229VramFastLabel} value={ja.v0229VramFastValue} />
                  </dl>
                </Panel>
              </section>
              <section aria-label={ja.rollbackTitle}>
                <Panel pad>
                  <PanelHead title={ja.rollbackTitle} sub={ja.rollbackSub} icon="refresh" />
                  <div style={{ marginTop: 10 }}>
                    <Btn
                      disabled={busy}
                      aria-busy={busy}
                      aria-label={ja.rollbackBtn}
                      onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { action: 'rollback' }); onRefreshHealth(); }, ja.rollbackDone)}
                    >
                      {ja.rollbackBtn}
                    </Btn>
                  </div>
                </Panel>
              </section>
            </>
          ) : null}

          {tab === 'tune' ? (
            <section aria-label={ja.tuneTitle}>
              <Panel pad>
                <PanelHead title={ja.tuneTitle} sub={ja.tuneSub} icon="gauge" />
                <div className="row" style={{ gap: 8, marginTop: 10 }}>
                  <Btn
                    variant="primary"
                    disabled={busy}
                    aria-busy={busy}
                    aria-label={ja.tuneStart}
                    onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/start', { minutes: 15 }); }, ja.tuneStart)}
                  >
                    {ja.tuneStart}
                  </Btn>
                  <Btn
                    disabled={busy}
                    aria-busy={busy}
                    aria-label={ja.tuneStop}
                    onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/stop', {}); }, ja.tuneStop)}
                  >
                    {ja.tuneStop}
                  </Btn>
                </div>
              </Panel>
            </section>
          ) : null}

          {tab === 'tools' ? (
            <>
              <section aria-label={ja.profilesTitle}>
                <Panel pad>
                  <div className="row row--between">
                    <PanelHead title={ja.profilesTitle} icon="sliders" />
                    {profiles?.mtpRefreshDate ? <Pill tone="accent">{ja.mtpRefreshBadge}</Pill> : null}
                  </div>
                  <div className="stack" style={{ gap: 8, marginTop: 8 }}>
                    {(profiles?.profiles ?? []).map((p) => {
                      const label = profileLabel(p);
                      return (
                        <div key={p.id} className="row row--between">
                          <span className="small strong">{label}</span>
                          {p.active ? (
                            <Pill tone="accent">{ja.profileActive}</Pill>
                          ) : (
                            <Btn
                              size="sm"
                              disabled={busy}
                              aria-busy={busy}
                              aria-label={`${label}: ${ja.profileApply}`}
                              onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { activeId: p.id }); await loadProfiles(); }, ja.profileActive)}
                            >
                              {ja.profileApply}
                            </Btn>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </Panel>
              </section>
              <section aria-label={ja.addonsTitle}>
                <Panel pad>
                  <PanelHead title={ja.addonsTitle} sub={ja.addonsSub} icon="bolt" />
                  <div className="row" style={{ gap: 8, marginTop: 10 }}>
                    <Btn size="sm" variant="primary" disabled={busy} aria-busy={busy} aria-label={ja.voiceStart} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/start', {}); }, ja.voiceStart)}>{ja.voiceStart}</Btn>
                    <Btn size="sm" disabled={busy} aria-busy={busy} aria-label={ja.voiceBargeIn} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/barge-in', {}); }, ja.voiceBargeIn)}>{ja.voiceBargeIn}</Btn>
                    <Btn size="sm" disabled={busy} aria-busy={busy} aria-label={ja.voiceStop} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/stop', {}); }, ja.voiceStop)}>{ja.voiceStop}</Btn>
                  </div>
                  <div style={{ marginTop: 12 }}>
                    <p className="small strong" style={{ margin: '0 0 4px' }}>{ja.amdStrataVisionOffTitle}</p>
                    <p className="small muted" style={{ margin: 0 }}>{ja.amdStrataVisionOffNote}</p>
                  </div>
                </Panel>
              </section>
            </>
          ) : null}
        </div>
      </div>
    </Dialog>
  );
}
