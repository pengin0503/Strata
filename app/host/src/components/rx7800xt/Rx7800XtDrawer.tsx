import { useCallback, useEffect, useId, useState } from 'react';
import { Btn, Dialog, Panel, PanelHead, Pill, Seg } from '../ui';
import { api } from '../../lib/client';
import ja from '../../locales/rx7800xt-ja.json';
import type { Rx7800XtHealth, Rx7800XtHealthLevel } from './Rx7800XtHeaderPill';

type DrawerTab = 'health' | 'tune' | 'tools';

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

function pillTone(level?: Rx7800XtHealthLevel): 'accent' | 'warn' | 'danger' | 'plain' {
  if (level === 'GREEN') return 'accent';
  if (level === 'YELLOW' || level === 'ORANGE') return 'warn';
  if (level === 'RED') return 'danger';
  return 'plain';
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
      <span className="small muted">{label}</span>
      <span className="strong num">{value}</span>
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

  const loadProfiles = useCallback(async () => {
    try {
      setProfiles(await api.get<ProfilesResponse>('/api/rx7800xt/profiles'));
    } catch {
      setProfiles(null);
    }
  }, []);

  const loadTelemetry = useCallback(async () => {
    try {
      setTelemetry(await api.get<TelemetryResponse>('/api/rx7800xt/telemetry'));
    } catch {
      setTelemetry(null);
    }
  }, []);

  const loadBootCheck = useCallback(async () => {
    try {
      setBootCheck(await api.get<BootCheckResponse>('/api/rx7800xt/boot-check'));
    } catch {
      setBootCheck(null);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    setNotice('');
    setError('');
    if (tab === 'health') { void loadTelemetry(); void loadBootCheck(); }
    if (tab === 'tools') void loadProfiles();
  }, [open, tab, loadBootCheck, loadProfiles, loadTelemetry]);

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

  return (
    <Dialog
      open={open}
      onClose={onClose}
      sheet
      wide
      title={ja.drawerTitle}
      headerActions={<Pill tone={pillTone(health?.level)} dot>{levelText(health?.level)}</Pill>}
      actions={
        <>
          <Btn size="sm" icon="refresh" disabled={busy} onClick={() => { onRefreshHealth(); if (tab === 'health') void loadTelemetry(); if (tab === 'tools') void loadProfiles(); }}>{ja.refresh}</Btn>
          <Btn variant="primary" onClick={onClose}>{ja.close}</Btn>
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
        {notice ? <p className="small" role="status" style={{ margin: 0 }}>{notice}</p> : null}
        {error ? <p className="small inline-error" role="alert" style={{ margin: 0 }}>{error}</p> : null}
        <div id={panelId} role="tabpanel" className="stack" style={{ gap: 12 }}>
          {tab === 'health' ? (
            <>
              <Panel pad>
                <PanelHead title={ja.healthCardTitle} sub={ja.healthCardSub} icon="activity" />
                <div className="stack" style={{ gap: 2, marginTop: 8 }}>
                  <MetricRow label={ja.metricVram} value={health?.vramUsedGib !== undefined ? `${health.vramUsedGib.toFixed(2)} / ${(health.vramBudgetGib ?? 14.5).toFixed(2)} GiB` : '—'} />
                  <MetricRow label={ja.metricZeroSsd} value={health?.zeroSsdOk === false ? ja.metricZeroSsdWarn : ja.metricZeroSsdOk} />
                  <MetricRow label={ja.metricSdma} value={health?.sdmaInflight ? ja.metricSdmaBusy.replace('{0}', String(health.sdmaInflight)) : ja.metricSdmaSafe} />
                  <MetricRow label={ja.metricTmem} value={health?.tMemC != null ? `${health.tMemC.toFixed(1)} °C` : telemetry?.t_mem_c != null ? `${telemetry.t_mem_c.toFixed(1)} °C` : '—'} />
                  <MetricRow label={ja.metricTbp} value={telemetry?.tbp_watts != null ? `${telemetry.tbp_watts.toFixed(0)} W` : '—'} />
                  <MetricRow label={ja.metricCost} value={health?.jpyPer1MOut !== undefined ? ja.metricCostUnit.replace('{0}', health.jpyPer1MOut.toFixed(1)) : '—'} />
                  <MetricRow label={ja.metricSessionJpy} value={telemetry?.session_jpy != null ? `${telemetry.session_jpy.toFixed(2)} 円` : '—'} />
                  <MetricRow label={ja.metricTelemetrySource} value={telemetry?.source ?? '—'} />
                  <MetricRow label={ja.metricDriveTempEnv} value={driveTempCheck ? (driveTempCheck.ok ? ja.metricDriveTempUnset : ja.metricDriveTempSet.replace('{0}', driveTempCheck.detail)) : '—'} />
                </div>
              </Panel>
              <Panel pad>
                <PanelHead title={ja.rollbackTitle} sub={ja.rollbackSub} icon="rotate-ccw" />
                <div style={{ marginTop: 10 }}>
                  <Btn disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { action: 'rollback' }); onRefreshHealth(); }, ja.rollbackDone)}>
                    {ja.rollbackBtn}
                  </Btn>
                </div>
              </Panel>
            </>
          ) : null}

          {tab === 'tune' ? (
            <Panel pad>
              <PanelHead title={ja.tuneTitle} sub={ja.tuneSub} icon="gauge" />
              <div className="row" style={{ gap: 8, marginTop: 10 }}>
                <Btn variant="primary" disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/start', { minutes: 15 }); }, ja.tuneStart)}>{ja.tuneStart}</Btn>
                <Btn disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/stop', {}); }, ja.tuneStop)}>{ja.tuneStop}</Btn>
              </div>
            </Panel>
          ) : null}

          {tab === 'tools' ? (
            <>
              <Panel pad>
                <div className="row row--between">
                  <PanelHead title={ja.profilesTitle} icon="sliders" />
                  {profiles?.mtpRefreshDate ? <Pill tone="accent">{ja.mtpRefreshBadge}</Pill> : null}
                </div>
                <div className="stack" style={{ gap: 8, marginTop: 8 }}>
                  {(profiles?.profiles ?? []).map((p) => (
                    <div key={p.id} className="row row--between">
                      <span className="small strong">{p.labelKey && ja[p.labelKey] ? ja[p.labelKey] : p.name}</span>
                      {p.active ? (
                        <Pill tone="accent">{ja.profileActive}</Pill>
                      ) : (
                        <Btn size="sm" disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { activeId: p.id }); await loadProfiles(); }, ja.profileActive)}>
                          {ja.profileApply}
                        </Btn>
                      )}
                    </div>
                  ))}
                </div>
              </Panel>
              <Panel pad>
                <PanelHead title={ja.addonsTitle} sub={ja.addonsSub} icon="sparkles" />
                <div className="row" style={{ gap: 8, marginTop: 10 }}>
                  <Btn size="sm" variant="primary" disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/start', {}); }, ja.voiceStart)}>{ja.voiceStart}</Btn>
                  <Btn size="sm" disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/barge-in', {}); }, ja.voiceBargeIn)}>{ja.voiceBargeIn}</Btn>
                  <Btn size="sm" disabled={busy} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/stop', {}); }, ja.voiceStop)}>{ja.voiceStop}</Btn>
                </div>
                <div style={{ marginTop: 12 }}>
                  <p className="small strong" style={{ margin: '0 0 4px' }}>{ja.amdStrataVisionOffTitle}</p>
                  <p className="small muted" style={{ margin: 0 }}>{ja.amdStrataVisionOffNote}</p>
                </div>
              </Panel>
            </>
          ) : null}
        </div>
      </div>
    </Dialog>
  );
}
