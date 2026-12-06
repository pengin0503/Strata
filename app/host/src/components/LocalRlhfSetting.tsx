import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { Btn } from './ui';

export interface LocalRlhfSettings {
  enabled: boolean;
  rlvrEnabled: boolean;
  hybridAlpha: number;
}

export interface LocalRlhfStatus extends LocalRlhfSettings {
  pairCount: number;
  rewardModelStatus: string;
  activeAdapter: string | null;
  deltaKld?: number;
}

export const DEFAULT_LOCAL_RLHF_SETTINGS: LocalRlhfSettings = {
  enabled: false,
  rlvrEnabled: false,
  hybridAlpha: 0.6,
};

const DEFAULT_STATUS: LocalRlhfStatus = {
  ...DEFAULT_LOCAL_RLHF_SETTINGS,
  pairCount: 0,
  rewardModelStatus: '未学習',
  activeAdapter: null,
  deltaKld: 0,
};

const ROUTES = {
  status: '/api/local-rlhf/status',
  settings: '/api/local-rlhf/settings',
  train: '/api/local-rlhf/train',
  rollback: '/api/local-rlhf/rollback',
} as const;

function clampAlpha(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_LOCAL_RLHF_SETTINGS.hybridAlpha;
  return Math.min(1, Math.max(0, Math.round(value * 100) / 100));
}

/**
 * Opt-in settings card for Local RLHF (A/B preference + lightweight RLVR / lm_head LoRA).
 * Strictly OFF by default so disabled users incur ΔKLD = 0 and zero inference overhead.
 */
export function LocalRlhfSetting() {
  const [status, setStatus] = useState<LocalRlhfStatus>(DEFAULT_STATUS);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  const isEnabled = status.enabled === true;

  const refreshStatus = async (signal?: AbortSignal) => {
    const data = await api.get<Partial<LocalRlhfStatus>>(ROUTES.status, signal);
    setStatus(prev => ({
      ...prev,
      ...data,
      enabled: data?.enabled === true,
      rlvrEnabled: data?.enabled === true && data?.rlvrEnabled === true,
      hybridAlpha: clampAlpha(data?.hybridAlpha ?? prev.hybridAlpha),
      pairCount: typeof data?.pairCount === 'number' ? data.pairCount : prev.pairCount,
      rewardModelStatus: data?.rewardModelStatus ?? prev.rewardModelStatus,
      activeAdapter: data?.activeAdapter ?? null,
    }));
  };

  useEffect(() => {
    const controller = new AbortController();
    refreshStatus(controller.signal)
      .catch(() => {
        if (!controller.signal.aborted) {
          setError('ローカル RLHF の状態を取得できませんでした（現在は OFF・ΔKLD = 0）。');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, []);

  const persistSettings = async (patch: Partial<LocalRlhfSettings>) => {
    const nextEnabled = patch.enabled !== undefined ? patch.enabled === true : status.enabled === true;
    const nextSettings: LocalRlhfSettings = {
      enabled: nextEnabled,
      rlvrEnabled: nextEnabled ? (patch.rlvrEnabled ?? status.rlvrEnabled) === true : false,
      hybridAlpha: clampAlpha(patch.hybridAlpha ?? status.hybridAlpha),
    };

    setStatus(prev => ({ ...prev, ...nextSettings }));
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const saved = await api.post<Partial<LocalRlhfStatus>>(ROUTES.settings, nextSettings);
      setStatus(prev => ({
        ...prev,
        ...saved,
        enabled: saved?.enabled === true,
        rlvrEnabled: saved?.enabled === true && saved?.rlvrEnabled === true,
        hybridAlpha: clampAlpha(saved?.hybridAlpha ?? nextSettings.hybridAlpha),
      }));
      setNotice(
        nextSettings.enabled
          ? 'ローカル RLHF 設定を保存しました。'
          : 'ローカル RLHF を OFF にしました（ΔKLD = 0・影響ゼロ）。',
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : 'ローカル RLHF 設定の保存に失敗しました。');
    } finally {
      setBusy(false);
    }
  };

  const triggerTrain = async () => {
    if (status.enabled !== true) return;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const res = await api.post<{ ok?: boolean; message?: string; status?: Partial<LocalRlhfStatus> }>(
        ROUTES.train,
        {
          rlvrEnabled: status.rlvrEnabled,
          hybridAlpha: status.hybridAlpha,
        },
      );
      if (res?.status) {
        setStatus(prev => ({ ...prev, ...res.status }));
      } else {
        await refreshStatus();
      }
      setNotice(res?.message ?? '軽量学習（Reward + lm_head LoRA）を実行しました。');
    } catch (e) {
      setError(e instanceof Error ? e.message : '軽量学習の実行に失敗しました。');
    } finally {
      setBusy(false);
    }
  };

  const triggerRollback = async () => {
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const res = await api.post<{ ok?: boolean; message?: string; status?: Partial<LocalRlhfStatus> }>(
        ROUTES.rollback,
        {},
      );
      if (res?.status) {
        setStatus(prev => ({ ...prev, ...res.status, activeAdapter: null, deltaKld: 0 }));
      } else {
        setStatus(prev => ({ ...prev, activeAdapter: null, deltaKld: 0 }));
        await refreshStatus().catch(() => undefined);
      }
      setNotice(res?.message ?? 'アダプタを解除し、ΔKLD = 0 の初期状態に戻しました。');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'アダプタ解除に失敗しました。');
    } finally {
      setBusy(false);
    }
  };

  const alphaPercent = Math.round(status.hybridAlpha * 100);
  const abPercent = 100 - alphaPercent;

  return (
    <section className="st-card stack" aria-label="ローカル RLHF 設定">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
        <strong>ローカル RLHF（A/B テスト＋軽量強化学習）</strong>
        <span className="xs muted">{loading ? '読込中…' : isEnabled ? 'ON' : 'OFF (ΔKLD = 0)'}</span>
      </div>

      <fieldset className="stack" disabled={busy}>
        <label className="row">
          <input
            type="checkbox"
            role="switch"
            aria-checked={isEnabled}
            checked={isEnabled}
            onChange={e => void persistSettings({ enabled: e.target.checked })}
          />
          <span>ローカル RLHF（A/B テスト＋軽量強化学習）を有効化</span>
        </label>
        <p className="xs muted">
          デフォルト OFF。OFF 時は <code>ΔKLD = 0</code>（モデル重み・推論品質・速度への影響ゼロ）を保証します。
        </p>

        <label className="row" style={{ opacity: isEnabled ? 1 : 0.6 }}>
          <input
            type="checkbox"
            role="switch"
            aria-checked={isEnabled && status.rlvrEnabled}
            checked={isEnabled && status.rlvrEnabled}
            disabled={busy || status.enabled !== true}
            onChange={e => void persistSettings({ rlvrEnabled: e.target.checked })}
          />
          <span>コード自動テスト採点（RLVR）</span>
        </label>

        <label className="input-field" style={{ opacity: isEnabled ? 1 : 0.6 }}>
          <span className="row" style={{ justifyContent: 'space-between' }}>
            <span>ハイブリッド重み（α = {status.hybridAlpha.toFixed(2)}）</span>
            <span className="xs muted">
              自動テスト重視 {alphaPercent}% / 日本語 A/B 評価重視 {abPercent}%
            </span>
          </span>
          <input
            type="range"
            min={0.0}
            max={1.0}
            step={0.05}
            value={status.hybridAlpha}
            disabled={busy || status.enabled !== true}
            aria-label="ハイブリッド重み α（自動テスト重視 vs 日本語 A/B 評価重視）"
            onChange={e => {
              const nextAlpha = clampAlpha(Number(e.target.value));
              setStatus(prev => ({ ...prev, hybridAlpha: nextAlpha }));
            }}
            onMouseUp={e => void persistSettings({ hybridAlpha: clampAlpha(Number((e.target as HTMLInputElement).value)) })}
            onKeyUp={e => void persistSettings({ hybridAlpha: clampAlpha(Number((e.target as HTMLInputElement).value)) })}
          />
          <span className="row xs muted" style={{ justifyContent: 'space-between' }}>
            <span>0.0（日本語 A/B 評価重視）</span>
            <span>0.6（既定）</span>
            <span>1.0（自動テスト重視）</span>
          </span>
        </label>

        <div className="stack xs" role="region" aria-label="ローカル RLHF 状態">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">蓄積ペア数</span>
            <strong>{status.pairCount} ペア</strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">報酬モデル状態</span>
            <strong>{status.rewardModelStatus}</strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">適用中 lm_head LoRA アダプタ</span>
            <strong>{status.activeAdapter ? status.activeAdapter : 'なし（ΔKLD = 0）'}</strong>
          </div>
        </div>

        <div className="row" style={{ gap: '8px', flexWrap: 'wrap' }}>
          <Btn
            size="sm"
            variant="primary"
            disabled={busy || status.enabled !== true}
            onClick={() => void triggerTrain()}
          >
            今すぐ軽量学習（Reward + lm_head LoRA）
          </Btn>
          <Btn
            size="sm"
            variant="secondary"
            disabled={busy}
            onClick={() => void triggerRollback()}
          >
            アダプタ解除（ΔKLD=0 に戻す）
          </Btn>
        </div>

        {notice && (
          <span className="xs muted" role="status">
            {notice}
          </span>
        )}
        {error && (
          <span className="xs" role="alert">
            {error}
          </span>
        )}
      </fieldset>
    </section>
  );
}

export default LocalRlhfSetting;
