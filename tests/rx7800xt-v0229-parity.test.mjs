import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import {
  QWEN4_GSQ_RCO_BUILDS,
  QWEN4_GGUF_BUILDS,
  RX7800XT_GSQ_RCO_PROFILES,
  qwen4BuildOfConfig,
  isQwen4GsqRcoBuild,
  validateRx7800xtGsqRcoConfig,
} from '../app/host/server/rx7800xt/gsq-rco-parity.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';
import {
  pickAmdGpuTempC,
  evaluateTjunctionStatus,
  normalizeTelemetrySnapshot,
} from '../app/host/server/rx7800xt/hwinfo-vsb.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, '..');

function mockRes() {
  let status = 0;
  let body = '';
  return {
    writableEnded: false,
    destroyed: false,
    writeHead(code) { status = code; },
    end(chunk) { body += chunk ?? ''; this.writableEnded = true; },
    json() { return { status, data: JSON.parse(body) }; },
  };
}

describe('Round 27 Strata v0.2.29 Node parity (GSQ-RCO, #7682, #7198, i18n)', () => {
  it('qwen4BuildOfConfig recognizes all three GSQ-RCO builds (65edd19ec7 parity)', () => {
    for (const build of QWEN4_GSQ_RCO_BUILDS) {
      assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build);
      assert.equal(qwen4BuildOfConfig({ args: ['--native', `/models/trunk40-${build}.gguf`] }), build);
      assert.equal(
        qwen4BuildOfConfig({ args: ['--model', `K:\\Models\\Qwen4-35B-A3B-${build}-00001-of-00002.gguf`] }),
        build,
      );
      assert.equal(isQwen4GsqRcoBuild(`qwen4-35b-a3b-${build.toLowerCase()}`), true);
    }
    for (const build of QWEN4_GGUF_BUILDS) {
      assert.equal(qwen4BuildOfConfig({ model_name: `qwen4-35b-a3b-${build.toLowerCase()}` }), build);
    }
    assert.deepEqual(
      RX7800XT_GSQ_RCO_PROFILES.map(p => p.build),
      ['GSQ-RCO-IQ2_S', 'GSQ-RCO-IQ3_XXS', 'GSQ-RCO-IQ3_S'],
    );
  });

  it('validateRx7800xtGsqRcoConfig blocks STRATA_SPEC_COST=1 on IQ3_XXS and passes on IQ3_S', () => {
    const bad = validateRx7800xtGsqRcoConfig(
      { model_name: 'qwen4-35b-a3b-gsq-rco-iq3_xxs' },
      { STRATA_SPEC_COST: '1', STRATA_HC_Q8: '0' },
    );
    assert.equal(bad.ok, false);
    assert.deepEqual(bad.issues, ['spec_cost_forbidden_on_iq3_xxs']);

    const ok = validateRx7800xtGsqRcoConfig(
      { model_name: 'qwen4-35b-a3b-gsq-rco-iq3_s' },
      { STRATA_HC_Q8: '0', STRATA_HIP_VMM: '0' },
    );
    assert.equal(ok.ok, true);
    assert.equal(ok.build, 'GSQ-RCO-IQ3_S');
  });

  it('#7682: /boot-check passes when STRATA_DRIVE_TEMP is unset and fails when set to 1', async () => {
    const baseEnv = {
      STRATA_HC_Q8: '0',
      STRATA_HIP_GRAPH: '0',
      STRATA_HIP_VMM: '0',
    };
    const okRouter = createRx7800xtRouter({ env: baseEnv });
    const r1 = mockRes();
    await okRouter({ method: 'GET', url: '/api/rx7800xt/boot-check', socket: { remoteAddress: '127.0.0.1' } }, r1);
    assert.equal(r1.json().data.ok, true);
    assert.equal(r1.json().data.items.find(i => i.id === 'strata_drive_temp')?.ok, true);

    const badRouter = createRx7800xtRouter({ env: { ...baseEnv, STRATA_DRIVE_TEMP: '1' } });
    const r2 = mockRes();
    await badRouter({ method: 'GET', url: '/api/rx7800xt/boot-check', socket: { remoteAddress: '127.0.0.1' } }, r2);
    assert.equal(r2.json().data.ok, false);
    assert.equal(r2.json().data.items.find(i => i.id === 'strata_drive_temp')?.ok, false);
  });

  it('#7198: pickAmdGpuTempC prefers junction over edge and keeps T_mem separate', () => {
    assert.equal(pickAmdGpuTempC({ junctionC: 95, edgeC: 45 }), 95);
    assert.equal(pickAmdGpuTempC({ hotspotC: 88, edgeC: 44 }), 88);
    assert.equal(pickAmdGpuTempC({ junctionC: 0, edgeC: 44 }), 44);
    assert.equal(evaluateTjunctionStatus(95).level, 'GREEN');
    assert.equal(evaluateTjunctionStatus(100).level, 'ORANGE');
    assert.equal(evaluateTjunctionStatus(110).level, 'RED');

    const snap = normalizeTelemetrySnapshot(
      { t_mem_c: 74, t_junction_c: 95, t_edge_c: 45, tbp_watts: 212 },
      { source: 'hwinfo64' },
    );
    assert.equal(snap.t_mem_c, 74);
    assert.equal(snap.t_junction_c, 95);
    assert.equal(snap.gpu_temp_c, 95);
    assert.equal(snap.ladder_state, 'GREEN');
  });

  it('rx7800xt-ja.json and rx7800xt-en.json maintain 100% key parity (53 keys)', () => {
    const ja = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-ja.json'), 'utf8'));
    const en = JSON.parse(readFileSync(join(ROOT, 'app/host/src/locales/rx7800xt-en.json'), 'utf8'));
    assert.deepEqual(Object.keys(ja).sort(), Object.keys(en).sort());
    assert.ok(Object.keys(ja).length >= 53);
    assert.ok(ja.mtpRefreshBadge && en.mtpRefreshBadge);
    assert.ok(ja.amdStrataVisionOffNote && en.amdStrataVisionOffNote);
  });
});
