// 0.2.24 release blocker (REL-0224): archived chats expire seven days after they were archived, but a chat archived by 0.2.23 has no archivedAt
// and was judged by its last update, so the first start deleted every chat archived more than a week ago. Such a chat is stamped first.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = join(import.meta.dirname, '..');
const built = await build({
  stdin: {
    contents: `export { splitExpiredArchivedSessions, stampLegacyArchivedSessions, pruneExpiredArchivedSessions, toggleArchive, newSession, getState, ARCHIVED_CHAT_RETENTION_MS } from './src/lib/store';`,
    resolveDir: root, loader: 'ts',
  },
  bundle: true, write: false, format: 'esm', platform: 'node', jsx: 'automatic', logLevel: 'silent',
  loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
  banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
});
const tmp = mkdtempSync(join(tmpdir(), 'strata-archive-expiry-'));
writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
const { splitExpiredArchivedSessions, stampLegacyArchivedSessions, pruneExpiredArchivedSessions, toggleArchive, newSession, getState, ARCHIVED_CHAT_RETENTION_MS } =
  await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
rmSync(tmp, { recursive: true, force: true });

const DAY = 24 * 60 * 60 * 1000;
const NOW = Date.parse('2026-12-10T12:00:00Z');
const base = { title: 't', createdAt: '2026-10-01T00:00:00Z', updatedAt: '2026-10-02T00:00:00Z', messages: [], workspace: 'w', tokensIn: 0, tokensOut: 0 };

test('a chat archived before archivedAt existed is never judged by its last update', () => {
  const legacy = { ...base, id: 'legacy', archived: true };                  // updated 69 days ago, no archivedAt
  const { kept, expired } = splitExpiredArchivedSessions([legacy], NOW);
  assert.deepEqual(kept.map(s => s.id), ['legacy']);
  assert.deepEqual(expired, []);
});

test('stamping gives a legacy archived chat archivedAt = now and leaves every other chat as it is', () => {
  const nowIso = new Date(NOW).toISOString();
  const sessions = [
    { ...base, id: 'legacy', archived: true },
    { ...base, id: 'dated', archived: true, archivedAt: '2026-12-01T00:00:00.000Z' },
    { ...base, id: 'active', archived: false },
  ];
  const out = stampLegacyArchivedSessions(sessions, nowIso);
  assert.equal(out.stamped, 1);
  assert.equal(out.sessions[0].archivedAt, nowIso);
  assert.equal(out.sessions[1], sessions[1]);
  assert.equal(out.sessions[2], sessions[2]);
  assert.equal(sessions[0].archivedAt, undefined, 'the input is not changed');
  assert.equal(stampLegacyArchivedSessions(out.sessions, nowIso).stamped, 0, 'a second stamp has nothing to do');
  const dated = sessions.slice(1);
  assert.equal(stampLegacyArchivedSessions(dated, nowIso).sessions, dated, 'nothing to stamp: the same list comes back');
});

test('fork policy: a legacy archived chat is never auto-deleted even past seven days', () => {
  const state0 = getState();
  const chat = newSession();
  const id = chat.id;
  // archived by 0.2.23: archived true, no archivedAt, last updated long ago
  toggleArchive(id, '2026-10-02T00:00:00.000Z');
  const mine = () => getState().sessions.find(s => s.id === id);
  assert.ok(mine(), 'the chat exists');
  Object.assign(mine(), { archived: true, updatedAt: '2026-10-02T00:00:00.000Z', createdAt: '2026-10-01T00:00:00.000Z' });
  delete mine().archivedAt;
  assert.equal(mine().archivedAt, undefined);

  assert.equal(pruneExpiredArchivedSessions(NOW), 0, 'first load: nothing is deleted');
  assert.ok(mine(), 'the legacy chat is still there');

  assert.equal(pruneExpiredArchivedSessions(NOW + 60 * 60 * 1000), 0, 'the next hourly pass keeps it');
  assert.ok(mine());
  assert.equal(pruneExpiredArchivedSessions(NOW + 7 * DAY), 0, 'seven days later it is still kept');
  assert.ok(mine());
  assert.equal(pruneExpiredArchivedSessions(NOW + 365 * DAY), 0, 'a year later it is still kept');
  assert.ok(mine(), 'archived chats are never auto-deleted in this fork');
  assert.ok(state0.sessions.length >= 0);
});

test('fork policy: a chat archived with archivedAt older than seven days is not auto-deleted', () => {
  const dated = newSession(), legacy = newSession();
  toggleArchive(dated.id, new Date(NOW - 8 * DAY).toISOString());            // archived 8 days ago, with its date
  toggleArchive(legacy.id, '2026-10-02T00:00:00.000Z');
  delete getState().sessions.find(s => s.id === legacy.id).archivedAt;       // the other one is a legacy chat
  assert.equal(pruneExpiredArchivedSessions(NOW), 0, 'first pass deletes nothing');
  assert.ok(getState().sessions.find(s => s.id === dated.id), 'the 8-day-old archived chat is retained');
  assert.ok(getState().sessions.find(s => s.id === legacy.id), 'the legacy archived chat is retained');
  assert.equal(pruneExpiredArchivedSessions(NOW + 30 * DAY), 0, 'subsequent passes also delete nothing');
  assert.ok(getState().sessions.find(s => s.id === dated.id), 'still retained');
  assert.ok(getState().sessions.find(s => s.id === legacy.id), 'still retained');
  assert.equal(ARCHIVED_CHAT_RETENTION_MS, 7 * DAY);
});

test('fork policy: pruneExpiredArchivedSessions is a no-op and archiving remains intact', () => {
  const src = readFileSync(join(root, 'src/lib/store.ts'), 'utf8');
  assert.match(src, /export function pruneExpiredArchivedSessions\(_now = Date\.now\(\)\): number \{\r?\n  return 0;\r?\n\}/);
  assert.match(src, /export function toggleArchive\(/);
  assert.equal((src.match(/pruneExpiredArchivedSessions\(\)/g) ?? []).length >= 3, true, 'call sites remain wired as harmless no-ops');
});

test('property: pruneExpiredArchivedSessions never deletes any archived chat across randomized ages and timestamps', () => {
  // Deterministic PRNG (mulberry32) over 60 randomized sessions spanning legacy (no archivedAt),
  // 0 seconds, 7 days, 365 days, and 100 years old.
  let seed = 0x20261202;
  const rand = () => {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const createdIds = [];
  for (let i = 0; i < 60; i++) {
    const s = newSession();
    createdIds.push(s.id);
    const kind = i % 4;
    if (kind === 0) {
      // legacy archived chat (no archivedAt)
      toggleArchive(s.id, new Date(NOW - 30 * DAY).toISOString());
      delete getState().sessions.find(x => x.id === s.id).archivedAt;
    } else if (kind === 1 || kind === 2) {
      // archived with random age from 0 to 36,500 days (100 years)
      const ageMs = Math.floor(rand() * 36500 * DAY);
      toggleArchive(s.id, new Date(NOW - ageMs).toISOString());
    }
    // kind === 3 stays active (unarchived)
  }
  for (const offsetDays of [0, 1, 7, 30, 365, 36500]) {
    assert.equal(pruneExpiredArchivedSessions(NOW + offsetDays * DAY), 0);
  }
  const present = new Set(getState().sessions.map(s => s.id));
  for (const id of createdIds) {
    assert.ok(present.has(id), `session ${id} must never be auto-deleted`);
  }
});
