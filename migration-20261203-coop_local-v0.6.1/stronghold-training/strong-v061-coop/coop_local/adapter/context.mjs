// SPDX-License-Identifier: GPL-3.0-or-later
// Must be imported before any upstream match/simulation modules so the pinned
// act3autochess@V3_1 dataset is installed as the process-wide singleton.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { getData, getVersionData, setData } from '../../../../artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine/server/data.js';
import { rememberOfficialBounds } from '../../../../artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine/shared/plugins/officialBounds.js';

export const ROOT = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
export const ENGINE_ROOT = path.resolve(ROOT, '../../artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine');

export const config = JSON.parse(readFileSync(path.join(ROOT, 'config', 'regulation.json'), 'utf8'));
const engineMeta = JSON.parse(readFileSync(path.join(ENGINE_ROOT, 'package.json'), 'utf8'));

export const revision = engineMeta?.upstream?.revision ?? '';
if (revision !== config.source.revision) {
  throw new Error(`Engine revision mismatch: ${revision}`);
}
if (config.version !== 'act3autochess@V3_1') {
  throw new Error('This project targets Regulation V3_1 exclusively');
}

export const COOP_CURRICULUM_MODES = Object.freeze(
  Array.from({ length: 20 }, (_, i) => `mode_multi_${i + 1}`)
);

export const COOP_MODES = Object.freeze([
  'mode_multi_funny',
  'mode_multi_normal',
  'mode_multi_hard',
  'mode_multi_abyss',
  ...COOP_CURRICULUM_MODES,
]);

export const SOLO_MODES = Object.freeze([
  'mode_single_funny',
  ...Array.from({ length: 20 }, (_, i) => `mode_single_${i + 1}`),
]);

export const ALL_MODES = Object.freeze([...COOP_MODES, ...SOLO_MODES]);

export function isSoloMode(modeId) {
  return SOLO_MODES.includes(modeId);
}

function installCoopCurriculumModes(rawData) {
  if (!rawData?.config?.modes) return rawData;
  const modes = { ...rawData.config.modes };
  const schedule = rawData.choices?.schedule ? { ...rawData.choices.schedule } : null;
  const bosses = rawData.bosses
    ? Object.fromEntries(
        Object.entries(rawData.bosses).map(([k, b]) => [
          k,
          b && typeof b === 'object' ? { ...b, bloodByMode: { ...(b.bloodByMode || {}) } } : b,
        ]),
      )
    : rawData.bosses;
  const geom = (a, b, alpha) => Math.pow(a, 1 - alpha) * Math.pow(b, alpha);
  const bands = [
    // [startIdx, lowModeId, highModeId, lowDiff, highDiff, scaleFromSelf]
    [1, 'mode_multi_funny', 'mode_multi_funny', 'FUNNY', 'FUNNY', true],
    [6, 'mode_multi_funny', 'mode_multi_normal', 'FUNNY', 'NORMAL', false],
    [11, 'mode_multi_normal', 'mode_multi_hard', 'NORMAL', 'HARD', false],
    [16, 'mode_multi_hard', 'mode_multi_abyss', 'HARD', 'ABYSS', false],
  ];
  for (const [startIdx, loId, hiId, loDiff, hiDiff, scaleSelf] of bands) {
    const loM = modes[loId];
    const hiM = modes[hiId];
    if (!loM || !hiM) continue;
    for (let step = 1; step <= 5; step++) {
      const tier = startIdx + step - 1;
      const modeId = `mode_multi_${tier}`;
      const alpha = step / 5;
      const selfMul = 0.6 + 0.1 * (step - 1); // 0.6, 0.7, 0.8, 0.9, 1.0
      const loEsc = loM.enemyScale || {};
      const hiEsc = hiM.enemyScale || {};
      const newEsc = {};
      for (const [rk, hiRow] of Object.entries(hiEsc)) {
        const loRow = loEsc[rk] || hiRow;
        const hp = scaleSelf ? Number(hiRow.hp ?? 1) * selfMul : geom(Number(loRow.hp ?? 1), Number(hiRow.hp ?? 1), alpha);
        const atk = scaleSelf ? Number(hiRow.atk ?? 1) * selfMul : geom(Number(loRow.atk ?? 1), Number(hiRow.atk ?? 1), alpha);
        const speed = scaleSelf ? Number(hiRow.speed ?? 1) : geom(Number(loRow.speed ?? 1), Number(hiRow.speed ?? 1), alpha);
        const entry = { ...hiRow, hp: Number(hp.toFixed(6)), atk: Number(atk.toFixed(6)), speed: Number(speed.toFixed(6)) };
        if (hiRow.supplyHp != null || loRow.supplyHp != null) {
          const sLo = Number(loRow.supplyHp ?? 1);
          const sHi = Number(hiRow.supplyHp ?? 1);
          entry.supplyHp = Number((scaleSelf ? sHi * selfMul : geom(sLo, sHi, alpha)).toFixed(6));
        }
        newEsc[rk] = entry;
      }
      modes[modeId] = {
        ...hiM,
        modeId,
        code: `AC-MP-C${tier}`,
        enemyScale: newEsc,
      };
      if (schedule?.[hiId]) {
        schedule[modeId] = schedule[hiId];
      }
      if (bosses) {
        for (const boss of Object.values(bosses)) {
          if (!boss || typeof boss !== 'object') continue;
          const bp = boss.bloodPoint;
          if (!bp) continue;
          const bHi = Number(bp[hiDiff]);
          const bLo = Number(bp[loDiff] ?? bHi);
          if (!Number.isFinite(bHi) || !Number.isFinite(bLo)) continue;
          const val = Math.max(1, Math.round(scaleSelf ? bHi * selfMul : geom(bLo, bHi, alpha)));
          boss.bloodByMode[modeId] = val;
        }
      }
    }
  }
  return {
    ...rawData,
    config: { ...rawData.config, modes },
    ...(schedule ? { choices: { ...rawData.choices, schedule } } : {}),
    ...(bosses ? { bosses } : {}),
  };
}

const dataErrors = [];
const rawData = getVersionData(config.version, {
  log: {
    info() {},
    warn(...args) { dataErrors.push(args.join(' ')); },
    error(...args) { dataErrors.push(args.join(' ')); },
  },
});

export const data = installCoopCurriculumModes(rawData);

if (data.config?.version?.id !== config.version || dataErrors.length) {
  throw new Error(`Regulation data missing: ${dataErrors.join('; ')}`);
}
setData(data);
rememberOfficialBounds(data);

if (getData() !== data || ALL_MODES.some((id) => !data.config.modes[id])) {
  throw new Error('Wrong rules');
}

export const source = Object.freeze({
  ...config.source,
  version: config.version,
  ruleset: 'stronghold-regulation-v3_1',
});

export function writeJson(relative, value) {
  const destination = path.resolve(ROOT, relative);
  mkdirSync(path.dirname(destination), { recursive: true });
  writeFileSync(destination, JSON.stringify(value, null, 2) + '\n');
}
