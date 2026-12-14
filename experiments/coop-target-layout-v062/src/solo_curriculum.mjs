import { SOURCE, ENGINE, moduleAt } from './paths.mjs';
const base = await moduleAt(SOURCE, 'coop_local/adapter/context.mjs');
export const { config, source, revision, COOP_MODES } = base;

// Extend only this experiment's in-memory tables. Keep N20's single-player
// stages, wave composition, shop, choices and boss distribution.
// N20->N25 interpolates mode_single_20 -> mode_multi_hard;
// N25->N30 interpolates mode_multi_hard -> mode_multi_abyss.
export const BASE = 'mode_single_20';
export const EXTRA = Object.freeze(Array.from({length:10}, (_,i) => 'mode_single_' + (21+i)));

const SEGMENTS = [
  {start: 21, end: 25, loMode: BASE, hiMode: 'mode_multi_hard'},
  {start: 26, end: 30, loMode: 'mode_multi_hard', hiMode: 'mode_multi_abyss'},
];

function installSoloCurriculum(data) {
  const modes = data.config.modes;
  const solo = modes[BASE];
  for (const {start, end, loMode, hiMode} of SEGMENTS) {
    const loCfg = modes[loMode], hiCfg = modes[hiMode];
    const baseTier = start - 1, span = end - baseTier;
    for (let tier = start; tier <= end; tier++) {
      const modeId = 'mode_single_' + tier;
      const t = (tier - baseTier) / span;
      const mix = (a, b) => t === 1 ? b : a ** (1 - t) * b ** t;
      const enemyScale = {};
      for (const round of Object.keys(solo.enemyScale)) {
        const lo = loCfg.enemyScale[round], hi = hiCfg.enemyScale[round];
        const row = {};
        for (const key of ['hp','atk','speed','supplyHp']) {
          if (lo[key] != null || hi[key] != null)
            row[key] = mix(lo[key] ?? 1, hi[key] ?? 1);
        }
        // Attack speed is an additive bonus, unlike the multipliers above.
        const aspd = (lo.aspd ?? 0) * (1 - t) + (hi.aspd ?? 0) * t;
        if (aspd) row.aspd = aspd;
        enemyScale[round] = row;
      }
      modes[modeId] = {...solo, modeId, name:'N'+tier, code:'AC-SP-'+tier, enemyScale};
      data.choices.schedule[modeId] = data.choices.schedule[BASE];
      for (const boss of Object.values(data.bosses)) {
        const hp = boss.bloodByMode;
        hp[modeId] = Math.round(mix(hp[loMode], hp[hiMode]));
      }
    }
  }
  for (const band of Object.values(data.bands)) {
    if (band.inactiveModeIds?.includes(BASE))
      band.inactiveModeIds = [...band.inactiveModeIds, ...EXTRA];
  }
}

export const ALL_MODES = Object.freeze([...base.ALL_MODES, ...EXTRA]);
export const isSoloMode = mode => base.isSoloMode(mode) || EXTRA.includes(mode);
const raw = base.data;
export const data = {
  ...raw,
  config: {...raw.config, modes: {...raw.config.modes}},
  choices: {...raw.choices, schedule: {...raw.choices.schedule}},
  bosses: structuredClone(raw.bosses),
  bands: structuredClone(raw.bands),
};
installSoloCurriculum(data);
const { setData } = await moduleAt(ENGINE, 'server/data.js');
const { rememberOfficialBounds } = await moduleAt(ENGINE, 'shared/plugins/officialBounds.js');
setData(data);
rememberOfficialBounds(data);
