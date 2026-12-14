import { SOURCE, ENGINE, moduleAt } from './paths.mjs';
const base = await moduleAt(SOURCE, 'coop_local/adapter/context.mjs');
export const { config, source, revision, COOP_MODES } = base;

// Extend only this experiment's in-memory tables. Keep N20's single-player
// stages, wave composition, shop, choices and boss distribution.
export const BASE = 'mode_single_20';
export const EXTRA = Object.freeze(Array.from({length:5}, (_,i) => 'mode_single_' + (21+i)));

function installSoloCurriculum(data) {
  const modes = data.config.modes;
  const solo = modes[BASE], hard = modes.mode_multi_hard;
  for (const [index, modeId] of EXTRA.entries()) {
    const tier = 21 + index, t = (tier - 20) / 5;
    const mix = (a, b) => t === 1 ? b : a ** (1-t) * b ** t;
    const enemyScale = {};
    for (const [round, lo] of Object.entries(solo.enemyScale)) {
      const hi = hard.enemyScale[round];
      const row = {};
      for (const key of ['hp','atk','speed','supplyHp']) {
        if (lo[key] != null || hi[key] != null)
          row[key] = mix(lo[key] ?? 1, hi[key] ?? 1);
      }
      // Attack speed is an additive bonus, unlike the multipliers above.
      if (lo.aspd || hi.aspd) row.aspd = (lo.aspd ?? 0)*(1-t) + (hi.aspd ?? 0)*t;
      enemyScale[round] = row;
    }
    modes[modeId] = {...solo, modeId, name:'N'+tier, code:'AC-SP-'+tier, enemyScale};
    data.choices.schedule[modeId] = data.choices.schedule[BASE];
    for (const boss of Object.values(data.bosses)) {
      const hp = boss.bloodByMode;
      hp[modeId] = Math.round(mix(hp[BASE], hp[hard.modeId]));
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
