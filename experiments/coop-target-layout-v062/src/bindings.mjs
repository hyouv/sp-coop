import { pathToFileURL } from 'node:url';
import { registerHooks } from 'node:module';
import { SOURCE, ENGINE, moduleAt } from './paths.mjs';
export { EXPERIMENT, WORKSPACE, RELEASE, SOURCE, ENGINE } from './paths.mjs';
export { data, revision, config, source, ALL_MODES, isSoloMode } from './solo_curriculum.mjs';

export const { actionsFor } = await moduleAt(SOURCE, 'coop_local/adapter/candidates.mjs');
export const { pieceDir, tileKey, parseKey, inField } = await moduleAt(ENGINE, 'server/match/board.js');
export const { commandSkill } = await moduleAt(ENGINE, 'server/match/bandCommands.js');
export const { commandPlan } = await moduleAt(ENGINE, 'server/match/bandCommandEffects.js');

// The pinned RoomSession imports a frozen mode list and dataset. Bind only
// this session module to the extended context, then remove the Node hook.
const sessionURL = new URL('?solo-curriculum', pathToFileURL(SOURCE + '/coop_local/adapter/session.mjs'));
const hook = registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL === sessionURL.href && specifier === './context.mjs')
      return {url:new URL('./solo_curriculum.mjs', import.meta.url).href, shortCircuit:true};
    return next(specifier, context);
  },
});
export const { RoomSession } = await import(sessionURL.href).finally(() => hook.deregister());
