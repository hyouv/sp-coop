import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const EXPERIMENT = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
export const WORKSPACE = path.resolve(EXPERIMENT, '../..');
export const RELEASE = path.join(WORKSPACE, 'migration-20261203-coop_local-v0.6.1');
export const SOURCE = path.join(RELEASE, 'stronghold-training/strong-v061-coop');
export const ENGINE = path.join(RELEASE, 'artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine');
const moduleAt = (root, relative) => import(pathToFileURL(path.join(root, relative)).href);
// Install precisely the already calibrated data singleton before loading Match.
export const { data, revision, config, source, ALL_MODES, isSoloMode } = await moduleAt(SOURCE, 'coop_local/adapter/context.mjs');
export const { actionsFor } = await moduleAt(SOURCE, 'coop_local/adapter/candidates.mjs');
export const { pieceDir, tileKey, parseKey, inField } = await moduleAt(ENGINE, 'server/match/board.js');
export const { RoomSession } = await moduleAt(SOURCE, 'coop_local/adapter/session.mjs');
