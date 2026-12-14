import json
import subprocess
import unittest

from layout_rl.runtime import DATA, ROOT
from layout_rl.solo_curriculum import get_catalog
from stronghold_rl.catalog import get_catalog as original_catalog


class SoloCurriculumTest(unittest.TestCase):
    def test_live_matches_and_observation_scaling(self):
        script = """
        import assert from 'node:assert/strict';
        import {LayoutSession} from './src/layout_session.mjs';
        import {data, ENGINE, ALL_MODES, isSoloMode} from './src/bindings.mjs';
        const {bossPoolHp} = await import(ENGINE+'/server/match/finalAssault.js');
        const room = new LayoutSession({headless:false});
        const result = {};
        try {
          const modes = [
            ...Array.from({length:11}, (_,i)=>'mode_single_'+(20+i)),
            'mode_multi_hard',
            'mode_multi_abyss',
          ];
          for (const mode of modes) {
            const frame = room.reset(9123,mode,0,true);
            const gd = room.match.gd;
            const solo = mode.startsWith('mode_single_');
            assert.ok(ALL_MODES.includes(mode));
            assert.equal(isSoloMode(mode),solo);
            assert.equal(gd.isSolo,solo);
            assert.equal(room.match.order.length,solo ? 1 : 4);
            assert.equal(frame.pub.modeId,mode);
            assert.equal(gd.modeId,mode);
            if (solo) {
              assert.deepEqual(gd.mode.rounds,data.config.modes.mode_single_20.rounds);
              assert.deepEqual(data.choices.schedule[mode],data.choices.schedule.mode_single_20);
            }
            result[mode] = {
              rounds:Array.from({length:15},(_,i)=>gd.enemyScale(i+1)),
              bosses:Object.fromEntries(Object.keys(data.bosses).map(id=>[id,bossPoolHp(gd,id,1)])),
            };
          }
        } finally {room.dispose();}
        console.log(JSON.stringify(result));
        """
        rows = json.loads(subprocess.check_output(
            ['node', '--input-type=module', '-e', script], cwd=ROOT))
        self.assertEqual(rows['mode_single_25'], rows['mode_multi_hard'])
        self.assertEqual(rows['mode_single_30'], rows['mode_multi_abyss'])
        orig_scales = original_catalog(DATA).mode_enemy_scale
        self.assertNotIn('mode_single_25', orig_scales)
        self.assertNotIn('mode_single_30', orig_scales)
        cat = get_catalog(DATA)
        segments = (
            (20, 25, 'mode_single_20', 'mode_multi_hard'),
            (25, 30, 'mode_multi_hard', 'mode_multi_abyss'),
        )
        for lo_tier, hi_tier, lo_mode, hi_mode in segments:
            span = hi_tier - lo_tier
            for tier in range(lo_tier, hi_tier + 1):
                mode = f'mode_single_{tier}'
                t = (tier - lo_tier) / span
                for i, values in enumerate(rows[mode]['rounds']):
                    actual = cat.enemy_scale(mode, i + 1)
                    for x, key in zip(actual, ('atkMul', 'hpMul', 'speedMul')):
                        self.assertAlmostEqual(x, values[key])
                    for key in ('atkMul', 'hpMul', 'speedMul', 'supplyHpMul'):
                        a = rows[lo_mode]['rounds'][i].get(key, 1)
                        b = rows[hi_mode]['rounds'][i].get(key, 1)
                        self.assertAlmostEqual(values.get(key, 1), a * (b / a) ** t)
                    a_aspd = rows[lo_mode]['rounds'][i].get('aspdAdd', 0)
                    b_aspd = rows[hi_mode]['rounds'][i].get('aspdAdd', 0)
                    self.assertAlmostEqual(values.get('aspdAdd', 0), a_aspd * (1 - t) + b_aspd * t)
                for boss, hp in rows[mode]['bosses'].items():
                    self.assertEqual(hp, cat.boss_pool_hp(boss, mode, 'ABYSS'))


if __name__ == '__main__':
    unittest.main()
