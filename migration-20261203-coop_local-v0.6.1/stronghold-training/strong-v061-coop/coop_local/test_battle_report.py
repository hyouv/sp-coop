"""Pure-data tests for holdout failure classification and original settlement metrics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from .battle_report import analyze_game, build_report, load_complete_run, case_details


def normal_round(rnd):
    before = dict(playerId='p0',seat=0,alive=True,lp=10,billedLpLost=7)
    after = dict(before,lp=12,billedLpLost=10)  # Healing makes net LP rise despite 3 billed damage.
    unit = dict(uid=1,chessId='unit_a',row=9,col=3,dir='RIGHT',items=['item_a'])
    player = dict(countedLeakCount=5,leaked=[dict(enemyKey='enemy_a',counted=True)]*5,
                  unitStats=[dict(uid=1,defId='unit_a',dmg=70,heal=20,taken=30)],
                  unitsEnd=[dict(uid=1,defId='unit_a',alive=True,hpPct=.8)])
    return dict(round=rnd,completed=True,fields=[dict(kind='normal',fieldId='n:p0',
        deployment=[dict(playerId='p0',units=[unit])],
        result=dict(reason='cleared',time=12,perPlayer={'p0':player},errors=0))],
        settlement=dict(before=dict(players=[before],own=[dict(playerId='p0',countedLeaks=5)]),after=[after],
            unite=dict(through=3,helpers=['p1'],leakers=['p0'],losses={'p0':3})))


def boss_round(rnd, hp, maximum, layers=1201, team_lp=5):
    state = dict(round=rnd,kind='hidden' if rnd==15 else 'boss',bossId='hidden' if rnd==15 else 'main',
                 pool=dict(hp=hp,maxHp=maximum),teamLp=team_lp,hiddenLayerSum=layers,
                 hiddenBossId='hidden',hiddenRound=15,
                 hiddenCore=dict(multi=1200,minTeamLpExclusive=1,difficulties=['HARD','ABYSS']),
                 overtimeApplied=3,damageByPlayer={'p0':maximum-hp})
    return dict(round=rnd,completed=True,openedTeamLp=20 if rnd==14 else None,
                bossEntry=dict(teamLp=7 if rnd==15 else None),
                fields=[dict(kind=state['kind'],fieldId='b1',deployment=[],
                             result=dict(time=125,reason='cleared' if hp==0 else 'forced',errors=0,perPlayer={}))],
                boss=dict(before=copy.deepcopy(state),after=state))


def game(outcome='ordinary_failure', seed=3200000, layers=1201, team_lp=5):
    win = outcome not in ('ordinary_failure','main_boss_failure')
    reached = outcome in ('hidden_failure','full_clear')
    cleared = outcome=='full_clear'
    final = 1 if outcome=='ordinary_failure' else 15 if reached else 14
    passed = 0 if outcome=='ordinary_failure' else 13 if outcome=='main_boss_failure' else 15 if cleared else 14
    records = [normal_round(r) for r in range(1,min(final,13)+1)]
    if final>=14:
        records.append(boss_round(14,0 if win else 50,100,layers,team_lp))
    if reached:
        records.append(boss_round(15,0 if cleared else 75,200,layers,0 if not cleared else 2))
    return dict(mode='mode_multi_hard',seed=seed,victory=win,hidden_reached=reached,hidden_cleared=cleared,
        final_round=final,rounds_passed=passed,boss_damage_ratio=1 if win else 0,
        settlement=dict(victory=win,hiddenReached=reached,hiddenCleared=cleared,roundsPassed=passed,difficulty='HARD'),
        battle_audit=records,battle_audit_summary=dict(errors=0,droppedRounds=0,droppedFields=0,truncatedLists=0,pendingRounds=0))


class BattleReporting(unittest.TestCase):
    def test_five_outcomes_keep_hidden_failure_despite_main_victory(self):
        for expected in ('ordinary_failure','main_boss_failure','main_win_no_hidden','hidden_failure','full_clear'):
            with self.subTest(expected=expected):
                self.assertEqual(analyze_game(game(expected,layers=1200))['outcome'],expected)
        result=analyze_game(game('hidden_failure'))
        self.assertEqual(result['bosses'][0]['remaining_fraction'],0)
        self.assertEqual(result['bosses'][1]['remaining_fraction'],.375)
        self.assertEqual(result['bosses'][1]['team_lp_entry'],7)

    def test_hidden_gate_uses_frozen_layers_and_post_main_lp_strictly(self):
        for layers,lp,reason in [(1200,1,'layers_and_lp'),(1200,2,'layers_only'),
                                 (1201,1,'lp_only'),(1201,2,'conditions_met_but_not_entered')]:
            with self.subTest(layers=layers,lp=lp):
                report=analyze_game(game('main_win_no_hidden',layers=layers,team_lp=lp))
                self.assertEqual(report['hidden_entry_gate']['reason'],reason)
        row=game('main_win_no_hidden')
        del row['battle_audit'][-1]['boss']['after']['hiddenLayerSum']
        self.assertEqual(analyze_game(row)['hidden_entry_gate']['reason'],'unknown_missing_evidence')

    def test_actual_billed_loss_not_net_lp_change(self):
        result=analyze_game(game())
        record=result['normal'][0]
        self.assertEqual(record['billed_lp_loss_observed'],3)
        self.assertEqual(record['own_counted_leaks_observed'],5)
        self.assertEqual(record['unite_final_loss_observed'],3)
        self.assertTrue(result['telemetry_complete'])

    def test_missing_billed_counter_never_falls_back_to_health_delta(self):
        row=game()
        del row['battle_audit'][0]['settlement']['after'][0]['billedLpLost']
        result=analyze_game(row)
        self.assertIsNone(result['normal'][0]['billed_lp_loss_observed'])
        self.assertEqual(result['normal'][0]['billed_seat_rounds'],0)
        self.assertFalse(result['telemetry_complete'])

    def test_missing_truncated_duplicate_and_error_telemetry_is_visible(self):
        row=game()
        row['battle_audit_summary'].update(errors=1,truncatedLists=2,droppedFields=1)
        report=analyze_game(row)
        for issue in ('audit_errors','audit_truncatedLists','audit_droppedFields'):
            self.assertIn(issue,report['issues'])
        row['battle_audit'].append(copy.deepcopy(row['battle_audit'][0]))
        report=analyze_game(row)
        self.assertEqual(report['normal'],[],'Duplicate rounds must not inflate totals')
        self.assertIn('duplicate_audit_rounds',report['issues'])
        del row['battle_audit']
        self.assertIn('missing_battle_audit',analyze_game(row)['issues'])

    def test_examples_preserve_deployment_and_output_without_mutating_source(self):
        row=game();original=copy.deepcopy(row)
        example=case_details(row,analyze_game(row))
        field=example['last_two_rounds'][0]['fields'][0]
        self.assertEqual(field['deployment'][0]['units'][0]['items'],['item_a'])
        self.assertEqual(field['per_player']['p0']['unitStats'][0]['dmg'],70)
        field['deployment'][0]['units'][0]['row']=0
        self.assertEqual(row,original)


class CompletionChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_run(self,name,rows,summary_episodes=None):
        path=self.root/name;path.mkdir(exist_ok=True)
        (path/'results.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
        if summary_episodes is not None:
            (path/'summary.json').write_text(json.dumps({'episodes':summary_episodes}),encoding='utf-8')
        return path

    def test_no_summary_and_partial_records_are_rejected(self):
        path=self.write_run('reference',[game()])
        with self.assertRaisesRegex(ValueError,'summary is required'):load_complete_run(path)
        (path/'summary.json').write_text(json.dumps({'episodes':2}))
        with self.assertRaisesRegex(ValueError,'Incomplete'):load_complete_run(path)

    def test_duplicate_seed_records_are_rejected(self):
        path=self.write_run('reference',[game(),game()],2)
        with self.assertRaisesRegex(ValueError,'Duplicate'):load_complete_run(path)

    def test_protocol_and_pairing_require_exact_keys(self):
        path=self.write_run('reference',[game(seed=1)],1)
        protocol=dict(seed=2,modes=['mode_multi_hard'],episodes_per_mode=1)
        with self.assertRaisesRegex(ValueError,'frozen protocol'):load_complete_run(path,protocol)
        self.write_run('candidate',[game(seed=2)],1)
        with self.assertRaisesRegex(ValueError,'identical paired'):build_report(self.root)

    def test_complete_pair_reports_hidden_failure_and_deterministic_examples(self):
        self.write_run('reference',[game('main_win_no_hidden',layers=1200)],1)
        self.write_run('candidate',[game('hidden_failure')],1)
        (self.root/'protocol.json').write_text(json.dumps(dict(seed=3200000,modes=['mode_multi_hard'],episodes_per_mode=1)))
        report=build_report(self.root,examples_per_outcome=1)
        self.assertTrue(report['evaluation_complete']);self.assertTrue(report['protocol_checked'])
        self.assertEqual(report['paired_games'],1)
        self.assertEqual(report['datasets']['candidate']['overall']['outcomes']['hidden_failure'],1)
        self.assertEqual(report['datasets']['candidate']['overall']['boss_encounters']['hidden']['failed_remaining_fraction']['mean'],.375)
        self.assertEqual(report['datasets']['reference']['overall']['hidden_entry_blockers'],{'layers_only':1})
        self.assertEqual(report['datasets']['reference']['hidden_entry_cases'][0]['frozen_active_layers'],1200)
        self.assertEqual(report['datasets']['candidate']['failed_boss_cases'][0]['pool_hp'],75)
        self.assertEqual(report['datasets']['candidate']['overall']['normal_totals']['billed_lp_loss_observed'],39)
        self.assertEqual(len(report['datasets']['candidate']['examples']),1)
        json.dumps(report,allow_nan=False)


if __name__=='__main__':
    unittest.main(verbosity=2)
