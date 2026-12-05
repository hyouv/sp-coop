"""Describe complete paired holdouts using original engine battle audit records.

This is reporting only: no simulator, model, checkpoint selection or reward update.
Missing telemetry remains missing; net LP change never substitutes for billed loss.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import statistics

from .report import evaluation_rows


OUTCOMES = ('ordinary_failure', 'main_boss_failure', 'main_win_no_hidden',
            'hidden_failure', 'full_clear')
AUDIT_COUNTERS = ('errors', 'droppedRounds', 'droppedFields', 'truncatedLists', 'pendingRounds')


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def numeric(value):
    return value if number(value) else None


def describe(values):
    values = [v for v in values if number(v)]
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values)) if values else dict(n=0)


def observed_sum(values):
    values = [v for v in values if number(v)]
    return sum(values) if values else None


def outcome_of(row, issues):
    settlement = row.get('settlement')
    settlement = settlement if isinstance(settlement, dict) else {}
    flags = {}
    for engine_key, row_key in (('victory', 'victory'), ('hiddenReached', 'hidden_reached'),
                                ('hiddenCleared', 'hidden_cleared')):
        value = settlement.get(engine_key, row.get(row_key))
        if not isinstance(value, bool):
            issues.append('missing_outcome_flag:' + engine_key)
        if engine_key in settlement and row_key in row and settlement[engine_key] != row[row_key]:
            issues.append('outcome_flag_disagreement:' + engine_key)
        flags[engine_key] = value
    win, reached, cleared = (flags[k] for k in ('victory', 'hiddenReached', 'hiddenCleared'))
    if any(not isinstance(v, bool) for v in (win, reached, cleared)):
        return 'unknown'
    if (cleared and not reached) or (reached and not win):
        issues.append('inconsistent_outcome_flags')
        return 'unknown'
    if cleared:
        return 'full_clear'
    if win:
        return 'hidden_failure' if reached else 'main_win_no_hidden'
    passed = settlement.get('roundsPassed', row.get('rounds_passed'))
    final_round = row.get('final_round')
    if number(passed) and passed == 13:
        return 'main_boss_failure'
    if number(final_round) and final_round == 14:
        return 'main_boss_failure'
    if (number(passed) and passed < 13) or (number(final_round) and final_round < 14):
        return 'ordinary_failure'
    issues.append('missing_failure_stage')
    return 'unknown'


def gate_evidence(row, main, issues):
    """Report the recorded strict inequalities; do not infer layers from a lineup."""
    state = main.get('state', {}) if main else {}
    hidden = state.get('hiddenCore') or {}
    settlement = row.get('settlement') or {}
    layers, lp = numeric(state.get('hiddenLayerSum')), numeric(state.get('teamLp'))
    threshold = numeric(hidden.get('multi'))
    lp_threshold = numeric(hidden.get('minTeamLpExclusive'))
    difficulty = settlement.get('difficulty')
    difficulties = hidden.get('difficulties')
    support = [bool(state['hiddenBossId']) if 'hiddenBossId' in state else None,
               bool(state['hiddenRound']) if 'hiddenRound' in state else None,
               difficulty in difficulties if difficulty and isinstance(difficulties, list) else None]
    layer_pass = layers > threshold if layers is not None and threshold is not None else None
    lp_pass = lp > lp_threshold if lp is not None and lp_threshold is not None else None
    if any(v is False for v in support):
        reason = 'other_eligibility_not_met'
    elif any(v is None for v in support) or layer_pass is None or lp_pass is None:
        reason = 'unknown_missing_evidence'
        issues.append('incomplete_hidden_gate_evidence')
    elif not layer_pass and not lp_pass:
        reason = 'layers_and_lp'
    elif not layer_pass:
        reason = 'layers_only'
    elif not lp_pass:
        reason = 'lp_only'
    else:
        reason = 'conditions_met_but_not_entered'
        issues.append('hidden_gate_outcome_disagreement')
    return dict(reason=reason, frozen_active_layers=layers, layer_threshold_exclusive=threshold,
                layers_pass=layer_pass, post_main_team_lp=lp, lp_threshold_exclusive=lp_threshold,
                lp_pass=lp_pass, hidden_boss_available=support[0], hidden_round_available=support[1],
                difficulty_supported=support[2], difficulty=difficulty)


def analyze_game(row):
    issues = []
    outcome = outcome_of(row, issues)
    if not isinstance(row.get('settlement'), dict):
        issues.append('missing_terminal_settlement')
    audit_summary = row.get('battle_audit_summary')
    counters = {}
    if not isinstance(audit_summary, dict):
        audit_summary = {}
        issues.append('missing_audit_summary')
    for key in AUDIT_COUNTERS:
        value = audit_summary.get(key)
        counters[key] = numeric(value)
        if not number(value) or value < 0:
            issues.append('missing_or_invalid_audit_counter:' + key)
        elif value:
            issues.append('audit_' + key)
    raw = row.get('battle_audit')
    if not isinstance(raw, list) or not raw:
        issues.append('missing_battle_audit')
        raw = []
    round_counts = Counter(r.get('round') for r in raw if isinstance(r, dict) and isinstance(r.get('round'), int))
    duplicates = {r for r, n in round_counts.items() if n > 1}
    if duplicates:
        issues.append('duplicate_audit_rounds')
    records = []
    for record in raw:
        if not isinstance(record, dict) or not isinstance(record.get('round'), int):
            issues.append('invalid_audit_round')
        elif record['round'] in duplicates:
            continue  # Never double-count or arbitrarily choose a duplicate record.
        elif record.get('completed') is not True:
            issues.append('incomplete_audit_round')
        else:
            records.append(record)
    final_round = row.get('final_round')
    if isinstance(final_round, int) and final_round > 0:
        if {r['round'] for r in records} != set(range(1, final_round + 1)):
            issues.append('missing_or_unexpected_audit_rounds')
    else:
        issues.append('missing_final_round')
    normal, bosses = [], []
    for record in records:
        rnd = record['round']
        fields = record.get('fields')
        if not isinstance(fields, list) or not fields:
            issues.append(f'missing_fields:r{rnd}')
            fields = []
        for field in fields:
            result = field.get('result') or {}
            if not isinstance(field.get('deployment'), list) or not field['deployment']:
                issues.append(f'missing_deployment:r{rnd}')
            per_player = result.get('perPlayer')
            if not isinstance(per_player, dict) or not per_player:
                issues.append(f'missing_per_player_result:r{rnd}')
            else:
                for pid, stats in per_player.items():
                    for required in ('unitStats', 'unitsEnd', 'leaked'):
                        if not isinstance(stats.get(required), list):
                            issues.append(f'missing_{required}:r{rnd}:{pid}')
            if result.get('synthetic') or (number(result.get('errors')) and result['errors'] > 0):
                issues.append(f'engine_field_error:r{rnd}')
        settlement = record.get('settlement')
        if isinstance(settlement, dict):
            before = settlement.get('before') or {}
            health = before.get('players') or []
            after = {p.get('playerId'): p for p in settlement.get('after') or []}
            alive = [p for p in health if p.get('alive') is True]
            billed = {}
            for player in alive:
                pid = player.get('playerId')
                a, b = player.get('billedLpLost'), after.get(pid, {}).get('billedLpLost')
                delta = b-a if number(a) and number(b) and b >= a else None
                billed[pid] = delta
                if delta is None:
                    issues.append(f'missing_billed_loss:r{rnd}:{pid}')
            if not alive:
                issues.append(f'missing_alive_players_before_settlement:r{rnd}')
            own = before.get('own')
            own = own if isinstance(own, list) else []
            own_leaks = {p.get('playerId'): numeric(p.get('countedLeaks')) for p in own}
            if len(own_leaks) != len(own):
                issues.append(f'duplicate_own_results:r{rnd}')
            if not own_leaks or any(pid not in own_leaks or own_leaks[pid] is None for pid in billed):
                issues.append(f'missing_own_leaks:r{rnd}')
            unite = settlement.get('unite')
            losses = unite.get('losses') if isinstance(unite, dict) else None
            losses = {pid:numeric(v) for pid,v in losses.items()} if isinstance(losses, dict) else None
            if isinstance(unite, dict) and (losses is None or any(v is None for v in losses.values())):
                issues.append(f'missing_unite_losses:r{rnd}')
            if losses is not None:
                for pid, value in losses.items():
                    if number(value) and number(billed.get(pid)) and value != billed[pid]:
                        issues.append(f'unite_billed_loss_disagreement:r{rnd}:{pid}')
            normal.append(dict(round=rnd, billed_lp_by_player=billed,
                               billed_lp_loss_observed=observed_sum(billed.values()),
                               billed_seat_rounds=sum(number(v) for v in billed.values()),
                               expected_alive_seat_rounds=len(alive), own_counted_leaks_by_player=own_leaks,
                               own_counted_leaks_observed=observed_sum(own_leaks.values()),
                               own_observations=sum(number(v) for v in own_leaks.values()),
                               unite_resolved=isinstance(unite, dict), unite_final_losses=losses,
                               unite_final_loss_observed=observed_sum(losses.values()) if losses is not None else None,
                               unite_through=numeric(unite.get('through')) if isinstance(unite, dict) else None))
        elif rnd < 14:
            issues.append(f'missing_normal_settlement:r{rnd}')
        boss = record.get('boss')
        if isinstance(boss, dict):
            state = boss.get('after') or {}
            kind = state.get('kind')
            if kind not in ('boss', 'hidden'):
                issues.append(f'unknown_boss_kind:r{rnd}')
                continue
            pool = state.get('pool') or {}
            hp, maximum = numeric(pool.get('hp')), numeric(pool.get('maxHp'))
            fraction = hp/maximum if hp is not None and maximum is not None and maximum > 0 and 0 <= hp <= maximum else None
            if fraction is None:
                issues.append(f'missing_or_invalid_boss_pool:r{rnd}')
            entry = record.get('bossEntry') or {}
            team_lp_entry = numeric(record.get('openedTeamLp')) if kind == 'boss' else numeric(entry.get('teamLp'))
            bosses.append(dict(round=rnd, kind=kind, boss_id=state.get('bossId'), pool_hp=hp, pool_max_hp=maximum,
                               remaining_fraction=fraction, depleted_fraction=1-fraction if fraction is not None else None,
                               team_lp_entry=team_lp_entry, team_lp_after=numeric(state.get('teamLp')),
                               overtime_counter=numeric(state.get('overtimeApplied')),
                               field_seconds_max=max([f['result']['time'] for f in fields
                                   if isinstance(f.get('result'), dict) and number(f['result'].get('time'))], default=None),
                               state=state))
        elif rnd >= 14:
            issues.append(f'missing_boss_summary:r{rnd}')
    mains = [b for b in bosses if b['kind'] == 'boss']
    gate = gate_evidence(row, mains[0] if len(mains) == 1 else None, issues) if outcome == 'main_win_no_hidden' else None
    return dict(mode=row.get('mode'), seed=row.get('seed'), outcome=outcome, final_round=final_round,
                normal=normal, bosses=bosses, hidden_entry_gate=gate, audit_counters=counters,
                telemetry_complete=not issues, issues=sorted(set(issues)))


def aggregate(games):
    outcomes = {name:sum(g['outcome'] == name for g in games) for name in (*OUTCOMES, 'unknown')}
    rounds = defaultdict(list)
    for game in games:
        for row in game['normal']:
            rounds[row['round']].append(row)
    normal = {}
    for rnd, records in sorted(rounds.items()):
        normal[str(rnd)] = dict(observed_games=len(records),
            billed_lp_loss_observed=observed_sum(r['billed_lp_loss_observed'] for r in records),
            billed_seat_rounds=sum(r['billed_seat_rounds'] for r in records),
            expected_alive_seat_rounds=sum(r['expected_alive_seat_rounds'] for r in records),
            own_counted_leaks_observed=observed_sum(r['own_counted_leaks_observed'] for r in records),
            own_observations=sum(r['own_observations'] for r in records),
            unite_rounds=sum(r['unite_resolved'] for r in records),
            unite_final_loss_observed=observed_sum(r['unite_final_loss_observed'] for r in records))
    bosses = {}
    for kind in ('boss', 'hidden'):
        records = [dict(b, outcome=g['outcome']) for g in games for b in g['bosses'] if b['kind'] == kind]
        failures = [r for r in records if r['outcome'] == ('main_boss_failure' if kind == 'boss' else 'hidden_failure')]
        bosses[kind] = dict(observed_encounters=len(records), observed_failures=len(failures),
            remaining_fraction=describe(r['remaining_fraction'] for r in records),
            failed_remaining_fraction=describe(r['remaining_fraction'] for r in failures),
            entry_team_lp=describe(r['team_lp_entry'] for r in records),
            final_team_lp=describe(r['team_lp_after'] for r in records),
            overtime_counter=describe(r['overtime_counter'] for r in records),
            field_seconds_max=describe(r['field_seconds_max'] for r in records))
    normal_records = [r for game in games for r in game['normal']]
    normal_totals = dict(observed_rounds=len(normal_records),
        billed_lp_loss_observed=observed_sum(r['billed_lp_loss_observed'] for r in normal_records),
        billed_seat_rounds=sum(r['billed_seat_rounds'] for r in normal_records),
        expected_alive_seat_rounds=sum(r['expected_alive_seat_rounds'] for r in normal_records),
        own_counted_leaks_observed=observed_sum(r['own_counted_leaks_observed'] for r in normal_records),
        own_observations=sum(r['own_observations'] for r in normal_records),
        unite_rounds=sum(r['unite_resolved'] for r in normal_records),
        unite_final_loss_observed=observed_sum(r['unite_final_loss_observed'] for r in normal_records))
    return dict(games=len(games), outcomes=outcomes, normal_rounds=normal, normal_totals=normal_totals, boss_encounters=bosses,
                hidden_entry_blockers=dict(Counter(g['hidden_entry_gate']['reason'] for g in games if g['hidden_entry_gate'])),
                quality=dict(telemetry_complete_games=sum(g['telemetry_complete'] for g in games),
                    games_with_issues=sum(bool(g['issues']) for g in games),
                    issue_counts=dict(Counter(issue for g in games for issue in g['issues'])),
                    audit_counter_totals={k:observed_sum(g['audit_counters'][k] for g in games) for k in AUDIT_COUNTERS}))


def case_details(row, analysis):
    """Illustrative recorded deployment/output, not a causal counterfactual."""
    records = row.get('battle_audit') or []
    selected = sorted((r for r in records if isinstance(r, dict) and isinstance(r.get('round'), int)),
                      key=lambda r:r['round'])[-2:]
    details = []
    for record in selected:
        fields = []
        for field in record.get('fields') or []:
            result = field.get('result') or {}
            per_player = {}
            for pid, stats in (result.get('perPlayer') or {}).items():
                leaks = Counter(l.get('enemyKey', 'unknown') for l in stats.get('leaked') or [] if l.get('counted') is not False)
                per_player[pid] = {k:stats.get(k) for k in ('perfect','countedLeakCount','damageDealt','bossDamage',
                    'healingDone','deaths','unitStats','unitsEnd')}
                per_player[pid]['recorded_counted_leaks_by_enemy'] = dict(leaks)
                per_player[pid]['leak_list_complete'] = sum(leaks.values()) == stats.get('countedLeakCount')
            fields.append(dict(field_id=field.get('fieldId'), kind=field.get('kind'),
                               deployment=field.get('deployment'), reason=result.get('reason'),
                               seconds=result.get('time'), per_player=per_player))
        details.append(dict(round=record['round'], fields=fields, settlement=record.get('settlement'), boss=record.get('boss')))
    return dict(mode=row.get('mode'), seed=row.get('seed'), outcome=analysis['outcome'],
                final_round=analysis['final_round'], issues=analysis['issues'],
                hidden_entry_gate=analysis['hidden_entry_gate'], last_two_rounds=copy.deepcopy(details))


def load_complete_run(directory, protocol=None):
    directory = Path(directory)
    summary_path = directory/'summary.json'
    if not summary_path.is_file():
        raise ValueError(f'Completed holdout summary is required: {directory}')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    rows, _ = evaluation_rows(directory, 0)
    if not rows:
        raise ValueError(f'Empty holdout is not a completed evaluation: {directory}')
    status = directory/'status.json'
    if status.exists() and json.loads(status.read_text(encoding='utf-8')).get('phase') != 'completed':
        raise ValueError(f'Holdout status is not completed: {directory}')
    if protocol:
        expected = {(m,s) for m in protocol['modes'] for s in range(protocol['seed'], protocol['seed']+protocol['episodes_per_mode'])}
        if {(r['mode'], r['seed']) for r in rows} != expected:
            raise ValueError(f'Holdout keys do not match the frozen protocol: {directory}')
    for mode, evidence in (summary.get('by_mode') or {}).items():
        group = [r for r in rows if r['mode'] == mode]
        if evidence['games'] != len(group) or evidence['wins'] != sum(r['victory'] for r in group):
            raise ValueError(f'Completed summary disagrees with room records: {directory}, {mode}')
    return rows


def build_report(directory, examples_per_outcome=0):
    directory = Path(directory)
    if examples_per_outcome < 0:
        raise ValueError('Example count must be nonnegative')
    protocol_path = directory/'protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8')) if protocol_path.exists() else None
    datasets, analyses, keys = {}, {}, {}
    for name in ('reference', 'candidate'):
        rows = load_complete_run(directory/name, protocol)
        games = [analyze_game(r) for r in rows]
        analyses[name] = {(g['mode'],g['seed']):g for g in games}
        keys[name] = set(analyses[name])
        datasets[name] = dict(overall=aggregate(games), modes={m:aggregate([g for g in games if g['mode'] == m])
            for m in sorted({g['mode'] for g in games})}, examples=[],
            hidden_entry_cases=[dict(mode=g['mode'],seed=g['seed'],**g['hidden_entry_gate'])
                                for g in games if g['hidden_entry_gate']],
            failed_boss_cases=[dict(mode=g['mode'],seed=g['seed'],outcome=g['outcome'],
                                   **{k:v for k,v in boss.items() if k!='state'})
                for g in games for boss in g['bosses']
                if g['outcome']==('main_boss_failure' if boss['kind']=='boss' else 'hidden_failure')])
        selected = Counter()
        for row, game in sorted(zip(rows,games), key=lambda x:(x[1]['mode'],x[1]['outcome'],x[1]['seed'])):
            key = (game['mode'],game['outcome'])
            if game['outcome'] in OUTCOMES[:-1] and selected[key] < examples_per_outcome:
                datasets[name]['examples'].append(case_details(row,game)); selected[key] += 1
    if keys['reference'] != keys['candidate']:
        raise ValueError('Reference and candidate do not contain identical paired holdout keys')
    transitions = Counter((analyses['reference'][key]['outcome'], analyses['candidate'][key]['outcome']) for key in keys['reference'])
    return dict(schema_version=1, source=str(directory.resolve()), evaluation_complete=True,
                protocol_checked=protocol is not None, paired_games=len(keys['reference']), datasets=datasets,
                paired_outcome_transitions=[dict(reference=a,candidate=b,games=n) for (a,b),n in sorted(transitions.items())],
                interpretation=dict(purpose='Descriptive failure review only; no checkpoint selection or causal claim.',
                    examples='Lowest seeds per mode/outcome; show the last two recorded rounds, not hand-picked worst cases.',
                    lp_loss='Original cumulative billedLpLost increments; never net LP change. Billed loss can exceed remaining LP on a lethal round.',
                    coverage='Observed telemetry totals are not extrapolated. Missing/truncated/error records remain explicitly flagged.',
                    bosses='Main and hidden pools are separate. Legacy boss_damage_ratio is not used.',
                    hidden_gate='Uses recorded active-layer sum frozen at R14 prep end and original post-main shared LP; strict thresholds.',
                    progress='resolved includes leaks; raw killed can exceed total. Neither is treated as a defense success reward.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Completed finish_campaign directory containing reference/ and candidate/')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--examples-per-outcome', type=int, default=0)
    args = parser.parse_args()
    report = build_report(args.directory,args.examples_per_outcome)
    text = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.write_text(text,encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
