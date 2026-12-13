"""Same-seed greedy expert baseline for the actor only."""


def expert_cases(results):
    # Use the actual completed rooms, including any replacement seeds.
    return [dict(mode=r['mode'], seed=r['seed'], update=r['update'], split='expert',
                 **({'force_band': r['force_band']} if 'force_band' in r else {}))
            for r in results]


def attach_pairs(episodes, results, expert, failures):
    def key(r):
        return r['update'], r['mode'], r['seed'], r.get('force_band')

    keys = {key(r) for r in results}
    if len(keys) != len(results) or len(episodes) != len(results):
        raise ValueError('Invalid learner room pairing')
    wins = {key(r): int(r['victory']) for r in expert}
    if (not wins or len(wins) != len(expert) or not wins.keys() <= keys
            or len(keys) - len(wins) != failures):
        raise ValueError('Expert results do not match learner cases')
    for ep, result in zip(episodes, results):
        win = wins.get(key(result))
        delta = None if win is None else int(result['victory']) - win
        # A failed reference simulation contributes only the original GAE.
        result.update(expert_victory=win, paired_win_delta=delta)
        ep[0]['paired_win_delta'] = delta


def pair_summary(results):
    def counts(rows):
        paired = [r for r in rows if r['paired_win_delta'] is not None]
        return dict(pairs=len(paired), missing=len(rows)-len(paired),
                    expert_wins=sum(r['expert_victory'] for r in paired),
                    gains=sum(r['paired_win_delta'] == 1 for r in paired),
                    losses=sum(r['paired_win_delta'] == -1 for r in paired),
                    ties=sum(r['paired_win_delta'] == 0 for r in paired))
    return dict(**counts(results), by_mode={
        m: counts([r for r in results if r['mode'] == m])
        for m in sorted({r['mode'] for r in results})})


def mix_advantage(gae, delta, cfg):
    """A win flip spans the terminal reward range. Keep ties at zero on this branch."""
    if delta is None:
        return gae
    weight = cfg['paired_win_weight']
    difference = delta * (cfg['reward']['victory'] - cfg['reward']['failure'])
    return [(1 - weight) * a + weight * difference for a in gae]
