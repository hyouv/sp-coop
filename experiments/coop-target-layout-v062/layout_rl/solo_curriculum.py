"""Mirror the JS solo tiers for the observation encoder without altering the pinned catalog."""
from copy import copy
from dataclasses import replace
from functools import lru_cache
from math import floor

from stronghold_rl.catalog import get_catalog as original_catalog


@lru_cache(maxsize=1)
def get_catalog(data_dir):
    source = original_catalog(data_dir)
    solo, hard = 'mode_single_20', 'mode_multi_hard'
    scales = source.mode_enemy_scale.copy()
    weights = source.mode_boss_weights.copy()
    bosses = {key: replace(boss, blood_by_mode=copy(boss.blood_by_mode))
              for key, boss in source.boss_meta.items()}
    for tier in range(21, 26):
        mode = f'mode_single_{tier}'
        t = (tier - 20) / 5

        def mix(a, b):
            return b if t == 1 else a ** (1 - t) * b ** t

        scales[mode] = {
            rnd: tuple(mix(a, b) for a, b in zip(row, scales[hard][rnd]))
            for rnd, row in scales[solo].items()
        }
        weights[mode] = weights[solo]
        for boss in bosses.values():
            hp = boss.blood_by_mode
            hp[mode] = floor(mix(hp[solo], hp[hard]) + 0.5)
    return replace(source, mode_enemy_scale=scales, mode_boss_weights=weights, boss_meta=bosses)
