"""Mirror the JS solo tiers for the observation encoder without altering the pinned catalog."""
from copy import copy
from dataclasses import replace
from functools import lru_cache
from math import floor

from stronghold_rl.catalog import get_catalog as original_catalog

SEGMENTS = (
    (21, 25, 'mode_single_20', 'mode_multi_hard'),
    (26, 30, 'mode_multi_hard', 'mode_multi_abyss'),
)


@lru_cache(maxsize=1)
def get_catalog(data_dir):
    source = original_catalog(data_dir)
    solo = 'mode_single_20'
    scales = source.mode_enemy_scale.copy()
    weights = source.mode_boss_weights.copy()
    bosses = {key: replace(boss, blood_by_mode=copy(boss.blood_by_mode))
              for key, boss in source.boss_meta.items()}
    for start, end, lo_mode, hi_mode in SEGMENTS:
        base_tier = start - 1
        span = end - base_tier
        for tier in range(start, end + 1):
            mode = f'mode_single_{tier}'
            t = (tier - base_tier) / span

            def mix(a, b):
                return b if t == 1 else a ** (1 - t) * b ** t

            scales[mode] = {
                rnd: tuple(mix(a, b) for a, b in zip(scales[lo_mode][rnd], scales[hi_mode][rnd]))
                for rnd in scales[solo]
            }
            weights[mode] = weights[solo]
            for boss in bosses.values():
                hp = boss.blood_by_mode
                hp[mode] = floor(mix(hp[lo_mode], hp[hi_mode]) + 0.5)
    return replace(source, mode_enemy_scale=scales, mode_boss_weights=weights, boss_meta=bosses)
