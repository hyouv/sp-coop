"""Project a shared room reward stream onto each seat's own decision clock."""
import math

MODE='seat_shared_room_reward_v1'


def project_episode(episode):
    if not episode or not episode[-1]['done'] or any(r['done'] for r in episode[:-1]):
        raise ValueError('Expected a complete room with a single terminal transition')
    groups={seat:[] for seat in range(4)}
    for index,row in enumerate(episode):
        seat=row.get('seat')
        if seat not in groups:raise ValueError('Seat credit requires an explicit seat in [0,3]')
        groups[seat].append(index)
    projected={}
    for seat,indices in groups.items():
        for j,start in enumerate(indices):
            stop=indices[j+1] if j+1<len(indices) else len(episode)
            reward=0.;discount=1.;round_ends=0
            for row in episode[start:stop]:
                reward+=discount*float(row['reward'])
                discount*=float(row['discount'])
                round_ends+=int(row['round_end'])
            if not math.isfinite(reward) or not 0<=discount<=1:raise FloatingPointError('Invalid seat interval reward/discount')
            projected[start]=dict(reward=reward,discount=discount,round_end=round_ends>0,
                done=j+1==len(indices),next_index=indices[j+1] if j+1<len(indices) else None,
                room_steps=stop-start,round_boundaries=round_ends)
    return groups,projected
