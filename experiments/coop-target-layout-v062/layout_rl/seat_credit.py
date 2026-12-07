"""Project a shared room reward stream onto each seat's own decision clock."""
import math

MODE='seat_shared_room_reward_v1'
MODE_V2='seat_local_plus_team_reward_v2'
MODES=(MODE,MODE_V2)


def project_episode(episode,mode=MODE):
    if mode not in MODES:raise ValueError(f'Unsupported seat credit mode: {mode}')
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
                if mode==MODE_V2:
                    if 'shared_reward' not in row or 'seat_rewards' not in row or len(row['seat_rewards'])!=4:
                        raise ValueError('seat_local_plus_team_reward_v2 requires shared_reward and 4-element seat_rewards')
                    step_reward=float(row['shared_reward'])+float(row['seat_rewards'][seat])
                else:
                    step_reward=float(row['reward'])
                reward+=discount*step_reward
                discount*=float(row['discount'])
                round_ends+=int(row['round_end'])
            if not math.isfinite(reward) or not 0<=discount<=1:raise FloatingPointError('Invalid seat interval reward/discount')
            projected[start]=dict(reward=reward,discount=discount,round_end=round_ends>0,
                done=j+1==len(indices),next_index=indices[j+1] if j+1<len(indices) else None,
                room_steps=stop-start,round_boundaries=round_ends)
    return groups,projected
