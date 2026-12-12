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


MODE_V3 = 'round_team_personal_v3'


def round_targets(episode, cfg):
    """Compute separate lambda returns without inserting policy actions.

    Each round's first real team observation is the common bootstrap node.
    Everyone, including an eliminated seat, uses the same chain of these
    nodes. Only the suffix of the current round uses seat-local action clocks.
    """
    intra = cfg['gae_lambda_intra']
    across = cfg['reward']['round_gae_lambda']
    gamma = cfg['reward']['round_discount']
    rounds = []
    for i, row in enumerate(episode):
        if not i or row['round'] != episode[i-1]['round']:
            if i and row['round'] < episode[i-1]['round']:
                raise ValueError('Non-monotone round timeline')
            rounds.append(i)
        if row['seat'] not in range(4):
            raise ValueError('Missing seat for round GAE')

    # The anchor target integrates all shared rewards in that round. No
    # additional lambda factors for the number of decisions in future rounds.
    end = len(episode)
    continuation = 0.
    next_personal = {}
    for start in reversed(rounds):
        first = episode[start]
        next_team = {}
        first_personal = {}
        personal = [0.] * 4
        shared = 0.
        for i in range(end - 1, start - 1, -1):
            row = episode[i]
            seat = row['seat']
            shared += row['shared_reward']
            for s, reward in enumerate(row['seat_rewards']):
                personal[s] += reward

            # The last action of each surviving or eliminated seat has
            # exactly the same team continuation at this round boundary.
            if seat in next_team:
                team_target = shared + next_team[seat]
            else:
                team_target = shared + continuation
            personal_target = personal[seat] + next_personal.get(seat, 0.)
            row['team_return'] = team_target
            row['personal_return'] = personal_target

            pv = float(row['personal_value'])
            tv = float(row['value']) - pv
            # 'shared' already contains the entire suffix. Replace that
            # suffix with the next own decision's mixed bootstrap.
            next_team[seat] = (1-intra)*tv + intra*team_target - shared
            first_personal[seat] = (1-across)*pv + across*personal_target
            next_personal[seat] = (1-intra)*pv + intra*personal_target
            personal[seat] = 0.

        anchor = float(first['value']) - float(first['personal_value'])
        discount = gamma ** (first['progress'] - episode[start-1]['progress']) if start else 1.
        continuation = discount * ((1-across)*anchor + across*(shared + continuation))
        # No subsequent decision for a seat means no private bootstrap.
        next_personal = {s: discount * v for s, v in first_personal.items()}
        end = start

    returns = [r['team_return'] + r['personal_return'] for r in episode]
    return [v - float(r['value']) for r, v in zip(episode, returns)], returns
