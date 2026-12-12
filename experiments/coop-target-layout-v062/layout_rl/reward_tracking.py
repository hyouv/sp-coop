"""Read-only per-seat bookkeeping for repository reward shaping."""
from stronghold_rl.rollout import prep_state_signature


class RewardTracker:
    def __init__(self):
        self.initial={};self.previous={};self.round=None
        self.loss_fraction=0.;self.seat_loss_fractions=[0.,0.,0.,0.]
        self.personal_loss_fractions=[0.,0.,0.,0.]
        self.boss_round=None
        self.repeats=0;self.repeats_by_seat=[0,0,0,0];self.seen=set()
        self.max_shop_levels=[1,1,1,1]

    def _accrue_shop_levels(self,players):
        for p in players:
            s=int(p['seat'])
            lv=int(p.get('shopLevel',1) or 1)
            if 0<=s<4 and lv>self.max_shop_levels[s]:self.max_shop_levels[s]=lv

    def _accrue_lp(self,players):
        total_delta=0.
        for s,lp in players.items():
            if s in self.initial:
                delta=max(0.,self.previous.get(s,lp)-lp)/self.initial[s]
                if 0<=s<4:
                    self.seat_loss_fractions[s]+=delta
                    # At the boss LP is merged. Do not charge an individual for
                    # the engine's redistribution of the remaining pool.
                    if self.boss_round is None or self.round < self.boss_round:
                        self.personal_loss_fractions[s]+=delta
                total_delta+=delta
        self.loss_fraction+=total_delta/max(1,len(players))

    def observe(self,frame,*,decision=False,is_layout=False):
        rnd=int(frame['pub']['round'])
        self.boss_round=frame['pub'].get('bossRound') or self.boss_round
        self._accrue_shop_levels(frame['pub']['players'])
        players={int(p['seat']):max(0.,float(p['lp'])) for p in frame['pub']['players']}
        for seat,lp in players.items():
            if lp>0 and seat not in self.initial:self.initial[seat]=lp
        if self.round is not None and rnd>self.round:
            # Mean seat-normalized loss keeps the solo reward scale in a team room.
            self._accrue_lp(players)
        if rnd!=self.round:self.seen.clear()
        self.round=rnd;self.previous=players
        if decision and frame['phase']=='PREP':
            # READY -> layout is an intentional change of decision type, not a cycle.
            seat=int(frame['seat'])
            signature=(seat,is_layout,prep_state_signature(frame))
            if signature in self.seen:
                self.repeats+=1
                if 0<=seat<4:self.repeats_by_seat[seat]+=1
            self.seen.add(signature)

    def fields(self):
        return dict(repeat_states=self.repeats,repeat_states_by_seat=list(self.repeats_by_seat),
            team_lp_loss_fraction=self.loss_fraction,seat_lp_loss_fractions=list(self.seat_loss_fractions),
            personal_loss_fractions=list(self.personal_loss_fractions),
            max_shop_levels_by_seat=list(self.max_shop_levels))

    def terminal(self,snapshot):
        """Read authoritative final public LP, including loss on the final round."""
        if snapshot is None:raise ValueError('Missing final public LP snapshot')
        self._accrue_shop_levels(snapshot['players'])
        players={int(p['seat']):max(0.,float(p['lp'])) for p in snapshot['players']}
        self._accrue_lp(players)
        self.previous=players
