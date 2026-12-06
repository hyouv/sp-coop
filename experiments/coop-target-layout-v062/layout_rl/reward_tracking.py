"""Read-only per-seat bookkeeping for repository reward shaping."""
from stronghold_rl.rollout import prep_state_signature


class RewardTracker:
    def __init__(self):
        self.initial={};self.previous={};self.round=None
        self.loss_fraction=0.;self.repeats=0;self.seen=set()

    def observe(self,frame,*,decision=False,is_layout=False):
        rnd=int(frame['pub']['round'])
        players={int(p['seat']):max(0.,float(p['lp'])) for p in frame['pub']['players']}
        for seat,lp in players.items():
            if lp>0 and seat not in self.initial:self.initial[seat]=lp
        if self.round is not None and rnd>self.round:
            # Mean seat-normalized loss keeps the solo reward scale in a team room.
            self.loss_fraction+=sum(max(0.,self.previous.get(s,lp)-lp)/self.initial[s]
                for s,lp in players.items() if s in self.initial)/4
        if rnd!=self.round:self.seen.clear()
        self.round=rnd;self.previous=players
        if decision and frame['phase']=='PREP':
            # READY -> layout is an intentional change of decision type, not a cycle.
            signature=(int(frame['seat']),is_layout,prep_state_signature(frame))
            if signature in self.seen:self.repeats+=1
            self.seen.add(signature)

    def fields(self):
        return dict(repeat_states=self.repeats,team_lp_loss_fraction=self.loss_fraction)

    def terminal(self,snapshot):
        """Read authoritative final public LP, including loss on the final round."""
        if snapshot is None:raise ValueError('Missing final public LP snapshot')
        players={int(p['seat']):max(0.,float(p['lp'])) for p in snapshot['players']}
        self.loss_fraction+=sum(max(0.,self.previous.get(s,lp)-lp)/self.initial[s]
            for s,lp in players.items() if s in self.initial)/4
        self.previous=players
