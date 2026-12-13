"""Rotate one learning seat and broadcast its policy at update boundaries."""
import copy


class SeatCycle:
    def __init__(self, learner, interval, completed=0, saved=None):
        self.interval = interval
        self.completed = completed
        self.synced = completed - completed % interval
        self.frozen = copy.deepcopy(learner).eval().requires_grad_(False)
        if completed != self.synced:
            if saved is None or saved['synced'] != self.synced or saved['completed'] != completed:
                raise ValueError('Missing or stale frozen teammates for mid-cycle resume')
            self.frozen.load_state_dict(saved['state_dict'], strict=True)

    @property
    def seat(self):
        return (self.completed // self.interval) % 4

    def finish(self, learner, number):
        if number != self.completed + 1:
            raise ValueError('Non-consecutive seat update')
        if number % self.interval == 0:
            self.frozen.load_state_dict(learner.state_dict(), strict=True)
            self.synced = number
        self.completed = number

    def checkpoint(self, number):
        if number != self.completed:
            raise ValueError('Seat cycle and checkpoint update disagree')
        # At a boundary the learner state is itself the synchronized snapshot.
        if self.completed == self.synced:
            return None
        return dict(completed=number, synced=self.synced, state_dict=self.frozen.state_dict())


def select_policy_batch(ready, model, cycle):
    """Serve the oldest request and all others using the same weights."""
    if cycle is None:
        return model, list(ready)
    def learning(slot):
        return ready[slot][0]['seat'] == cycle.seat
    active = learning(next(iter(ready)))
    return (model if active else cycle.frozen), [s for s in ready if learning(s) == active]
