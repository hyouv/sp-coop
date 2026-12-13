import unittest
import torch
import test_learning as legacy

from layout_rl.aux_data import labels, relative_target, cases, settings
from layout_rl.aux_objective import batch_for, heads_and_optimizer, objective, task_loss
from layout_rl.aux_train import schedule, frozen_copy, verify_frozen
from layout_rl.runtime import ROOT


def fixture():
    players = [dict(seat=i, playerId='p'+str(i), alive=i!=1, lp=3 if i==0 else 8,
                    billedLpLost=7) for i in range(4)]
    after = [dict(p, alive=p['seat']>=2, billedLpLost=7+(5 if not p['seat'] else 0))
             for p in players]
    own = [dict(playerId='p'+str(i),countedLeaks=n) for i,n in ((0,6),(2,0),(3,2))]
    return dict(battle_audit_summary=dict.fromkeys(
        ('errors','droppedRounds','droppedFields','truncatedLists','pendingRounds'),0),
        round_starts=[dict(round=10,players=after)],victory=True,
        battle_audit=[dict(round=8,completed=True,fields=[],settlement=dict(
            before=dict(players=players,own=own),after=after,unite={'through':5})),
            dict(round=14,completed=True,fields=[],boss={'before':{'pool':dict(hp=0,maxHp=200)}}),
            dict(round=15,completed=True,fields=[],boss={'before':{'pool':dict(hp=5,maxHp=200)}})])


class AuditTargets(unittest.TestCase):
    def test_capped_detail_requires_verified_leak_counts(self):
        result = fixture()
        result['battle_audit_summary']['truncatedLists'] = 1
        fields = result['battle_audit'][0]['fields']
        for pid,n in [('p0',6),('p2',0),('p3',2)]:
            fields.append(dict(kind='normal',result=dict(perPlayer={pid:dict(countedLeakCount=n)})))
        fields.append(dict(kind='unite',result=dict(perPlayer={'p0':dict(countedLeakCount=0)})))
        self.assertEqual(labels(result),labels(fixture()))
        fields[0]['result']['perPlayer']['p0']['countedLeakCount'] = 5
        with self.assertRaisesRegex(ValueError, 'Unverified leak count'):
            labels(result)
        fields.pop(0)
        with self.assertRaisesRegex(ValueError, 'Unverified leak count'):
            labels(result)

    def test_rotation_dead_masks_and_overkill(self):
        rounds, future = labels(fixture())
        obs = relative_target(rounds,future,8,2)
        self.assertEqual(obs['clean'],[1.,0.,0.,0.])
        self.assertEqual(obs['active'],[1.,1.,1.,0.])
        self.assertEqual(obs['death'],[0.,0.,1.,0.])
        self.assertEqual(obs['defenders'],1)
        self.assertEqual(obs['loss'],3/40)
        self.assertEqual(obs['alive10'],2)
        self.assertEqual(obs['hp10'],16/101)
        self.assertEqual(obs['boss_dmg'],1)
        with self.assertRaises(ValueError):
            relative_target(rounds,future,8,1)

    def test_incomplete_audit_and_wipe(self):
        result = fixture()
        result['round_starts'] = []
        result['battle_audit'] = result['battle_audit'][:1]
        result['victory'] = False
        rounds, future = labels(result)
        self.assertEqual(future,dict(alive10=0,hp10=0.,boss_dmg=0.,win=0.))
        result['battle_audit_summary']['droppedRounds'] = 1
        with self.assertRaises(ValueError):
            labels(result)

    def test_boss_cannot_contribute_normal_or_past_targets(self):
        t = relative_target(*labels(fixture()),14,2)
        target = {k:torch.tensor([v]) for k,v in t.items()}
        raw = torch.zeros((1,28),requires_grad=True)
        total, _ = task_loss(raw,target,4)
        total.backward()
        self.assertEqual(raw.grad[0,:-2].abs().sum().item(),0)
        self.assertGreater(raw.grad[0,-2:].abs().sum().item(),0)

    def test_room_splits_and_epochs(self):
        cfg,base = settings(ROOT/'config/coop-aux-m0.json')
        rooms = []
        for k,n in [('train',cfg['train_shards']),('dev',cfg['collectors']),('eval',1),('test',1)]:
            for i in range(n):
                shard = cases(cfg,base,k,i)
                self.assertEqual(sum(x['mode'].endswith('hard') for x in shard),len(shard)//2)
                rooms.extend(x['seed'] for x in shard)
        self.assertEqual(len(set(rooms)),len(rooms))
        for e in range(1,cfg['epochs']+1):
            self.assertEqual(sorted(k for epoch,k in schedule(cfg) if e==epoch),list(range(cfg['train_shards'])))


class SupervisedUpdate(unittest.TestCase):
    def test_action_heads_frozen_and_no_ppo(self):
        setup = legacy.LearningChecks
        setup.setUpClass()
        case = setup()
        case.setUp()
        model = case.model
        model.enable_personal_critic()
        rows,_ = case.records()
        for row in rows:
            row.update(returns=1.,team_return=1.,personal_return=0.,
                       target=relative_target(*labels(fixture()),8,2))
        cfg,_ = settings(ROOT/'config/coop-aux-m0.json')
        heads,opt = heads_and_optimizer(model,cfg,'cpu')
        frozen = frozen_copy(model)
        self.assertTrue(any(k.startswith('layout_') for k in frozen))
        self.assertTrue(any(k.startswith('encoder.') for k in frozen))
        batch = batch_for(rows,'cpu')
        loss,stats = objective(model,heads,batch,cfg)
        self.assertLess(stats['kl_economy'].item()+stats['kl_layout'].item(),1e-5)
        loss.backward()
        for group in opt.param_groups:
            norm = torch.nn.utils.clip_grad_norm_(group['params'],float('inf'),error_if_nonfinite=True)
            self.assertGreater(norm.item(),0)
        before = {k:p.grad.clone() for k,p in model.named_parameters() if k.startswith('team_') and p.grad is not None}
        opt.zero_grad(set_to_none=True)
        # Change only the centralized MC targets. Actor gradients must match.
        batch['personal_return'].fill_(-2.)
        batch['team_return'].fill_(-2.)
        objective(model,heads,batch,cfg)[0].backward()
        for k,p in model.named_parameters():
            if k in before:
                torch.testing.assert_close(p.grad, before[k],atol=1e-6,rtol=1e-5)
        opt.step()
        verify_frozen(model,frozen)
