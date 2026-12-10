"""Shared economy policy plus a complete-target autoregressive layout head."""
from __future__ import annotations
from contextlib import nullcontext
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import runtime
from .inventory_team import CoopPolicy
from .inventory_codec import CAT_STAGE
from .geometry import GEOM_DIM, get_range_geometry
from stronghold_rl.model import PolicyConfig, amp_autocast

STASH=144
DIRS=('RIGHT','UP','LEFT','DOWN')

def _fp32_layout_ctx(t):
    return torch.amp.autocast('cuda',enabled=False) if t.device.type=='cuda' else nullcontext()

def _tiles_to_bitmask(tiles):
    mask=0
    for idx,legal in enumerate(tiles):
        if legal:mask|=1<<idx
    return mask

def _set_to_bitmask(used):
    if isinstance(used,int):return used
    mask=0
    for tile in used:mask|=1<<tile
    return mask

def _max_deployable_bits(row_masks,used_mask,limit):
    """Exact maximum bipartite matching size via integer bitmasks + greedy degree short-circuit."""
    if limit<=0 or not row_masks:return 0
    inv_used=~used_mask
    avail=[m&inv_used for m in row_masks]
    avail=[m for m in avail if m]
    n=len(avail)
    if n==0:return 0
    cap=min(limit,n)
    if sum(1 for m in avail if m.bit_count()>=cap)>=cap:return cap
    if cap==1:return 1
    avail.sort(key=int.bit_count)
    owners={}
    matched=0
    for i in range(n):
        seen_mask=0
        def visit(u):
            nonlocal seen_mask
            cur=avail[u]&~seen_mask
            while cur:
                lsb=cur&-cur
                cur^=lsb
                if seen_mask&lsb:continue
                seen_mask|=lsb
                if lsb not in owners or visit(owners[lsb]):
                    owners[lsb]=u
                    return True
            return False
        if visit(i):
            matched+=1
            if matched>=cap:return matched
    return matched

def max_deployable(rows,used,limit):
    """Exact maximum bipartite matching size for remaining operators, capped at `limit`."""
    if limit<=0 or not rows:return 0
    row_masks=[_tiles_to_bitmask(r) for r in rows]
    return _max_deployable_bits(row_masks,_set_to_bitmask(used),limit)

def can_deploy_at_least(rows,used,need):
    """Exact bipartite feasibility for deploying at least `need` remaining operators."""
    if need<=0:return True
    if need>len(rows):return False
    return max_deployable(rows,used,need)>=need

def can_match(rows,used):
    """Bipartite assignment feasibility over engine-supplied legal tile masks.

    This solves occupancy only; it contains no terrain or game-rule implementation.
    """
    return can_deploy_at_least(rows,used,len(rows))

def expand_spec(spec,catalog):
    rows=[]
    if '_op_masks' not in spec:
        spec['_op_masks']=[_tiles_to_bitmask(o['tiles']) for o in spec['operators']]
    for i,o in enumerate(spec['operators']):
        rows.append(dict(source=o['source'],entity=catalog.entity_idx(o['id']),kind=0,op=i))
    for g in spec['summons']:
        for ordinal in range(g['count']):
            rows.append(dict(source=spec['operators'][g['ownerIndex']]['source'],entity=catalog.entity_idx(g['id']),
                kind=1,group=g,required=ordinal<g['required']))
    return rows

def choice_mask(row,spec,used,operator_choices):
    mask=np.zeros(145,bool)
    if row['kind']==0:
        i=row['op'];total=len(spec['operators'])
        op_masks=spec.get('_op_masks')
        if op_masks is None:
            op_masks=[_tiles_to_bitmask(o['tiles']) for o in spec['operators']]
            spec['_op_masks']=op_masks
        used_mask=_set_to_bitmask(used)
        rem_masks=op_masks[i+1:]
        max_deploy=min(spec.get('deployCap',total),total)
        max_stash=spec.get('maxStash',total)
        min_deploy=max(0,total-max_stash)
        deployed=sum(1 for c in operator_choices if c!=STASH)
        stashed=len(operator_choices)-deployed
        need_cap=max(0,max_deploy-deployed)
        cur_cap=_max_deployable_bits(op_masks[i:],used_mask,need_cap)
        target=max(min_deploy-deployed,cur_cap)
        if deployed<max_deploy:
            cur_avail=op_masks[i]&~used_mask
            need_after=max(0,target-1)
            while cur_avail:
                lsb=cur_avail&-cur_avail
                cur_avail^=lsb
                tile=lsb.bit_length()-1
                if _max_deployable_bits(rem_masks,used_mask|lsb,need_after)>=need_after:
                    mask[tile*4:tile*4+4]=True
        if stashed<max_stash and _max_deployable_bits(rem_masks,used_mask,max(0,target))>=max(0,target):
            mask[STASH]=True
        if not mask.any():raise RuntimeError('Engine operator masks have no valid roster/placement assignment')
    else:
        g=row['group'];owner_choice=operator_choices[g['ownerIndex']]
        if owner_choice!=STASH:
            legal=g['legal'][owner_choice]
            for tile,allowed in enumerate(legal):
                if allowed and tile not in used:mask[tile*4:tile*4+4]=True
        # Stashed owners and stashed summons map to STASH.
        mask[STASH]=True
    return mask

def decoded_plan(spec,rows,choices):
    operators=[];summons=[]
    for row,choice in zip(rows,choices):
        if choice==STASH:continue
        cell,d=divmod(choice,4)
        target=dict(row=9+cell//9,col=2+cell%9,dir=DIRS[d])
        if row['kind']==0:operators.append(dict(uid=spec['operators'][row['op']]['uid'],**target))
        else:summons.append(dict(ownerUid=row['group']['ownerUid'],tokenId=row['group']['id'],**target))
    return dict(operators=operators,summons=summons)

class TargetPolicy(CoopPolicy):
    def __init__(self,catalog,config=None,variant='team'):
        super().__init__(catalog,config or PolicyConfig(d_model=384,n_heads=8,n_layers=8,dim_ff=1024,dropout=0),variant)
        d=self.cfg.d_model;w=128
        self.layout_kind=nn.Embedding(2,d)
        self.layout_unit=nn.Linear(d,w)
        self.layout_global=nn.Linear(d,w)
        self.layout_tile=nn.Linear(d,w)
        self.layout_facing=nn.Embedding(4,w)
        self.layout_stash=nn.Parameter(torch.randn(w)*.02)
        self.layout_geom_proj=nn.Linear(GEOM_DIM,w)
        self.layout_occ_proj=nn.Linear(w,w)
        nn.init.zeros_(self.layout_occ_proj.weight);nn.init.zeros_(self.layout_occ_proj.bias)
        self.layout_gru=nn.GRUCell(w,w)
        self.layout_width=w
        self.catalog=catalog
        geom=get_range_geometry(catalog)
        self.register_buffer('range_geom_table',torch.from_numpy(geom.table),persistent=False)
        self.register_buffer('range_cov_table',torch.from_numpy(geom.coverage_table),persistent=False)
        self.register_buffer('entity_range_idx',torch.from_numpy(geom.entity_range_idx),persistent=False)
        self._cpu_geom_table=geom.table
        self._cpu_cov_table=geom.coverage_table
        self._cpu_entity_range_idx=geom.entity_range_idx
        self.cpu_layout_decode=True
        self._cpu_layout_cache=None
        self.configure_trainable('full')

    def randomize_all(self):
        # Also independently initialize the cloned Transformer layers; never load
        # old learned embeddings, team projections, value weights or optimizer state.
        for m in self.modules():
            if isinstance(m,nn.MultiheadAttention):m._reset_parameters()
            elif isinstance(m,(nn.Linear,nn.Embedding,nn.LayerNorm,nn.GRUCell)):m.reset_parameters()
        nn.init.normal_(self.layout_stash,std=.02)
        nn.init.normal_(self.critic_head[-1].weight,std=.01);nn.init.zeros_(self.critic_head[-1].bias)
        nn.init.normal_(self.team_mid_out.weight,std=.02);nn.init.zeros_(self.team_mid_out.bias)
        nn.init.normal_(self.team_out.weight,std=.02);nn.init.zeros_(self.team_out.bias)
        nn.init.normal_(self.layout_occ_proj.weight,std=.02);nn.init.zeros_(self.layout_occ_proj.bias)
        self.configure_trainable('full')

    def _layout_stage_boss(self,cat,cont):
        stage_idx=cat[:,2,CAT_STAGE].long().clamp(0,self.range_geom_table.shape[0]-1)
        is_boss=(cont[:,2,7]>0.5).long()
        return stage_idx,is_boss

    def _layout_context(self,h):
        tiles=self.layout_tile(h[:,12:48])
        keys=(tiles[:,:,None]+self.layout_facing.weight[None,None]).reshape(len(h),144,-1)
        keys=torch.cat((keys,self.layout_stash[None,None].expand(len(h),1,-1)),1)
        return keys,torch.tanh(self.layout_global(h[:,0]))

    def _layout_step_logits(self,query,keys,tile_occ,geom_step):
        # query: [B, w], keys: [B, 145, w], tile_occ: [B, 36, w], geom_step: [B, 144, GEOM_DIM]
        scale=math.sqrt(self.layout_width)
        logits=torch.einsum('bd,bkd->bk',query,keys)
        occ_scores=torch.einsum('bd,bcd->bc',query,tile_occ).repeat_interleave(4,dim=1)
        q_geom=F.linear(query,self.layout_geom_proj.weight.t())
        geom_scores=torch.einsum('bg,bkg->bk',q_geom,geom_step.to(query.dtype))+(query*self.layout_geom_proj.bias).sum(-1,keepdim=True)
        logits=torch.cat((logits[:,:144]+occ_scores+geom_scores,logits[:,144:]),dim=1)
        return logits/scale

    def _layout_step_update(self,unit,selected,active,keys,hidden,tile_occ,geom_step,range_idx):
        b=len(unit);ar=torch.arange(b,device=unit.device)
        placed=active&(selected!=STASH)
        cell=(selected//4).clamp_max(35)
        d_idx=(selected%4).clamp_max(3)
        safe_sel=selected.clamp_max(143)
        sel_geom=geom_step[ar,safe_sel].to(unit.dtype)
        sel_geom_key=self.layout_geom_proj(sel_geom)*placed.unsqueeze(-1)
        sel_occ_key=tile_occ[ar,cell]*placed.unsqueeze(-1)
        sel_key=keys[ar,selected]+sel_geom_key+sel_occ_key
        next_hidden=self.layout_gru(unit+sel_key,hidden)
        hidden=torch.where(active[:,None],next_hidden,hidden)
        occ_delta=self.layout_occ_proj(unit+self.layout_facing.weight[d_idx])*placed.unsqueeze(-1)
        cov=self.range_cov_table[range_idx,safe_sel].to(tile_occ.dtype)
        tile_occ=tile_occ+cov.unsqueeze(-1)*occ_delta.unsqueeze(1)
        return hidden,tile_occ

    def _cpu_layout_weights(self):
        weights=(
            self.layout_gru.weight_ih,self.layout_gru.weight_hh,self.layout_gru.bias_ih,self.layout_gru.bias_hh,
            self.layout_geom_proj.weight,self.layout_geom_proj.bias,
            self.layout_occ_proj.weight,self.layout_occ_proj.bias,
            self.layout_facing.weight,
        )
        key=tuple((id(w),w._version) for w in weights)
        if self._cpu_layout_cache is None or self._cpu_layout_cache[0]!=key:
            self._cpu_layout_cache=(key,tuple(w.detach().float().cpu() for w in weights))
        return self._cpu_layout_cache[1]

    @torch.no_grad()
    def prepare_layout_cpu(self,specs,*,encoded,cat,cont,device='cuda',bf16=False):
        rows=[expand_spec(s,self.catalog) for s in specs]
        lengths=[len(x) for x in rows];b=len(rows);max_steps=max(lengths,default=0)
        h,values=encoded
        values_list=values.float().cpu().tolist()
        if max_steps==0:
            return dict(rows=rows,lengths=lengths,max_steps=0,values_list=values_list)
        stage_cpu=cat[:,2,CAT_STAGE].long().clamp(0,self._cpu_geom_table.shape[0]-1).cpu().numpy()
        boss_cpu=(cont[:,2,7]>0.5).long().cpu().numpy()
        with _fp32_layout_ctx(h):
            h32=h.float()
            keys,hidden=self._layout_context(h32)
            source_cpu=torch.zeros((b,max_steps),dtype=torch.long)
            entity_cpu=torch.zeros((b,max_steps),dtype=torch.long)
            kind_cpu=torch.zeros((b,max_steps),dtype=torch.long)
            for i,r in enumerate(rows):
                for step,item in enumerate(r):
                    source_cpu[i,step]=item['source'];entity_cpu[i,step]=item['entity'];kind_cpu[i,step]=item['kind']
            source_dev=source_cpu.to(h.device);entity_dev=entity_cpu.to(h.device);kind_dev=kind_cpu.to(h.device)
            b_idx=torch.arange(b,device=h.device)[:,None]
            units=self.layout_unit(h32[b_idx,source_dev]+self.entity_emb(entity_dev)+self.layout_kind(kind_dev))
        return dict(rows=rows,lengths=lengths,max_steps=max_steps,values_list=values_list,
            keys_cpu=keys.float().cpu(),hidden_cpu=hidden.float().cpu(),units_cpu=units.float().cpu(),
            entity_cpu=entity_cpu.numpy(),stage_cpu=stage_cpu,boss_cpu=boss_cpu,
            layout_weights=self._cpu_layout_weights())

    @torch.no_grad()
    def decode_layout_cpu(self,specs,rngs,prepared,*,temperature=1.):
        if temperature<0:raise ValueError('Sampling temperature must be nonnegative')
        rows=prepared['rows'];lengths=prepared['lengths'];max_steps=prepared['max_steps']
        b=len(rows);used=[set() for _ in rows];ops=[[] for _ in rows];choices=[[] for _ in rows];masks=[[] for _ in rows];step_lps=[[] for _ in rows]
        if max_steps>0:
            keys_cpu=prepared['keys_cpu'];hidden_cpu=prepared['hidden_cpu'];units_cpu=prepared['units_cpu']
            entity_np=prepared['entity_cpu'];stage_np=prepared['stage_cpu'];boss_np=prepared['boss_cpu']
            w_ih,w_hh,b_ih,b_hh,w_geom,b_geom,w_occ,b_occ,facing_w=prepared['layout_weights']
            scale=math.sqrt(self.layout_width);ar_cpu=torch.arange(b)
            tile_occ=torch.zeros((b,36,self.layout_width),dtype=torch.float32)
            lp_cpu=torch.zeros(b,dtype=torch.float32);ent_cpu=torch.zeros(b,dtype=torch.float32)
            for step in range(max_steps):
                active=torch.tensor([step<n for n in lengths],dtype=torch.bool)
                cpu_mask=np.zeros((b,145),bool)
                for i,r in enumerate(rows):
                    if step<len(r):cpu_mask[i]=choice_mask(r[step],specs[i],used[i],ops[i])
                    else:cpu_mask[i,STASH]=True
                mask_cpu=torch.from_numpy(cpu_mask)
                r_idx=self._cpu_entity_range_idx[entity_np[:,step]]
                geom_step=torch.from_numpy(self._cpu_geom_table[stage_np,boss_np,r_idx])
                query=torch.tanh(units_cpu[:,step]+hidden_cpu)
                logits=torch.einsum('bd,bkd->bk',query,keys_cpu)
                occ_scores=torch.einsum('bd,bcd->bc',query,tile_occ).repeat_interleave(4,dim=1)
                q_geom=F.linear(query,w_geom.t())
                geom_scores=torch.einsum('bg,bkg->bk',q_geom,geom_step)+(query*b_geom).sum(-1,keepdim=True)
                logits=torch.cat((logits[:,:144]+occ_scores+geom_scores,logits[:,144:]),dim=1)/scale
                raw=logits.masked_fill(~mask_cpu,-1e9);logs=F.log_softmax(raw,-1)
                if temperature==0:selected=raw.argmax(-1)
                else:
                    probs=F.softmax((logits/temperature).masked_fill(~mask_cpu,float('-inf')),-1).masked_fill(~mask_cpu,0.)
                    cdf=probs.cumsum(-1);total=cdf[:,-1:].clamp_min(torch.finfo(torch.float32).tiny)
                    uniforms=torch.tensor([rng.random() if step<lengths[i] else .5 for i,rng in enumerate(rngs)],dtype=torch.float32).clamp(0.,1.-torch.finfo(torch.float32).eps)[:,None]*total
                    selected=(cdf<=uniforms).sum(-1)
                    last_legal=(mask_cpu.to(torch.int64)*torch.arange(145)).amax(-1)
                    selected=torch.where(selected<145,selected,last_legal)
                    selected=torch.where(mask_cpu.gather(1,selected[:,None]).squeeze(1),selected,last_legal)
                step_lp=logs.gather(1,selected[:,None]).squeeze(1)
                lp_cpu+=step_lp*active
                ent_cpu+=-(logs*logs.exp()).sum(-1)*active
                placed=active&(selected!=STASH)
                cell=(selected//4).clamp_max(35);d_idx=(selected%4).clamp_max(3)
                sel_geom=geom_step[ar_cpu,selected.clamp_max(143)]
                sel_geom_key=F.linear(sel_geom,w_geom,b_geom)*placed.unsqueeze(-1)
                sel_occ_key=tile_occ[ar_cpu,cell]*placed.unsqueeze(-1)
                sel_key=keys_cpu[ar_cpu,selected]+sel_geom_key+sel_occ_key
                next_hidden=torch._VF.gru_cell(units_cpu[:,step]+sel_key,hidden_cpu,w_ih,w_hh,b_ih,b_hh)
                hidden_cpu=torch.where(active[:,None],next_hidden,hidden_cpu)
                occ_delta=F.linear(units_cpu[:,step]+facing_w[d_idx],w_occ,b_occ)*placed.unsqueeze(-1)
                cov_cpu=torch.from_numpy(self._cpu_cov_table[r_idx,selected.clamp_max(143).numpy()])
                tile_occ=tile_occ+cov_cpu.unsqueeze(-1)*occ_delta.unsqueeze(1)
                step_lp_list=step_lp.tolist()
                for i,choice in enumerate(selected.tolist()):
                    if not cpu_mask[i,choice]:raise FloatingPointError('Sampling selected a masked target')
                    if step>=lengths[i]:continue
                    choices[i].append(choice);masks[i].append(torch.from_numpy(cpu_mask[i].copy()));step_lps[i].append(float(step_lp_list[i]))
                    if rows[i][step]['kind']==0:ops[i].append(choice)
                    if choice!=STASH:used[i].add(choice//4)
            lp_list=lp_cpu.tolist()
            ent_list=(ent_cpu/torch.tensor(lengths,dtype=torch.float32).clamp_min(1)).tolist()
        else:
            lp_list=[0.]*b;ent_list=[0.]*b
        records=[]
        for i,r in enumerate(rows):
            records.append(dict(source=torch.tensor([x['source'] for x in r],dtype=torch.long),
                entity=torch.tensor([x['entity'] for x in r],dtype=torch.long),kind=torch.tensor([x['kind'] for x in r],dtype=torch.long),
                choices=torch.tensor(choices[i],dtype=torch.long),masks=torch.stack(masks[i]) if masks[i] else torch.empty((0,145),dtype=torch.bool),
                old_step_log_probs=torch.tensor(step_lps[i],dtype=torch.float32)))
        return dict(plans=[decoded_plan(s,r,c) for s,r,c in zip(specs,rows,choices)],records=records,
            log_prob=lp_list,value=prepared['values_list'],entropy=ent_list)

    @torch.no_grad()
    def act_layout(self,cat,cont,valid,specs,rngs,*,temperature=1.,device='cuda',bf16=False,encoded=None,decode_on_cpu=None):
        if temperature<0:raise ValueError('Sampling temperature must be nonnegative')
        with amp_autocast(device,bf16):
            if encoded is None:
                cat_dev=cat.to(device);cont_dev=cont.to(device);valid_dev=valid.to(device)
                h=self.encode_tokens(cat_dev,cont_dev,valid_dev)
                values=self.predict_values(h[:,1]).clone()
            else:
                h,values=encoded
                cat_dev=cat.to(device) if cat.device!=h.device else cat
                cont_dev=cont.to(device) if cont.device!=h.device else cont
        use_cpu=(self.cpu_layout_decode if decode_on_cpu is None else bool(decode_on_cpu)) and h.device.type!='cpu'
        if use_cpu:
            return self.decode_layout_cpu(specs,rngs,self.prepare_layout_cpu(specs,encoded=(h,values),cat=cat_dev,cont=cont_dev,device=device,bf16=bf16),temperature=temperature)
        rows=[expand_spec(s,self.catalog) for s in specs]
        used=[set() for _ in rows];ops=[[] for _ in rows];choices=[[] for _ in rows];masks=[[] for _ in rows];step_lps=[[] for _ in rows]
        lengths=[len(x) for x in rows];b=len(rows);max_steps=max(lengths,default=0)
        with _fp32_layout_ctx(h):
            h32=h.float()
            keys,hidden=self._layout_context(h32)
            stage_idx,is_boss=self._layout_stage_boss(cat_dev,cont_dev)
            tile_occ=torch.zeros((b,36,self.layout_width),dtype=keys.dtype,device=h.device)
            lp=torch.zeros(b,device=h.device);entropy=torch.zeros_like(lp)
            ar=torch.arange(b,device=h.device)
            for step in range(max_steps):
                active=torch.tensor([step<n for n in lengths],device=h.device)
                source=torch.tensor([r[step]['source'] if step<len(r) else 0 for r in rows],device=h.device)
                entity=torch.tensor([r[step]['entity'] if step<len(r) else 0 for r in rows],device=h.device)
                kind=torch.tensor([r[step]['kind'] if step<len(r) else 0 for r in rows],device=h.device)
                cpu_mask=np.zeros((b,145),bool)
                for i,r in enumerate(rows):
                    if step<len(r):cpu_mask[i]=choice_mask(r[step],specs[i],used[i],ops[i])
                    else:cpu_mask[i,STASH]=True
                mask=torch.from_numpy(cpu_mask).to(h.device)
                unit=self.layout_unit(h32[ar,source]+self.entity_emb(entity)+self.layout_kind(kind))
                r_idx=self.entity_range_idx[entity]
                geom_step=self.range_geom_table[stage_idx,is_boss,r_idx]
                logits=self._layout_step_logits(torch.tanh(unit+hidden),keys,tile_occ,geom_step)
                raw=logits.float().masked_fill(~mask,-1e9);logs=F.log_softmax(raw,-1)
                if temperature==0:selected=raw.argmax(-1)
                else:
                    probs=F.softmax((logits.float()/temperature).masked_fill(~mask,float('-inf')),-1).masked_fill(~mask,0.)
                    cdf=probs.cumsum(-1);total=cdf[:,-1:].clamp_min(torch.finfo(torch.float32).tiny)
                    uniforms=torch.tensor([rng.random() if step<lengths[i] else .5 for i,rng in enumerate(rngs)],device=h.device,dtype=torch.float32).clamp(0.,1.-torch.finfo(torch.float32).eps)[:,None]*total
                    selected=(cdf<=uniforms).sum(-1)
                    last_legal=(mask.to(torch.int64)*torch.arange(145,device=h.device)).amax(-1)
                    selected=torch.where(selected<145,selected,last_legal)
                    selected=torch.where(mask.gather(1,selected[:,None]).squeeze(1),selected,last_legal)
                step_lp=logs.gather(1,selected[:,None]).squeeze(1)
                lp+=step_lp*active
                entropy+=-(logs*logs.exp()).sum(-1)*active
                hidden,tile_occ=self._layout_step_update(unit,selected,active,keys,hidden,tile_occ,geom_step,r_idx)
                step_lp_list=step_lp.cpu().tolist()
                for i,choice in enumerate(selected.cpu().tolist()):
                    if not cpu_mask[i,choice]:raise FloatingPointError('Sampling selected a masked target')
                    if step>=lengths[i]:continue
                    choices[i].append(choice);masks[i].append(torch.from_numpy(cpu_mask[i].copy()));step_lps[i].append(float(step_lp_list[i]))
                    if rows[i][step]['kind']==0:ops[i].append(choice)
                    if choice!=STASH:used[i].add(choice//4)
        lp_list=lp.cpu().tolist();values_list=values.float().cpu().tolist()
        ent_list=(entropy/torch.tensor(lengths,device=h.device).clamp_min(1)).cpu().tolist()
        records=[]
        for i,r in enumerate(rows):
            records.append(dict(source=torch.tensor([x['source'] for x in r],dtype=torch.long),
                entity=torch.tensor([x['entity'] for x in r],dtype=torch.long),kind=torch.tensor([x['kind'] for x in r],dtype=torch.long),
                choices=torch.tensor(choices[i],dtype=torch.long),masks=torch.stack(masks[i]) if masks[i] else torch.empty((0,145),dtype=torch.bool),
                old_step_log_probs=torch.tensor(step_lps[i],dtype=torch.float32)))
        return dict(plans=[decoded_plan(s,r,c) for s,r,c in zip(specs,rows,choices)],records=records,
            log_prob=lp_list,value=values_list,entropy=ent_list)

    def evaluate_layout(self,cat,cont,valid,records):
        h=self.encode_tokens(cat,cont,valid);value=self.predict_values(h[:,1]).clone()
        with _fp32_layout_ctx(h):
            h32=h.float()
            keys,hidden=self._layout_context(h32);device=h.device;b=len(records)
            stage_idx,is_boss=self._layout_stage_boss(cat,cont)
            tile_occ=torch.zeros((b,36,self.layout_width),dtype=keys.dtype,device=device)
            lengths=[len(r['choices']) for r in records]
            lp=torch.zeros(b,device=device);entropy=torch.zeros_like(lp)
            ar=torch.arange(b,device=device)
            for step in range(max(lengths,default=0)):
                active=torch.tensor([step<n for n in lengths],device=device)
                fields={k:torch.tensor([int(r[k][step]) if step<lengths[i] else (STASH if k=='choices' else 0)
                    for i,r in enumerate(records)],device=device) for k in ('source','entity','kind','choices')}
                mask=torch.zeros((b,145),dtype=torch.bool,device=device);mask[:,STASH]=True
                for i,r in enumerate(records):
                    if step<lengths[i]:mask[i]=r['masks'][step].to(device)
                unit=self.layout_unit(h32[ar,fields['source']]+self.entity_emb(fields['entity'])+self.layout_kind(fields['kind']))
                r_idx=self.entity_range_idx[fields['entity']]
                geom_step=self.range_geom_table[stage_idx,is_boss,r_idx]
                logits=self._layout_step_logits(torch.tanh(unit+hidden),keys,tile_occ,geom_step)
                logs=F.log_softmax(logits.float().masked_fill(~mask,-1e9),-1)
                selected=fields['choices']
                if not mask.gather(1,selected[:,None]).all():raise ValueError('Stored layout choice violates its rollout mask')
                lp=lp+logs.gather(1,selected[:,None]).squeeze(1)*active
                entropy=entropy-(logs*logs.exp()).sum(-1)*active
                hidden,tile_occ=self._layout_step_update(unit,selected,active,keys,hidden,tile_occ,geom_step,r_idx)
        # Zero-choice layouts still have a valid value loss and exactly zero policy log probability.
        return dict(log_prob=lp,entropy=entropy/torch.tensor(lengths,device=device).clamp_min(1),value=value)
