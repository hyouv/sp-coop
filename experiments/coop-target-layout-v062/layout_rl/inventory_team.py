# Local dynamic-inventory team encoders; no fixed stash capacity.
"""Residual teammate attention and an independent centralized team critic."""
from __future__ import annotations
import math
from dataclasses import replace
import numpy as np
import torch
from torch import nn

from .inventory_codec import _fill_features_numpy, compute_team_pool_context, CONT_DIM, VALUE_CLS_IDX
from .inventory_policy import StrongholdPolicyNet, PolicyConfig, inventory_positions
from .distributional import VALUE_BINS, VALUE_MIN, VALUE_MAX, expected_value


def encode_team_into(frame,catalog,cat,cont,valid,prep,*,own_encoded=None):
    n=cat.size//(4*12)
    cat=cat.reshape(4,n,12);cont=cont.reshape(4,n,CONT_DIM);valid=valid.reshape(4,n)
    seat=int(frame['seat'])
    players={int(p['seat']):p for p in frame['pub']['players']}
    own_by_seat={int(p['seat']):p['own'] for p in frame['team']}
    detail_by_seat={int(p['seat']):p.get('detail') for p in frame['team']}
    if detail_by_seat.get(seat) is None and frame.get('detail') is not None:
        detail_by_seat[seat]=frame['detail']
    meta_by_seat={int(p['seat']):p for p in frame['teamMeta']}
    actor_id=players[seat]['playerId']
    pair=next((p for p in frame['pub'].get('bossPairs') or [] if actor_id in p),[])
    # Original engine supplies already transformed Boss positions and directions.
    coords={}
    for m in frame['teamMeta']:
        mate=m.get('bossMate')
        if mate:
            coords[mate['playerId']]={int(u['uid']):u for u in mate['units']}
    for rel in range(4):
        s=(seat+rel)%4
        if s not in players or s not in own_by_seat:
            valid[rel]=False
            continue
        p=players[s];own=own_by_seat[s]
        if rel==0 and own_encoded is not None:
            np.copyto(cat[0],own_encoded[0])
            np.copyto(cont[0],own_encoded[1])
            np.copyto(valid[0],own_encoded[2])
        else:
            mock={'phase':frame['phase'],'pub':frame['pub'],'own':own,'detail':detail_by_seat.get(s)}
            team_ctx=compute_team_pool_context(frame,catalog,for_seat=s)
            _fill_features_numpy(mock,catalog,cat[rel],cont[rel],valid[rel],prep[s],team_ctx=team_ctx)
        # Token 1 is a dedicated public relationship/status token in the small encoders.
        f=cont[rel,1];f[:]=0
        f[:12]=[1.,float(p['alive']),float(p.get('ready',False)),
                float(p['playerId'] in pair and s!=seat),s/3,rel/3,
                float(p.get('shopLevel',1))/6,float(p.get('boardCount',0))/12,
                float(frame['pub'].get('teamLp') or 0)/120,prep[s]/80,
                float(bool(meta_by_seat[s].get('bossMate'))),float(s==seat)]
        mate=meta_by_seat[s].get('bossMate') or {}
        f[12]=float(mate.get('side')=='R')  # partner on right => own side is left
        f[13]=float(mate.get('side')=='L')
        draft=frame['pub'].get('draft') if frame['phase']=='BAND_DRAFT' else frame['pub'].get('sp') if frame['phase']=='SP_DRAFT' else None
        if draft and p['playerId'] in (draft.get('order') or []):
            order=draft['order'];picks=draft.get('picks') or {}
            f[14]=order.index(p['playerId'])/max(1,len(order)-1)
            f[15]=1.;f[16]=float(draft.get('turn')==p['playerId'])
            f[17]=float(p['playerId'] in picks and picks[p['playerId']] is not None)
            f[18]=float((draft.get('skipsLeft') or {}).get(p['playerId'],0))/2
            f[19]=sum(x not in picks or picks[x] is None for x in order)/max(1,len(order))
        world=coords.get(p['playerId'],{})
        for unit in own.get('board') or []:
            w=world.get(int(unit['uid']))
            if w:
                idx=12+(int(unit['row'])-9)*9+int(unit['col'])-2
                # Separate team schema: [18,19] become actual shared Boss coordinates.
                cont[rel,idx,18]=float(w['y'])/12
                cont[rel,idx,19]=float(w['x'])/20
                cat[rel,idx,11]={'RIGHT':1,'UP':2,'LEFT':3,'DOWN':4}.get(w.get('dir'),0)


class SmallTeamEncoder(nn.Module):
    def __init__(self,catalog,width=128):
        super().__init__()
        self.width=width
        sizes=[16,catalog.num_entities]+[catalog.num_items]*6+[catalog.num_bands+1,catalog.num_bonds+1,catalog.num_stages,5]
        self.emb=nn.ModuleList(nn.Embedding(n,width) for n in sizes)
        self.register_buffer('embedding_offsets',torch.tensor([0]+list(np.cumsum(sizes)[:-1])),persistent=False)
        self.vectorized_embeddings=False
        self.slot=nn.Embedding(121,width)
        self.seat=nn.Embedding(4,width)
        self.cont=nn.Sequential(nn.Linear(CONT_DIM,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,width))
        self.norm=nn.LayerNorm(width)
        layer=nn.TransformerEncoderLayer(width,4,width*4,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.queries=nn.Parameter(torch.randn(4,width)*.02)
        self.pool=nn.MultiheadAttention(width,4,batch_first=True)
        cross_layer=nn.TransformerEncoderLayer(width,4,width*4,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.cross_seat=nn.TransformerEncoder(cross_layer,2,enable_nested_tensor=False)

    @torch.no_grad()
    def seed_from_actor(self,actor):
        """Carry over entity/equipment/bond semantics instead of relearning IDs."""
        gen=torch.Generator().manual_seed(20261201)
        projection=torch.linalg.qr(torch.randn(actor.cfg.d_model,self.width,generator=gen),mode='reduced').Q
        tables=[actor.seg_emb.weight,actor.entity_emb.weight+actor.bond_prior_proj(actor.entity_bond_table)]
        tables += [actor.equip_emb.weight+actor.equip_slot_emb.weight[j] for j in range(6)]
        tables += [actor.band_emb.weight,actor.bond_emb.weight,actor.stage_emb.weight,actor.dir_emb.weight]
        for emb,table in zip(self.emb,tables):emb.weight.copy_(table@projection)
        self.slot.weight.copy_(actor.slot_emb.weight@projection)

    def forward(self,cat,cont,valid):
        b=cat.shape[0];n=cat.numel()//(b*4*12)
        cat=cat.reshape(b*4,n,12).long()
        cont=cont.reshape(b*4,n,CONT_DIM).float()
        valid=valid.reshape(b*4,n)
        x=self.cont(cont)+inventory_positions(self.slot,n)[None]
        # Equipment slots are isolated; absent equipment must contribute nothing.
        if self.vectorized_embeddings:
            # Keep separate learned tables and all checkpoint/optimizer keys.
            pieces=[
                torch.cat((e.weight.new_zeros((1,self.width)),e.weight[1:]),dim=0) if 2<=i<8 else e.weight
                for i,e in enumerate(self.emb)
            ]
            table=torch.cat(pieces,dim=0)
            flat_idx=(cat+self.embedding_offsets).reshape(-1,12)
            x=x+nn.functional.embedding_bag(flat_idx,table,mode='sum').reshape(b*4,n,self.width)
        else:
            for i,emb in enumerate(self.emb):
                y=emb(cat[:,:,i])
                if 2<=i<8:y=y*(cat[:,:,i]>0).unsqueeze(-1)
                x=x+y
        x=x+self.seat.weight.repeat(b,1).unsqueeze(1)
        has_valid=valid.any(dim=-1)
        pad_mask=~valid
        if not has_valid.all():
            pad_mask=pad_mask.clone()
            pad_mask[~has_valid,0]=False
        x=self.encoder(self.norm(x),src_key_padding_mask=pad_mask)
        q=self.queries.unsqueeze(0).expand(b*4,-1,-1)
        pooled,_=self.pool(q,x,x,key_padding_mask=pad_mask,need_weights=False)
        if not has_valid.all():
            mask_f=has_valid.to(x.dtype)
            x=x*mask_f[:,None,None]
            pooled=pooled*mask_f[:,None,None]
        pooled=self.cross_seat(pooled.reshape(b,16,self.width))
        return pooled,x.reshape(b,4,n,self.width)


class CoopPolicy(StrongholdPolicyNet):
    def __init__(self,catalog,config,variant='team'):
        super().__init__(catalog,config)
        self.variant=variant
        self.team_encoder=SmallTeamEncoder(catalog)
        self.team_project=nn.Linear(128,config.d_model)
        self.team_mid_norm=nn.LayerNorm(config.d_model)
        self.team_mid_attention=nn.MultiheadAttention(config.d_model,8,batch_first=True)
        self.team_mid_out=nn.Linear(config.d_model,config.d_model)
        nn.init.zeros_(self.team_mid_out.weight);nn.init.zeros_(self.team_mid_out.bias)
        self.team_attention=nn.MultiheadAttention(config.d_model,8,batch_first=True)
        self.team_out=nn.Linear(config.d_model,config.d_model)
        nn.init.zeros_(self.team_out.weight);nn.init.zeros_(self.team_out.bias)
        self.team_norm=nn.LayerNorm(config.d_model)
        self.critic_encoder=SmallTeamEncoder(catalog)
        self.critic_own_proj=nn.Sequential(nn.Linear(config.d_model,256),nn.LayerNorm(256),nn.GELU())
        self.critic_team_proj=nn.Sequential(nn.Flatten(1),nn.Linear(16*128,256),nn.LayerNorm(256),nn.GELU())
        self.critic_head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,VALUE_BINS))
        nn.init.zeros_(self.critic_head[-1].weight);nn.init.zeros_(self.critic_head[-1].bias)
        self.register_buffer('value_bins',torch.linspace(VALUE_MIN,VALUE_MAX,VALUE_BINS),persistent=False)
        self.aux_head=nn.Sequential(nn.Linear(config.d_model,256),nn.GELU(),nn.Linear(256,4))
        visible=torch.zeros(121,dtype=torch.bool)
        visible[:4]=True;visible[5:63]=True;visible[87:]=True
        self.register_buffer('public_token_mask',visible,persistent=False)
        self._team_value=None
        self._team_value_logits=None
        self._compiled_encoder=None
        self._compile_config=None

    def enable_personal_critic(self):
        # Scalar return for local penalties. Keep legacy state dicts and the team
        # distribution unchanged, including the actor's initial output.
        head=nn.Sequential(nn.Linear(512,256),nn.GELU(),nn.Linear(256,1))
        nn.init.zeros_(head[-1].weight)
        nn.init.zeros_(head[-1].bias)
        self.critic_personal=head.to(self.critic_head[-1].weight)

    def enable_compiled_encoder(self,enabled=True,*,mode='default',dynamic=True):
        if not enabled or not torch.cuda.is_available():
            self._compiled_encoder=None;self._compile_config=None;return
        torch._dynamo.config.cache_size_limit=max(torch._dynamo.config.cache_size_limit,32)
        cfg_key=(mode,bool(dynamic))
        if self._compiled_encoder is None or self._compile_config!=cfg_key:
            self._compiled_encoder=torch.compile(self._encode_tokens_and_value,mode=mode,dynamic=bool(dynamic))
            self._compile_config=cfg_key

    def _encode_tokens_and_value(self,cat_ids,cont_feats,valid_mask,compute_value=True):
        n=cat_ids.shape[1]//5
        cat_ids=cat_ids.long();cont_feats=cont_feats.float()
        own_cat=cat_ids[:,:n];own_cont=cont_feats[:,:n];own_valid=valid_mask[:,:n]
        tc=cat_ids[:,n:].reshape(-1,4,n,12)
        tf=cont_feats[:,n:].reshape(-1,4,n,CONT_DIM)
        tv=valid_mask[:,n:].reshape(-1,4,n)

        ctx=ctx_valid=None
        if self.variant=='team':
            # Actor-only public projection: no private economy, shop offers, rewards,
            # choices or command counters. Critic branch below is entirely independent.
            ac=tc.clone();af=tf.clone();av=tv & torch.cat((self.public_token_mask,torch.ones(n-121,dtype=torch.bool,device=tv.device)))
            ac[:,:,5,:]=0;ac[:,:,5,0]=5;ac[:,:,5,8]=tc[:,:,5,8]
            af[:,:,5,:]=0
            af[:,:,2,27]=0  # own cumulative leak statistic is not in public player summaries
            pooled,units=self.team_encoder(ac,af,av)
            mate=tf[:,:,1,3]>0.5
            mate_idx=mate.long().argmax(1)
            batch=torch.arange(len(tc),device=tc.device)
            spatial=units[batch,mate_idx,12:48]
            spatial_valid=av[batch,mate_idx,12:48]&mate.any(1)[:,None]&(tf[batch,mate_idx,1,10]>.5)[:,None]
            ctx=self.team_project(torch.cat((pooled,spatial),1))
            ctx_valid=torch.cat((torch.ones((len(tc),16),dtype=torch.bool,device=tc.device),spatial_valid),1)

        x=self._embed_own_tokens(own_cat,own_cont)
        pad_mask=~own_valid
        layers=self.encoder.layers
        mid=len(layers)//2
        for layer in layers[:mid]:
            x=layer(x,src_key_padding_mask=pad_mask)
        if ctx is not None and mid>0:
            mid_update,_=self.team_mid_attention(self.team_mid_norm(x),ctx,ctx,key_padding_mask=~ctx_valid,need_weights=False)
            x=x+self.team_mid_out(mid_update)
        for layer in layers[mid:]:
            x=layer(x,src_key_padding_mask=pad_mask)
        h=self.out_drop(self.out_norm(x))
        if ctx is not None:
            update,_=self.team_attention(self.team_norm(h),ctx,ctx,key_padding_mask=~ctx_valid,need_weights=False)
            h=h+self.team_out(update)

        personal_value=None
        team_value=None
        team_value_logits=None
        if compute_value:
            features=self.critic_features(h[:,VALUE_CLS_IDX],tc,tf,tv)
            if hasattr(self,'critic_personal'):
                personal_value=self.critic_personal(features).squeeze(-1).float()
            team_value_logits=self.critic_head(features).float()
            team_value=expected_value(team_value_logits,self.value_bins)
        return h,team_value,team_value_logits,personal_value

    def critic_features(self, own, tc, tf, tv):
        cp,_=self.critic_encoder(tc,tf,tv)
        own_v=self.critic_own_proj(own)
        team_v=self.critic_team_proj(cp)
        return torch.cat((own_v,team_v),dim=-1)

    def encode_tokens(self,cat_ids,cont_feats,valid_mask,*,compute_value=True):
        if cat_ids.shape[1]%5 or cat_ids.shape[1]<605:raise ValueError('Expected five inventory view blocks')
        n=cat_ids.shape[1]//5
        if self._compiled_encoder is not None and cat_ids.is_cuda and cat_ids.shape[0]>=2:
            if n==121:
                h,team_value,team_value_logits,personal_value=self._compiled_encoder(cat_ids,cont_feats,valid_mask,compute_value)
            elif n<=133:
                pad=133-n;b=cat_ids.shape[0]
                p_cat=nn.functional.pad(cat_ids.reshape(b,5,n,12),(0,0,0,pad)).reshape(b,5*133,12)
                p_cont=nn.functional.pad(cont_feats.reshape(b,5,n,CONT_DIM),(0,0,0,pad)).reshape(b,5*133,CONT_DIM)
                p_valid=nn.functional.pad(valid_mask.reshape(b,5,n),(0,pad),value=False).reshape(b,5*133)
                h,team_value,team_value_logits,personal_value=self._compiled_encoder(p_cat,p_cont,p_valid,compute_value)
                h=h[:,:n]
            else:
                h,team_value,team_value_logits,personal_value=self._encode_tokens_and_value(cat_ids,cont_feats,valid_mask,compute_value)
        else:
            h,team_value,team_value_logits,personal_value=self._encode_tokens_and_value(cat_ids,cont_feats,valid_mask,compute_value)
        self._personal_value=personal_value
        self._team_value=team_value
        self._team_value_logits=team_value_logits
        return h

    def predict_values(self,g_val):
        if self._team_value is None:raise RuntimeError('Critic must be evaluated with current team state')
        if self._personal_value is not None:
            return self._team_value + self._personal_value
        return self._team_value

    def predict_personal_values(self):
        if self._personal_value is None:raise RuntimeError('Personal critic was not evaluated')
        return self._personal_value

    def predict_value_logits(self):
        if self._team_value_logits is None:raise RuntimeError('Critic logits require compute_value=True')
        return self._team_value_logits

    def predict_aux(self,g_val):
        return self.aux_head(g_val).float()

    def configure_trainable(self,stage):
        changed=False
        for name,p in self.named_parameters():
            critic=name.startswith(('critic_encoder.','critic_own_proj.','critic_team_proj.','critic_head.','critic_personal.'))
            adapter=name.startswith(('team_encoder.','team_project.','team_attention.','team_out.','team_norm.','team_mid_'))
            legacy_value=name.startswith('value_head.')
            want=not legacy_value and (not adapter or self.variant=='team') and (critic or (stage!='critic' and adapter) or stage=='full')
            if p.requires_grad!=want:
                p.requires_grad_(want);changed=True
        if changed and self._compiled_encoder is not None and self._compile_config is not None:
            torch._dynamo.reset()
            mode,dynamic=self._compile_config
            self._compiled_encoder=torch.compile(self._encode_tokens_and_value,mode=mode,dynamic=dynamic)


def load_team_checkpoint(path,catalog,variant='team',device='cuda'):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    cfg=PolicyConfig.from_dict(payload['config'])
    cfg=replace(cfg,dropout=0.)
    if 'coop' in payload:variant=payload['coop']['variant']
    model=CoopPolicy(catalog,cfg,variant)
    incompatible=model.load_state_dict(payload['state_dict'],strict=False)
    if incompatible.unexpected_keys:raise RuntimeError(incompatible.unexpected_keys)
    if 'coop' in payload and incompatible.missing_keys:raise RuntimeError(incompatible.missing_keys)
    if any(not n.startswith(('team_','critic_')) for n in incompatible.missing_keys):
        raise RuntimeError(incompatible.missing_keys)
    if 'coop' not in payload:
        model.team_encoder.seed_from_actor(model)
    return model.to(device),payload.get('extra',{})
