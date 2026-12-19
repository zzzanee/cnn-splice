"""Anchor-only context on the retained residual; no production contract changes."""
from pathlib import Path
import sys
import json
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'standard_residual_v007'))
from backbone import Backbone, receptive_field
from train_cnn import file_sha256


class Context(nn.Module):
    __constants__ = ['use_attention','use_pool','anchor','left','right']

    def __init__(self,length=320,channels=32,dilations=(1,2,4,8,16,32),head='anchor+mean',context='none'):
        super().__init__()
        if (length,channels,head)!=(320,32,'anchor+mean') or context not in ('none','attention','pool'):
            raise ValueError('Unsupported v008 configuration')
        baseline=Backbone(length,channels,dilations,head)
        self.features,self.head=baseline.features,baseline.head
        self.context=context;self.use_attention=context=='attention';self.use_pool=context=='pool'
        self.anchor=160;self.left=96;self.right=225
        if context=='attention':
            self.relative=nn.Parameter(torch.empty(129,32));nn.init.normal_(self.relative,std=.02)
            self.q,self.k,self.v,self.out=[nn.Linear(32,32) for _ in range(4)]
        elif context=='pool':
            self.out=nn.Linear(32,32)

    def forward(self,x):
        features=self.features(x);anchor=features[:,:,self.anchor]
        if self.use_attention:
            local=features[:,:,self.left:self.right].transpose(1,2)
            q=self.q(anchor).reshape(-1,4,1,8)
            k=self.k(local+self.relative).reshape(-1,129,4,8).transpose(1,2)
            v=self.v(local).reshape(-1,129,4,8).transpose(1,2)
            weights=(q@k.transpose(-1,-2)/(8**.5)).softmax(-1)
            anchor=anchor+self.out((weights@v).reshape(-1,32))
        elif self.use_pool:
            anchor=anchor+self.out(features[:,:,self.left:self.right].mean(2))
        return self.head(torch.cat((anchor,features.mean(2)),1))


def load(path,device='cpu'):
    path=Path(path);info=json.loads((path/'metadata.json').read_text())
    if info.get('stage') not in ('standard_residual_v007','standard_context_v008') or info.get('length')!=320 or info.get('labels')!=['none','donor','acceptor']:
        raise ValueError('Invalid context artifact contract')
    if file_sha256(path/'model.ts')!=info['model_sha256'] or file_sha256(path/'weights.pt')!=info['weights_sha256']:
        raise ValueError('Artifact hash mismatch')
    model=torch.jit.load(str(path/'model.ts'),map_location=device).eval()
    with torch.inference_mode():out=model(torch.zeros(1,4,320,device=device))
    if out.shape!=(1,3) or not torch.isfinite(out).all():raise ValueError('Invalid artifact output')
    return model,info
