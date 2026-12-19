"""Experiment-only residual variants; legacy production contracts stay unchanged."""
from pathlib import Path
import sys
import torch
from torch import nn

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'scripts'))
from train_cnn import file_sha256


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(channels,channels,3,padding=dilation,dilation=dilation),nn.ReLU(),
                                  nn.Conv1d(channels,channels,3,padding=dilation,dilation=dilation))

    def forward(self,x):
        return torch.relu(x+self.layers(x))


class Backbone(nn.Module):
    def __init__(self,length=320,channels=32,dilations=(1,2,4,8,16,32),head='anchor+mean'):
        super().__init__()
        if length not in (320,640,1280) or channels not in (32,48,64,96) or head not in ('anchor','anchor+mean'):
            raise ValueError('Unsupported experimental backbone')
        self.features=nn.Sequential(nn.Conv1d(4,channels,7,padding=3),nn.ReLU(),*[Block(channels,d) for d in dilations])
        self.head=nn.Sequential(nn.Linear(channels*(2 if head=='anchor+mean' else 1),64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
        self.anchor=length//2
        self.use_mean=head=='anchor+mean'

    def forward(self,x):
        x=self.features(x)
        anchor=x[:,:,self.anchor]
        return self.head(torch.cat((anchor,x.mean(2)),1) if self.use_mean else anchor)


def receptive_field(model):
    return 1+sum((m.kernel_size[0]-1)*m.dilation[0] for m in model.features.modules() if isinstance(m,nn.Conv1d))


def load(path,device='cpu'):
    import json
    path=Path(path)
    info=json.loads((path/'metadata.json').read_text())
    if info.get('stage')!='standard_residual_v007' or info.get('length') not in (320,640,1280) or info.get('labels')!=['none','donor','acceptor']:
        raise ValueError('Invalid v007 artifact contract')
    if file_sha256(path/'model.ts')!=info['model_sha256']:
        raise ValueError('Artifact hash mismatch')
    model=torch.jit.load(str(path/'model.ts'),map_location=device).eval()
    with torch.inference_mode():
        output=model(torch.zeros(1,4,info['length'],device=device))
    if output.shape!=(1,3) or not torch.isfinite(output).all():
        raise ValueError('Artifact shape or finite check failed')
    return model,info
