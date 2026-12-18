"""Experimental architectures; no changes to the schema-1 production loader."""
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from train_cnn import ResidualCNN, file_sha256


class LocalAttention(nn.Module):
    """Update only the anchor with four-head signed-offset local attention."""

    def __init__(self, length=320):
        super().__init__()
        baseline = ResidualCNN(length)
        self.features, self.head = baseline.features, baseline.head
        self.anchor = length // 2
        self.left, self.right = max(0, self.anchor - 64), min(length, self.anchor + 65)
        self.relative = nn.Parameter(torch.empty(self.right - self.left, 32))
        nn.init.normal_(self.relative, std=.02)
        self.q, self.k, self.v, self.out = [nn.Linear(32, 32) for _ in range(4)]

    def forward(self, x):
        features = self.features(x)
        anchor = features[:, :, self.anchor]
        local = features[:, :, self.left:self.right].transpose(1, 2)
        q = self.q(anchor).reshape(-1, 4, 1, 8)
        k = self.k(local + self.relative).reshape(-1, self.right-self.left, 4, 8).transpose(1, 2)
        v = self.v(local).reshape(-1, self.right-self.left, 4, 8).transpose(1, 2)
        weights = (q @ k.transpose(-1, -2) / (8 ** .5)).softmax(-1)
        update = self.out((weights @ v).reshape(-1, 32))
        return self.head(torch.cat((anchor + update, features.mean(2)), 1))


class DNATransformer(nn.Module):
    """Two-layer base-token Transformer with anchor-relative learned positions."""

    def __init__(self, length=320):
        super().__init__()
        self.anchor = length // 2
        self.embedding = nn.Embedding(4, 64)
        self.position = nn.Parameter(torch.empty(length, 64))
        nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(64, 4, 128, .1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 3))

    def forward(self, x):
        # Input remains explicitly experimental one-hot; one token per original base.
        x = self.encoder(self.embedding(x.argmax(1)) + self.position)
        return self.head(torch.cat((x[:, self.anchor], x.mean(1)), 1))


class DenseResidual(nn.Module):
    """Pointwise residual model, RF259 and symmetric halo129; no mean readout."""

    def __init__(self):
        super().__init__()
        self.features = ResidualCNN(320).features
        self.head = nn.Conv1d(32, 3, 1)

    def forward(self, x):
        return self.head(self.features(x))


def double_conv(inputs, outputs):
    """Return two same-padded kernel-three convolutions with ReLU activations."""
    return nn.Sequential(nn.Conv1d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv1d(outputs, outputs, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """Grid-four U-Net; right-pad to grid, crop back without shifting bases."""

    def __init__(self):
        super().__init__()
        self.enc0 = double_conv(4, 32)
        self.enc1 = double_conv(32, 64)
        self.bottom = double_conv(64, 128)
        self.dec1 = double_conv(192, 64)
        self.dec0 = double_conv(96, 32)
        self.head = nn.Conv1d(32, 3, 1)

    def forward(self, x):
        length = x.shape[-1]
        x = F.pad(x, (0, (4 - length % 4) % 4))
        a = self.enc0(x)
        b = self.enc1(F.max_pool1d(a, 2))
        c = self.bottom(F.max_pool1d(b, 2))
        d = self.dec1(torch.cat((F.interpolate(c, scale_factor=2., mode='nearest'), b), 1))
        e = self.dec0(torch.cat((F.interpolate(d, scale_factor=2., mode='nearest'), a), 1))
        return self.head(e)[:, :, :length]


def unet_dependency(index):
    """Derive inclusive input dependency bounds through the deepest U-Net path."""
    # Reverse final double conv, upsample, decoder double conv, upsample,
    # bottom double conv, pool, encoder double conv, pool, first double conv.
    lo, hi = index - 2, index + 2
    lo, hi = lo // 2, hi // 2
    lo, hi = lo - 2, hi + 2
    lo, hi = lo // 2, hi // 2
    lo, hi = lo - 2, hi + 2
    lo, hi = 2 * lo, 2 * hi + 1
    lo, hi = lo - 2, hi + 2
    lo, hi = 2 * lo, 2 * hi + 1
    return lo - 2, hi + 2


class FrozenSpliceBERT(nn.Module):
    """Stock pretrained BERT with frozen backbone and anchor/mean trained head."""

    def __init__(self, backbone, base_ids, cls_id, sep_id):
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.register_buffer('base_ids', torch.tensor(base_ids))
        self.cls_id, self.sep_id = cls_id, sep_id
        self.head = nn.Sequential(nn.Linear(backbone.config.hidden_size * 2, 64), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(64, 3))

    def representations(self, x):
        ids = self.base_ids[x.argmax(1)]
        ids = torch.cat((torch.full_like(ids[:, :1], self.cls_id), ids,
                         torch.full_like(ids[:, :1], self.sep_id)), 1)
        self.backbone.eval()
        # Explicit like-created masks avoid CPU device constants in traced BERT defaults.
        h = self.backbone(input_ids=ids, attention_mask=torch.ones_like(ids),
                          token_type_ids=torch.zeros_like(ids), return_dict=False)[0][:, 1:-1]
        return torch.cat((h[:, x.shape[-1] // 2], h.mean(1)), 1)

    def forward(self, x):
        return self.head(self.representations(x))


def make_model(name):
    """Construct one fixed experiment preset, excluding optional pretrained weights."""
    return {'residual': lambda: ResidualCNN(320), 'attention': LocalAttention,
            'transformer': DNATransformer, 'dense_residual': DenseResidual, 'unet': UNet}[name]()


def save_artifact(model, path, name, config):
    """Export a hash-bound versioned experimental contract and portable weights."""
    path = Path(path)
    path.mkdir(exist_ok=False, parents=True)
    model = model.cpu().eval()
    torch.save(model.state_dict(), path / 'weights.pt')
    length = config.get('input_bases',320)
    if name == 'splicebert':
        exported = torch.jit.trace(model, torch.zeros(1, 4, length).scatter_(1, torch.zeros(1, 1, length, dtype=torch.long), 1), check_trace=False)
    else:
        exported = torch.jit.script(model)
    exported.save(str(path / 'model.ts'))
    info = dict(contract='cnn-splice-experimental-v1', name=name, labels=['none', 'donor', 'acceptor'],
                input='float32[N,4,L] ACGT one-hot', output='logits[N,3,L]' if name in ('unet', 'dense_residual') else 'logits[N,3]',
                length=None if name in ('unet', 'dense_residual') else length,
                grid=4 if name == 'unet' else 1, halo=129 if name == 'dense_residual' else (max(max(i-unet_dependency(i)[0], unet_dependency(i)[1]-i) for i in range(4)) if name == 'unet' else None),
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                model_sha256=file_sha256(path / 'model.ts'), weights_sha256=file_sha256(path / 'weights.pt'), config=config)
    (path / 'metadata.json').write_text(json.dumps(info, indent=2)+'\n')
    return info


def load_artifact(path, device='cpu'):
    """Validate experimental metadata/hash/shape without weakening legacy loading."""
    path = Path(path)
    info = json.loads((path / 'metadata.json').read_text())
    dense = info.get('name') in ('dense_residual', 'unet')
    if (info.get('contract') != 'cnn-splice-experimental-v1' or
        info.get('name') not in ('residual', 'attention', 'transformer', 'splicebert', 'dense_residual', 'unet') or
        info.get('labels') != ['none', 'donor', 'acceptor'] or
        info.get('input') != 'float32[N,4,L] ACGT one-hot' or
        info.get('output') != ('logits[N,3,L]' if dense else 'logits[N,3]') or
        (info.get('length') not in (320,510) if info.get('name') == 'splicebert' else info.get('length') != (None if dense else 320)) or
        info.get('grid') != (4 if info.get('name') == 'unet' else 1) or
        info.get('halo') != (129 if info.get('name') == 'dense_residual' else 23 if info.get('name') == 'unet' else None)):
        raise ValueError('Unknown experimental model contract')
    if file_sha256(path / 'model.ts') != info['model_sha256']:
        raise ValueError('Experimental artifact hash mismatch')
    model = torch.jit.load(str(path / 'model.ts'), map_location=device).eval()
    with torch.inference_mode():
        length = info['length'] or 1344
        x = torch.zeros(1, 4, length, device=device)
        x[:, 0] = 1
        output = model(x)
        expected = (1, 3) if info['length'] else (1, 3, length)
        if tuple(output.shape) != expected or not torch.isfinite(output).all():
            raise ValueError('Experimental artifact output contract mismatch')
    return model, info
