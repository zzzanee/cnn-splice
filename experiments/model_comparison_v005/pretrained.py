"""Optional stock SpliceBERT acquisition/adapter; never runs remote model code."""
import json
import os
from pathlib import Path
import sys

import torch
from models import FrozenSpliceBERT
from train_cnn import file_sha256


def load_pretrained(length=320):
    """Load published 510nt BERT and verify the complete unshifted base mapping."""
    root = Path(os.environ.get('CNN_SPLICE_EXPERIMENT_ROOT', 'results/model_comparison_v005'))
    sys.path.insert(0,str((root/'.optional').resolve()))
    from transformers import BertModel, BertTokenizer
    source = root/'pretrained/models/SpliceBERT.510nt'
    expected={'pytorch_model.bin':'b3a48c768a029dc6291cde8085c0bc02d40a6d03007b0535e6788573e2ea7808',
              'config.json':'0e0daa1f987decd945cd76bc43a3ee4686e3715c470cb08fd2bf2f5c5296b4d8',
              'vocab.txt':'ba67bacb61d3de7d57e11e04ba59020a2cc67dbedbd9ae65715117b9fd4f30bc',
              'tokenizer_config.json':'327f753eb82710c9df7fd5ed9d98ee541e6360843d062079f338c633b399289e',
              'special_tokens_map.json':'303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3',
              'tokenizer.json':'0c18f86f10b70b48476e8a5473a815d79b674aa7574028c1744db8ebafbaf204'}
    if (file_sha256(root/'splicebert_models.tar.gz')!='2d07fb041c3784a538559c368805ae84ca3daeb888772aa3bbe82f48dd576662' or
        any(file_sha256(source/name)!=value for name,value in expected.items())):
        raise ValueError('Published checkpoint/tokenizer checksum mismatch')
    tokenizer = BertTokenizer.from_pretrained(source, local_files_only=True)
    if length not in (320,510): raise ValueError('Supported experiment lengths:320,510')
    sequence = ('ACGT'*(length//4+1))[:length]
    ids = tokenizer.encode(' '.join(sequence),add_special_tokens=True,truncation=False)
    base_ids = tokenizer.convert_tokens_to_ids(list('ACGT'))
    assert len(ids) == length+2 and ids[length//2+1] == base_ids[(length//2)%4]
    assert ids == [tokenizer.cls_token_id]+[base_ids[i%4] for i in range(length)]+[tokenizer.sep_token_id]
    # Explicit stock class avoids AutoModel remote-code resolution entirely.
    backbone = BertModel.from_pretrained(source,local_files_only=True,add_pooling_layer=False,
                                         attn_implementation='sdpa')
    backbone.config.output_hidden_states=False
    model = FrozenSpliceBERT(backbone,base_ids,tokenizer.cls_token_id,tokenizer.sep_token_id)
    identity = {'checkpoint_source':'https://zenodo.org/records/7995778/files/models.tar.gz',
                'immutable_record':'10.5281/zenodo.7995778','archive_md5':'a51911d7d59fa6f0b07db4abaa820d84',
                'archive_sha256':file_sha256(root/'splicebert_models.tar.gz'),
                'checkpoint':'SpliceBERT.510nt','license':'CC-BY-4.0 (Zenodo record metadata)',
                'training_exposure':'Published: vertebrate primary mRNA fragments, 72 species; exact identities not audited; C. elegans exposure unknown, not asserted absent.',
                'input_bases':length,'special_tokens':f'CLS + {length} one-base tokens + SEP; no padding or truncation',
                'anchor_base_zero':length//2,'anchor_token_zero':length//2+1,'base_ids_ACGT':base_ids,
                'tokenizer_revision':'same immutable archive; file hashes below',
                'remote_code':False,'backbone_frozen':True,'attention':'stock SDPA',
                'length_warning':None if length==510 else 'Upstream archive warns 510nt pretrained model may not work on non-510 lengths without fine-tuning. Architecture accepts322 tokens; no shifting/truncation.',
                'files':{p.name:file_sha256(p) for p in source.iterdir() if p.is_file()}}
    return model,identity
