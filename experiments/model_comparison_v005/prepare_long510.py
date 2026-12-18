"""Additional user-authorized real-context510 cohort, preserving original anchors."""
import json
from pathlib import Path

import pandas as pd

from prepare import ROOT,load_genome
from scan_cnn import anchored_window
from train_cnn import file_sha256


def main():
    """Freeze actual longer contexts and explicitly list unsupported examples."""
    out=ROOT/'data_long510'; out.mkdir(exist_ok=False)
    genome=load_genome(); result={}; rejected=[]
    for split in ('train','validation'):
        frame=pd.read_csv(ROOT/f'data/anchored_{split}.csv')
        windows=[]
        for row in frame.itertuples():
            window=anchored_window(genome[row.chrom],int(row.position),row.strand,255)
            if window is None or any(c not in 'ACGT' for c in window):
                rejected.append(dict(split=split,source_row=int(row.source_row),chrom=row.chrom,strand=row.strand,position=int(row.position),reason='sequence_end' if window is None else 'ambiguity'))
                windows.append(None)
            else:
                assert window[95:415]==row.sequence
                windows.append(window)
        frame['sequence']=windows
        frame=frame.dropna(subset=['sequence'])
        frame.to_csv(out/f'anchored_{split}.csv',index=False)
        result[split]={'examples':len(frame),'labels':frame.label.value_counts().to_dict()}
    # Longer windows cannot create an exact match absent from their central320
    # contexts; existing central320 cross-split/conflicting-label guards persist.
    manifest={'input_bases':510,'anchor_base_zero':255,'anchor_token_zero':256,
              'special_tokens':2,'real_context':True,'original_manifest_sha256':file_sha256(ROOT/'data/manifest.json'),
              'counts':result,'unsupported_examples':rejected,'central320_equality_verified':True,
              'source_fasta_sha256':file_sha256('data/c_elegans/genome.fna'),
              'files':{str(p):file_sha256(p) for p in out.glob('*.csv')}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':
    main()
