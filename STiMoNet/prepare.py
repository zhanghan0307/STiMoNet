"""Optional preprocessing from raw expression and biological priors.
Requires R/GSVA and rpy2. Histological similarity is prepared separately.
"""
import argparse
from pathlib import Path
import tempfile
import pandas as pd
from .io import read_indexed, numeric


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expression',required=True)
    p.add_argument('--lr',required=True)
    p.add_argument('--tf',required=True)
    p.add_argument('--pathways',required=True)
    p.add_argument('--species',choices=['human','mouse'],required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    expr=read_indexed(a.expression); numeric(expr,'expression')
    tf=read_indexed(a.tf); numeric(tf,'TF matrix')
    tf=tf.reindex(columns=expr.columns,fill_value=0)
    from .perform_random import perform
    # Isolate legacy cache writes so that previous samples cannot contaminate this run.
    with tempfile.TemporaryDirectory(prefix='stimonet-rwr-') as d:
        ep=Path(d)/'expression.csv'; tp=Path(d)/'tf.csv'
        expr.to_csv(ep); tf.to_csv(tp)
        features=perform(str(Path(a.lr).resolve()),str(ep),str(tp),str(Path(a.pathways).resolve()),a.species,arf=.6)
        features.index=expr.index
        numeric(features,'RWR output')
        out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); features.to_csv(out)
        print(f'RWR features: {out}')

if __name__=='__main__': main()
