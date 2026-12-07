"""Extract histological similarity from registered coordinates using the original ResNet50 helpers."""
import argparse
from pathlib import Path
import tempfile
import pandas as pd
from .io import read_indexed, numeric


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coordinates',required=True,help='Indexed CSV/TSV with x,y in image pixel coordinates')
    p.add_argument('--image',required=True)
    p.add_argument('--platform',choices=['10X','HDST'],required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args(); coords=read_indexed(a.coordinates); xy=numeric(coords[['x','y']],'coordinates')
    # Original HDST uses upper-left 64-pixel crops; original 10X uses centered 50-pixel crops.
    # Coordinate convention: x is horizontal image column; y is vertical image row.
    from .image_feature_extract import compute_HDST_image_similarity, compute_10X_image_similarity
    import json, os
    with tempfile.TemporaryDirectory(prefix='stimonet-image-') as d:
        d=Path(d); patches=d/'patch'; patches.mkdir(); cp=d/'coordinates.csv'
        if a.platform=='HDST':
            pd.DataFrame(xy,index=coords.index,columns=['x','y']).to_csv(cp)
            rho,_=compute_HDST_image_similarity(a.image,(64,64),str(patches)+os.sep,str(cp))
        else:
            pd.DataFrame({'barcode':coords.index,'in_tissue':1,'row':0,'col':0,'imagerow':xy[:,1],'imagecol':xy[:,0]}).to_csv(cp,index=False)
            scale=d/'scale.json'; scale.write_text(json.dumps({'tissue_hires_scalef':1,'tissue_lowres_scalef':1}))
            rho,_=compute_10X_image_similarity(a.image,str(patches)+os.sep,str(cp),str(scale))
        numeric(pd.DataFrame(rho),'image similarity'); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rho,index=coords.index,columns=coords.index).to_csv(out)
        print(f'Image similarity: {out}')

if __name__=='__main__': main()
