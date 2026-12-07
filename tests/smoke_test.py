"""Synthetic CPU test; not a reproduction of paper results."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stimonet.train import run, split_edges
from stimonet.improved_models import GCNConv


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    layer=GCNConv(3,4); x=torch.arange(12,dtype=torch.float32).reshape(4,3)
    e=torch.arange(4).repeat(2,1); f=torch.cat([e,torch.tensor([[0,1],[1,0]])],dim=1)
    assert not torch.allclose(layer(x,e),layer(x,f)), 'Graph layer must respond to adjacency'
    a=np.zeros((30,30)); i=np.arange(30); a[i,(i+1)%30]=1
    tr,mask,vp,vn,tp,tn=split_edges(a,42)
    for held in (vp,tp,vn,tn):
        assert not mask[held[:,0],held[:,1]].any()
        assert not tr[held[:,0],held[:,1]].any()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); rng=np.random.default_rng(42); ids=[f'spot{i:02d}' for i in range(30)]
        pd.DataFrame(rng.random((30,8)),index=ids).to_csv(p/'rwr.csv')
        pd.DataFrame(rng.random((30,2))*20,index=ids,columns=['x','y']).to_csv(p/'coordinates.csv')
        q=rng.normal(size=(30,5)); sim=np.corrcoef(q)
        pd.DataFrame(sim,index=ids,columns=ids).to_csv(p/'image.csv')
        cfg=dict(rwr_features=str(p/'rwr.csv'),coordinates=str(p/'coordinates.csv'),image_similarity=str(p/'image.csv'),output_dir=str(p/'results'),epochs=2,hidden_dim=16,latent_dim=8,attention_heads=4,ica_components=5,feature_k=4,image_k=4,spatial_k=3,device='cpu',mode='audited')
        run(cfg)
        scores=pd.read_csv(p/'results'/'adj_reconstructed_prob_lr0.0001.csv',index_col=0)
        assert list(scores.index)==ids and list(scores.columns)==ids
        assert np.allclose(scores,scores.T) and np.allclose(np.diag(scores),0)
        assert (p/'results'/'best_model.pt').exists()
    print('PASS: graph sensitivity, holdout masking, synthetic CPU training, indexed symmetric output')

if __name__=='__main__': main()
