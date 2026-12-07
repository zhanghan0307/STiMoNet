"""Train from aligned RWR features and optional precomputed graph matrices."""
import argparse
from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import FastICA
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cdist
from .io import read_json, read_indexed, numeric, aligned_square, coordinates
from .improved_models import ImprovedSpatialSTiMoNet, GCNConv
from .enhanced_utils import enhanced_evaluate_auc_ap
from .utils import normalize_adj
from .param import select_optimal_threshold


def topk(a, k, largest=True, self_edges=True):
    a = a.copy()
    n = len(a)
    if not 1 <= k < n:
        raise ValueError('Graph k must be in [1, number of spots - 1]')
    if not self_edges:
        np.fill_diagonal(a, -np.inf if largest else np.inf)
    order = np.argsort(a, axis=1)
    idx = order[:, -k:] if largest else order[:, :k]
    out = np.zeros((n,n), dtype=np.float32)
    out[np.arange(n)[:,None],idx] = 1
    return out


def split_edges(a, seed):
    """Disjoint undirected train/validation/test positives and negatives."""
    rng = np.random.default_rng(seed)
    u,v = np.triu_indices(len(a),1)
    edges = np.column_stack((u,v))
    pos = edges[(a[u,v] != 0) | (a[v,u] != 0)]
    neg = edges[(a[u,v] == 0) & (a[v,u] == 0)]
    rng.shuffle(pos); rng.shuffle(neg)
    nv, nt = max(1,int(.05*len(pos))), max(1,int(.10*len(pos)))
    if len(pos) <= nv+nt or len(neg)<nv+nt:
        raise ValueError('Not enough positive/negative edges for disjoint evaluation')
    vp,tp,tr = pos[:nv],pos[nv:nv+nt],pos[nv+nt:]
    vn,tn = neg[:nv],neg[nv:nv+nt]
    train = np.zeros_like(a,dtype=np.float32)
    train[tr[:,0],tr[:,1]]=train[tr[:,1],tr[:,0]]=1
    mask=np.ones_like(train,dtype=bool)
    np.fill_diagonal(mask,False)
    for edgeset in (vp,tp,vn,tn):
        mask[edgeset[:,0],edgeset[:,1]]=mask[edgeset[:,1],edgeset[:,0]]=False
    return train,mask,vp,vn,tp,tn


def run(cfg):
    seed=int(cfg.get('seed',42)); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device=torch.device(cfg.get('device','cpu'))
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output=Path(cfg['output_dir']); output.mkdir(parents=True,exist_ok=True)
    xdf=read_indexed(cfg['rwr_features']); ids=xdf.index
    positional=bool(cfg.get('allow_positional_cache',False))
    # The RWR feature file must already carry real spot identifiers.
    x_np=numeric(xdf,'RWR features'); xy=coordinates(cfg['coordinates'],ids)
    n=len(ids); k=int(cfg.get('feature_k',10)); image_k=int(cfg.get('image_k',10)); spa_k=int(cfg.get('spatial_k',3))
    if cfg.get('feature_graph'):
        feat=aligned_square(cfg['feature_graph'],ids,positional)
    else:
        dim=min(int(cfg.get('ica_components',128)),n,x_np.shape[1])
        z=FastICA(n_components=dim,random_state=seed).fit_transform(x_np)
        feat=topk(cosine_similarity(z),k)
    img=topk(aligned_square(cfg['image_similarity'],ids,positional),image_k)
    spa=aligned_square(cfg['spatial_graph'],ids,positional) if cfg.get('spatial_graph') else topk(cdist(xy,xy),spa_k,False,False)
    mode=cfg.get('mode','audited')
    if mode not in ('audited','legacy'):
        raise ValueError('mode must be audited or legacy')
    if mode=='legacy':
        # Historical evaluation semantics; intentionally not a valid held-out benchmark.
        from scipy.sparse import csr_matrix
        from .preprocessing import mask_test_edges
        tr,_,vp,vn,tp,tn=mask_test_edges(csr_matrix(spa)); train=spa; mask=None
        print('WARNING: legacy mode ignores graph edges in the encoder and uses full adjacency in training. Not valid as held-out evaluation.')
    else:
        train,mask,vp,vn,tp,tn=split_edges(spa,seed)
    if not len(vp) or not len(tp):
        raise ValueError('Empty validation/test edge set')
    x=torch.tensor(x_np,device=device); coords=torch.tensor(xy,device=device)
    raw=[torch.tensor(a,dtype=torch.float32,device=device) for a in (train,feat,img)]
    graphs=[normalize_adj(a) for a in raw]
    mask_t=None if mask is None else torch.tensor(mask,device=device)
    model=ImprovedSpatialSTiMoNet(x.shape[1],int(cfg.get('hidden_dim',1024)),int(cfg.get('latent_dim',512)),float(cfg.get('dropout',0.0)),int(cfg.get('attention_heads',4))).to(device)
    for module in model.modules():
        if isinstance(module,GCNConv): module.legacy_linear=(mode=='legacy')
    lr=float(cfg.get('learning_rate',.0001))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5,betas=(.9,.999))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=101,T_mult=2,eta_min=1e-6)
    best=-float('inf'); state=None; history=[]; wait=0
    import copy
    for epoch in range(int(cfg.get('epochs',100))):
        model.train(); opt.zero_grad(); out=model(x,*graphs,training=True)
        target=graphs if mode=='legacy' else raw
        loss=model.compute_losses(out,x,target,epoch=epoch,spatial_coords=coords,graph_mask=mask_t)
        if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scheduler.step(); opt.step()
        model.eval()
        with torch.no_grad():
            out=model(x,*graphs,training=False)
            auc,ap,auprc=enhanced_evaluate_auc_ap(out['embedding'],vp,vn)
        history.append(dict(epoch=epoch+1,loss=float(loss.detach().cpu()),val_auc=auc,val_ap=ap,val_auprc=auprc))
        print(f'Epoch {epoch+1}: loss={history[-1]["loss"]:.5f} val_auc={auc:.4f}')
        if auc>best: best=auc; state=copy.deepcopy(model.state_dict()); wait=0
        else: wait+=1
        if wait>=int(cfg.get('patience',50)): break
    if state is None: raise ValueError('No training epochs completed')
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        out=model(x,*graphs,training=False)
        test_auc,test_ap,test_auprc=enhanced_evaluate_auc_ap(out['embedding'],tp,tn)
        # Validation threshold in audited mode; historical test threshold in legacy mode.
        a,b=(tp,tn) if mode=='legacy' else (vp,vn)
        prob,binary,_,_,_,acc,threshold=select_optimal_threshold(a,b).select(out['embedding'])
        pd.DataFrame(prob,index=ids,columns=ids).to_csv(output/f'adj_reconstructed_prob_lr{lr}.csv')
        pd.DataFrame(binary,index=ids,columns=ids).to_csv(output/f'adj_reconstructed_lr{lr}.csv')
        pd.DataFrame(out['embedding'].cpu().numpy(),index=ids).to_csv(output/'final_cell_embeddings.csv')
        for name,value in out['view_embeddings'].items():
            pd.DataFrame(value.cpu().numpy(),index=ids).to_csv(output/f'{name}_embedding.csv')
    torch.save(model.state_dict(),output/'best_model.pt')
    pd.DataFrame(history).to_csv(output/'val_metrics_summary.csv',index=False)
    pd.DataFrame([dict(mode=mode,best_val_auc=best,test_auc=test_auc,test_ap=test_ap,test_auprc=test_auprc,threshold=threshold,threshold_accuracy=acc,threshold_selection='test' if mode=='legacy' else 'validation')]).to_csv(output/'training_summary.csv',index=False)
    (output/'run_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    np.savez(output/'edge_split.npz',val_pos=vp,val_neg=vn,test_pos=tp,test_neg=tn)
    print(f'Results: {output}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,help='JSON config; paths relative to working directory or absolute')
    args=parser.parse_args(); run(read_json(args.config))

if __name__=='__main__': main()
