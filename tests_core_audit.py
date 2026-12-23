"""Regression tests for preprocessing, training, feature extraction and clustering."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
import pytest
import torch
import tifffile
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from preprocessing.consolidator import consolidate, target_channels
from inference.kmeans import clustering
from inference.canvas_base import Canvas
from model.engine_pretrain import train_one_epoch
from model.data.metadata import load_channel_indices
from preprocessing.io import ltme_qptiff_to_zarr

@pytest.mark.parametrize('kind',['Glioma','BrM'])
def test_channel_conversion_preserves_cd8_and_cd20(kind):
    x=np.arange(21,dtype=np.float32)[:,None,None]*np.ones((21,4,5))
    y=consolidate(x,kind)
    np.testing.assert_array_equal(y[target_channels.index('CD8a')],x[10])
    np.testing.assert_array_equal(y[target_channels.index('CD20')],x[5])
    assert np.count_nonzero(y[21:])==0 if kind=='Glioma' else np.count_nonzero(y[17])==0

@pytest.mark.parametrize('rows',['CD20,0.9\nCD8,1\n','CD20,0\nCD20,1\n','CD20,0\nCD8,0\n','CD20,-1\nCD8,1\n','CD20,nan\nCD8,1\n'])
def test_ambiguous_channel_maps_fail(tmp_path,rows):
    p=tmp_path/'channels.csv';p.write_text('marker,channel\n'+rows)
    with pytest.raises(ValueError):load_channel_indices(p,['CD20','CD8'])

def test_cluster_save_path(tmp_path):
    x=np.array([[0,0],[0,.1],[5,5],[5,5.1]])
    np.save(tmp_path/'x.npy',x);p=tmp_path/'nested/labels_2.npy'
    clustering(tmp_path/'x.npy',2,p)
    labels=np.load(p);assert labels[0]==labels[1] and labels[2]==labels[3] and labels[0]!=labels[2]
    assert p.with_suffix('.json').exists()

@pytest.mark.parametrize('extension',['tif','tiff'])
def test_tiff_output_stem(tmp_path,extension):
    p=tmp_path/f'slide.{extension}';x=np.arange(2*5*7,dtype=np.uint16).reshape(2,5,7)
    tifffile.imwrite(p,x,photometric='minisblack')
    z=ltme_qptiff_to_zarr(p,tmp_path/'out')
    assert (tmp_path/'out/slide/data.zarr').exists();np.testing.assert_array_equal(z[:],x)

class Tiny(torch.nn.Module):
    def __init__(self):super().__init__();self.w=torch.nn.Parameter(torch.tensor(1.))
    def forward(self,x,mask_ratio):return (self.w*x).square().mean(),None,None

@pytest.mark.parametrize('count,accum',[(2,1),(2,2),(3,2),(5,3)])
def test_accumulation_equals_full_batch(monkeypatch,count,accum):
    import model.util.lr_sched as sched
    monkeypatch.setattr(sched,'adjust_learning_rate',lambda *a:None)
    data=[(torch.tensor([float(i)]),0) for i in range(1,count+1)]
    a=Tiny();opt=torch.optim.SGD(a.parameters(),lr=.1)
    def scaler(loss,opt,parameters,update_grad):
        loss.backward()
        if update_grad:opt.step()
    train_one_epoch(a,data,opt,torch.device('cpu'),0,scaler,args=SimpleNamespace(accum_iter=accum,mask_ratio=.75))
    b=Tiny();ref=torch.optim.SGD(b.parameters(),lr=.1)
    for i in range(0,count,accum):
        ref.zero_grad();b(torch.cat([x for x,_ in data[i:i+accum]]),.75)[0].backward();ref.step()
    torch.testing.assert_close(a.w,b.w)

class ToyTiles(torch.utils.data.Dataset):
    common_channel_names=['DAPI','CD20']
    def __len__(self):return 3
    def __getitem__(self,i):return torch.full((2,4,4),float(i)),('image',np.array([i*4,0]))
class FakeEncoder(torch.nn.Module):
    def forward_encoder(self,x,mask_ratio):
        # Give each row an identifiable embedding, including in the final short batch.
        token=x.mean((1,2,3))[:,None,None].expand(-1,197,1024)
        order=torch.arange(196,device=x.device)[None].expand(len(x),-1)
        return token,torch.zeros_like(order),order

def test_embedding_export_and_last_batch(tmp_path):
    canvas=Canvas('unused','unused',str(tmp_path),4,device='cpu',pipeline='LTME')
    loader=torch.utils.data.DataLoader(ToyTiles(),batch_size=2)
    canvas.get_tile_embedding(loader,FakeEncoder(),save_full_emb=True)
    x=np.load(tmp_path/'tile_embedding/embedding_mean.npy')
    np.testing.assert_allclose(x[:,0],[0,1,2]);assert x.shape==(3,1024)
    assert np.load(tmp_path/'tile_embedding/tile_location.npy').tolist()==[[0,0],[4,0],[8,0]]
    full=np.memmap(tmp_path/'tile_embedding/embedding_tensor.dat',dtype=np.float16,mode='r',shape=(3,196,1024))
    np.testing.assert_allclose(full[:,0,0],[0,1,2])

from model.data.normalization import validate, load, estimate

def test_normalization_rejects_reordered_markers(tmp_path):
    import json
    record=dict(channels=['CD20','CD8'],mean=[1,2],std=[2,3])
    p=tmp_path/'norm.json';p.write_text(json.dumps(record))
    with pytest.raises(ValueError):load(p,['CD8','CD20'])
    with pytest.raises(ValueError):load(None,['CD20','CD8'])
    with pytest.raises(ValueError):validate({**record,'std':[0,1]},record['channels'])

def test_dataset_reuses_training_normalization_on_different_images(tmp_path):
    import json,zarr
    from model.data.imc_dataset_ltme import SlidesDataset,CANVASDataset
    from torchvision import transforms
    (tmp_path/'channels.txt').write_text('CD20\nCD8\n');(tmp_path/'channels.csv').write_text('marker,channel\nCD20,0\nCD8,1\n')
    p=tmp_path/'norm.json';p.write_text(json.dumps(dict(channels=['CD20','CD8'],mean=[.1,.2],std=[.2,.3])))
    for name,value in [('a',51),('b',102)]:
        root=tmp_path/name/'field';(root/'tiles').mkdir(parents=True)
        zarr.save(str(root/'data.zarr'),np.full((2,4,4),value,dtype=np.uint8))
        pd.DataFrame({'h':[0],'w':[0]}).to_csv(root/'tiles/positions_4.csv')
        d=SlidesDataset(root.parent,tile_size=4,dataset_class=CANVASDataset,normalization_path=p,
            channel_names_path=tmp_path/'channels.txt',channel_map_path=tmp_path/'channels.csv',transform=transforms.ToTensor())
        image,_=d[0];np.testing.assert_allclose(image[:,0,0],(value/255-np.array([.1,.2]))/[.2,.3],atol=1e-6)
        assert not (root.parent/'stats').exists()

def test_existing_embeddings_are_not_reused_silently(tmp_path):
    c=Canvas('new_model','new_data',str(tmp_path),4,device='cpu',pipeline='LTME')
    p=tmp_path/'tile_embedding';p.mkdir();(p/'embedding_mean.npy').write_bytes(b'old')
    with pytest.raises(FileExistsError):c.get_tile_embedding(torch.utils.data.DataLoader(ToyTiles(),batch_size=2),FakeEncoder())

def test_training_augmentation_matches_historical_scales():
    from model.data.augmentation import make_transform
    from torchvision import transforms
    for scale,lower in [('SCME',.8),('LTME',.5)]:
        aug=make_transform(scale);crop=[t for t in aug.transforms if isinstance(t,transforms.RandomResizedCrop)]
        assert len(crop)==1 and crop[0].scale==(lower,1.) and crop[0].ratio==(1.,1.)
        assert aug(np.ones((128,128,2),dtype=np.uint8)).shape==(2,224,224)

@pytest.mark.parametrize('shape',[(5,7),(7,5)])
def test_matlab_boundary_indices_have_no_one_pixel_shift(shape):
    from preprocessing.tile import boundary_coordinates
    coords=boundary_coordinates([1,shape[0],shape[0]+1,np.prod(shape)],shape)
    np.testing.assert_array_equal(coords,[[0,0],[0,shape[0]-1],[1,0],[shape[1]-1,shape[0]-1]])
    with pytest.raises(ValueError):boundary_coordinates([0],shape)
    np.testing.assert_array_equal(boundary_coordinates([1],shape,index_base=0),[[0,1]])
