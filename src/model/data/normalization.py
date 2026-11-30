"""Prepare and reuse explicit, ordered training normalization.

Inference never estimates normalization from the images being evaluated.
Historical analyses must supply their archived mean/std, not newly estimated
values. The estimator here is for new runs and records its sampling protocol.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def validate(record, channels):
    if record['channels'] != list(channels):
        raise ValueError('Normalization marker order differs from model input')
    mean=np.asarray(record['mean'],dtype=float).reshape(-1,1,1)
    std=np.asarray(record['std'],dtype=float).reshape(-1,1,1)
    expected=(len(channels),1,1)
    if mean.shape!=expected or std.shape!=expected:
        raise ValueError('Normalization has the wrong number of channels')
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError('Normalization must be finite with positive standard deviations')
    return mean,std


def load(path, channels):
    if path is None:
        raise ValueError('Supply normalization_path from the training run. Inference must not recompute it.')
    record=json.loads(Path(path).read_text())
    return record,validate(record,channels)


def estimate(dataset, sample_size=1000):
    """Fixed full-tile transforms; average per-tile means/SDs over nonzero channels."""
    if sample_size<1 or len(dataset)<1:
        raise ValueError('Need a positive sample size and a nonempty training dataset')
    indices=np.random.default_rng(42).choice(len(dataset),min(sample_size,len(dataset)),replace=False)
    means=[];stds=[]
    for i in indices:
        image,_=dataset[int(i)]
        means.append(np.asarray(image.mean(axis=(1,2)),float))
        stds.append(np.asarray(image.std(axis=(1,2)),float))
    m=np.asarray(means);s=np.asarray(stds)
    if not np.isfinite(m).all() or not np.isfinite(s).all():
        raise ValueError('Training normalization inputs contain nonfinite values')
    usable=(m!=0)|(s!=0);counts=usable.sum(0)
    mean=np.divide(np.where(usable,m,0).sum(0),counts,out=np.zeros(m.shape[1]),where=counts>0)
    std=np.divide(np.where(usable,s,0).sum(0),counts,out=np.ones(s.shape[1]),where=counts>0)
    std=np.where(std>0,std,1.)
    return {'channels':dataset.common_channel_names,'mean':mean.tolist(),'std':std.tolist(),
            'protocol':'mean of per-tile channel means and SDs; zero-only channels omitted; full tiles resized to 224; no random augmentation',
            'seed':42,'sampled_indices':indices.tolist(),'training_tile_count':len(dataset)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--channel_names_path',type=Path,required=True)
    p.add_argument('--channel_map_path',type=Path)
    p.add_argument('--mean_path',type=Path)
    p.add_argument('--std_path',type=Path)
    p.add_argument('--data_path',type=Path)
    p.add_argument('--pipeline',choices=['SCME','LTME'])
    p.add_argument('--tile_size',type=int)
    p.add_argument('--sample_size',type=int,default=1000)
    a=p.parse_args()
    from model.data.metadata import load_channel_names
    channels=load_channel_names(a.channel_names_path)
    if a.mean_path or a.std_path:
        if not (a.mean_path and a.std_path):p.error('Supply both archived mean and std')
        record={'channels':channels,'mean':np.load(a.mean_path).ravel().tolist(),
                'std':np.load(a.std_path).ravel().tolist(),'protocol':'imported archived training statistics',
                'source_hashes':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in [('mean',a.mean_path),('std',a.std_path)]}}
    else:
        if not (a.data_path and a.pipeline and a.tile_size):p.error('Supply training data_path, pipeline and tile_size')
        from torchvision import transforms
        if a.pipeline=='SCME':from model.data.imc_dataset_scme import SlidesDataset,CANVASDataset
        else:from model.data.imc_dataset_ltme import SlidesDataset,CANVASDataset
        dataset=SlidesDataset(a.data_path,tile_size=a.tile_size,dataset_class=CANVASDataset,
            use_normalization=False,channel_names_path=a.channel_names_path,channel_map_path=a.channel_map_path,
            transform=transforms.Compose([transforms.ToTensor(),transforms.Resize((224,224),interpolation=2)]))
        record=estimate(dataset,a.sample_size)
    validate(record,channels)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')


if __name__=='__main__':main()
