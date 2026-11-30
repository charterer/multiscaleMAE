"""Small real-MAE checks in the supported PyTorch1.13/timm0.3.2 environment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import torch
from model.models_mae import MaskedAutoencoderViT

def test_actual_mae_masking_reconstruction_and_encoder_gradient():
    torch.manual_seed(41)
    m=MaskedAutoencoderViT(img_size=224,patch_size=16,in_chans=2,embed_dim=64,depth=2,num_heads=4,decoder_embed_dim=32,decoder_depth=1,decoder_num_heads=4)
    x=torch.randn(2,2,224,224)
    torch.testing.assert_close(m.unpatchify(m.patchify(x)),x)
    loss,pred,mask=m(x,mask_ratio=.75)
    assert loss.isfinite() and pred.shape==(2,196,512)
    assert mask.sum().item()==2*147
    loss.backward()
    assert m.patch_embed.proj.weight.grad.abs().sum()>0
    assert m.decoder_pred.weight.grad.abs().sum()>0
    m.eval()
    with torch.no_grad():
        a=m.forward_encoder(x,0)[0][:,1:].mean(1);b=m.forward_encoder(x,0)[0][:,1:].mean(1)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
