"""
HydroInspect multi-class segmentation.
RGB mask mapping from the supplied sample:
  black=(0,0,0) -> 0 background
  red=(255,0,0) -> 1 crack
  blue=(0,0,255) -> 2 spalling / surface damage
Models return [B,3,H,W] logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class CombinedFocalDiceLoss(nn.Module):
    def __init__(self, num_classes=3, class_weights=None, dice_weight=0.6, gamma=2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.dice_weight=dice_weight; self.gamma=gamma
        self.num_classes=num_classes
    def forward(self, logits, target):
        probs=torch.softmax(logits,dim=1)
        target_ids=target.long()
        pt=probs.gather(1,target_ids.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        focal=-((1-pt).pow(self.gamma))*pt.log()
        if self.class_weights is not None:
            focal=focal*self.class_weights.gather(0,target_ids)
        focal=focal.mean()
        one=F.one_hot(target.long(),self.num_classes).permute(0,3,1,2).float()
        dims=(0,2,3)
        inter=(probs*one).sum(dims)
        denom=probs.sum(dims)+one.sum(dims)
        dice=(2*inter+1.0)/(denom+1.0)
        dice_loss=1-dice[1:].mean()  # emphasize defect classes, not background
        return (1-self.dice_weight)*focal+self.dice_weight*dice_loss

class FocalTverskyDiceLoss(nn.Module):
    """Experimental defect-focused Focal Tversky plus Dice loss."""
    def __init__(self,num_classes=3,alpha=0.7,beta=0.3,gamma=0.75,tversky_weight=0.6,smooth=1.0):
        super().__init__(); self.num_classes=num_classes; self.alpha=alpha; self.beta=beta
        self.gamma=gamma; self.tversky_weight=tversky_weight; self.smooth=smooth
    def forward(self,logits,target):
        probs=F.softmax(logits,dim=1)
        one=F.one_hot(target.long(),self.num_classes).permute(0,3,1,2).float()
        dims=(0,2,3); tp=(probs*one).sum(dims); fp=(probs*(1-one)).sum(dims); fn=((1-probs)*one).sum(dims)
        tversky=(tp+self.smooth)/(tp+self.alpha*fp+self.beta*fn+self.smooth)
        dice=(2*tp+self.smooth)/(probs.sum(dims)+one.sum(dims)+self.smooth)
        return self.tversky_weight*(1-tversky[1:]).pow(self.gamma).mean()+(1-self.tversky_weight)*(1-dice[1:]).mean()

class ConvBlock(nn.Module):
    def __init__(self,ic,oc):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(ic,oc,3,padding=1,bias=False),nn.BatchNorm2d(oc),nn.ReLU(inplace=True),
            nn.Conv2d(oc,oc,3,padding=1,bias=False),nn.BatchNorm2d(oc),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class UNet(nn.Module):
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__(); f=base_filters; self.pool=nn.MaxPool2d(2)
        self.e1=ConvBlock(in_channels,f); self.e2=ConvBlock(f,2*f); self.e3=ConvBlock(2*f,4*f)
        self.b=ConvBlock(4*f,8*f)
        self.u3=nn.ConvTranspose2d(8*f,4*f,2,2); self.d3=ConvBlock(8*f,4*f)
        self.u2=nn.ConvTranspose2d(4*f,2*f,2,2); self.d2=ConvBlock(4*f,2*f)
        self.u1=nn.ConvTranspose2d(2*f,f,2,2); self.d1=ConvBlock(2*f,f)
        self.head=nn.Conv2d(f,num_classes,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); z=self.b(self.pool(c))
        z=self.d3(torch.cat([self.u3(z),c],1)); z=self.d2(torch.cat([self.u2(z),b],1))
        z=self.d1(torch.cat([self.u1(z),a],1)); return self.head(z)

class AttentionGate(nn.Module):
    def __init__(self,fg,fl,fi):
        super().__init__()
        self.g=nn.Sequential(nn.Conv2d(fg,fi,1),nn.BatchNorm2d(fi))
        self.x=nn.Sequential(nn.Conv2d(fl,fi,1),nn.BatchNorm2d(fi))
        self.psi=nn.Sequential(nn.ReLU(inplace=True),nn.Conv2d(fi,1,1),nn.Sigmoid())
    def forward(self,g,x): return x*self.psi(self.g(g)+self.x(x))

class AttentionUNet(nn.Module):
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__(); f=base_filters; self.pool=nn.MaxPool2d(2)
        self.e1=ConvBlock(in_channels,f); self.e2=ConvBlock(f,2*f); self.e3=ConvBlock(2*f,4*f)
        self.b=ConvBlock(4*f,8*f)
        self.u3=nn.ConvTranspose2d(8*f,4*f,2,2); self.a3=AttentionGate(4*f,4*f,2*f); self.d3=ConvBlock(8*f,4*f)
        self.u2=nn.ConvTranspose2d(4*f,2*f,2,2); self.a2=AttentionGate(2*f,2*f,f); self.d2=ConvBlock(4*f,2*f)
        self.u1=nn.ConvTranspose2d(2*f,f,2,2); self.a1=AttentionGate(f,f,max(1,f//2)); self.d1=ConvBlock(2*f,f)
        self.head=nn.Conv2d(f,num_classes,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); z=self.b(self.pool(c))
        u=self.u3(z); z=self.d3(torch.cat([u,self.a3(u,c)],1))
        u=self.u2(z); z=self.d2(torch.cat([u,self.a2(u,b)],1))
        u=self.u1(z); z=self.d1(torch.cat([u,self.a1(u,a)],1)); return self.head(z)

class UNetPlusPlus(nn.Module):
    """Compact U-Net++ with dense decoder skips; existing model keys remain unchanged."""
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__(); f=base_filters; self.pool=nn.MaxPool2d(2)
        self.x00=ConvBlock(in_channels,f); self.x10=ConvBlock(f,2*f); self.x20=ConvBlock(2*f,4*f); self.x30=ConvBlock(4*f,8*f)
        self.up10=nn.ConvTranspose2d(2*f,f,2,2); self.x01=ConvBlock(2*f,f)
        self.up20a=nn.ConvTranspose2d(4*f,2*f,2,2); self.x11=ConvBlock(4*f,2*f)
        self.up30a=nn.ConvTranspose2d(8*f,4*f,2,2); self.x21=ConvBlock(8*f,4*f)
        self.up11=nn.ConvTranspose2d(2*f,f,2,2); self.x02=ConvBlock(3*f,f)
        self.up21=nn.ConvTranspose2d(4*f,2*f,2,2); self.x12=ConvBlock(6*f,2*f)
        self.up12=nn.ConvTranspose2d(2*f,f,2,2); self.x03=ConvBlock(4*f,f); self.head=nn.Conv2d(f,num_classes,1)
    @staticmethod
    def _upsample_to(x, reference):
        """Match an encoder skip exactly, including when pooling rounded odd sizes."""
        return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)
    def forward(self,x):
        x00=self.x00(x); x10=self.x10(self.pool(x00)); x20=self.x20(self.pool(x10)); x30=self.x30(self.pool(x20))
        x01=self.x01(torch.cat([x00,self._upsample_to(self.up10(x10),x00)],1))
        x11=self.x11(torch.cat([x10,self._upsample_to(self.up20a(x20),x10)],1)); x21=self.x21(torch.cat([x20,self._upsample_to(self.up30a(x30),x20)],1))
        x02=self.x02(torch.cat([x00,x01,self._upsample_to(self.up11(x11),x00)],1)); x12=self.x12(torch.cat([x10,x11,self._upsample_to(self.up21(x21),x10)],1))
        x03=self.x03(torch.cat([x00,x01,x02,self._upsample_to(self.up12(x12),x00)],1)); return self.head(x03)

class TransformerBottleneck(nn.Module):
    def __init__(self,channels,heads=4):
        super().__init__()
        self.n1=nn.LayerNorm(channels); self.attn=nn.MultiheadAttention(channels,heads,batch_first=True)
        self.n2=nn.LayerNorm(channels)
        self.mlp=nn.Sequential(nn.Linear(channels,2*channels),nn.GELU(),nn.Linear(2*channels,channels))
    def forward(self,x):
        b,c,h,w=x.shape; t=x.flatten(2).transpose(1,2); q=self.n1(t)
        a,_=self.attn(q,q,q,need_weights=False); t=t+a; t=t+self.mlp(self.n2(t))
        return t.transpose(1,2).reshape(b,c,h,w)

class HybridCrackTrNet(nn.Module):
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__(); f=base_filters; self.pool=nn.MaxPool2d(2)
        self.e1=ConvBlock(in_channels,f); self.e2=ConvBlock(f,2*f); self.e3=ConvBlock(2*f,4*f)
        self.proj=nn.Conv2d(4*f,8*f,1); self.t1=TransformerBottleneck(8*f); self.t2=TransformerBottleneck(8*f)
        self.u3=nn.ConvTranspose2d(8*f,4*f,2,2); self.a3=AttentionGate(4*f,4*f,2*f); self.d3=ConvBlock(8*f,4*f)
        self.u2=nn.ConvTranspose2d(4*f,2*f,2,2); self.a2=AttentionGate(2*f,2*f,f); self.d2=ConvBlock(4*f,2*f)
        self.u1=nn.ConvTranspose2d(2*f,f,2,2); self.a1=AttentionGate(f,f,max(1,f//2)); self.d1=ConvBlock(2*f,f)
        self.head=nn.Conv2d(f,num_classes,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); z=self.t2(self.t1(self.proj(self.pool(c))))
        u=self.u3(z); z=self.d3(torch.cat([u,self.a3(u,c)],1))
        u=self.u2(z); z=self.d2(torch.cat([u,self.a2(u,b)],1))
        u=self.u1(z); z=self.d1(torch.cat([u,self.a1(u,a)],1)); return self.head(z)

class CrackTrNet(nn.Module):
    """CNN encoder + transformer bottleneck + U-Net-style decoder."""
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__(); f=base_filters; self.pool=nn.MaxPool2d(2)
        self.c1=ConvBlock(in_channels,f); self.c2=ConvBlock(f,2*f); self.c3=ConvBlock(2*f,4*f)
        self.c4=ConvBlock(4*f,8*f); self.t1=TransformerBottleneck(8*f,heads=8); self.t2=TransformerBottleneck(8*f,heads=8)
        # Each decoder block receives the upsampled tensor concatenated
        # with its encoder skip tensor. Account for BOTH channel counts.
        self.u3=nn.ConvTranspose2d(8*f,4*f,2,2); self.d3=ConvBlock(12*f,4*f)
        self.u2=nn.ConvTranspose2d(4*f,2*f,2,2); self.d2=ConvBlock(6*f,2*f)
        self.u1=nn.ConvTranspose2d(2*f,f,2,2); self.d1=ConvBlock(3*f,f)
        self.u0=nn.ConvTranspose2d(f,f,2,2); self.d0=ConvBlock(2*f,f)
        self.head=nn.Conv2d(f,num_classes,1)
    def forward(self,x):
        a=self.c1(x); b=self.c2(self.pool(a)); c=self.c3(self.pool(b)); d=self.c4(self.pool(c))
        z=self.t2(self.t1(self.pool(d)))
        z=self.d3(torch.cat([self.u3(z),d],1))
        z=self.d2(torch.cat([self.u2(z),c],1))
        z=self.d1(torch.cat([self.u1(z),b],1))
        z=self.d0(torch.cat([self.u0(z),a],1))
        return self.head(z)

class CombinedCrackTrNetPipeline(nn.Module):
    def __init__(self,in_channels=3,num_classes=3,base_filters=16):
        super().__init__()
        self.m1=CrackTrNet(in_channels,num_classes,base_filters)
        self.m2=HybridCrackTrNet(in_channels,num_classes,base_filters)
        self.fuse=nn.Sequential(nn.Conv2d(2*num_classes,32,3,padding=1),nn.BatchNorm2d(32),
                                nn.ReLU(inplace=True),nn.Conv2d(32,num_classes,1))
    def forward(self,x): return self.fuse(torch.cat([self.m1(x),self.m2(x)],1))

def build_segmenter(name,num_classes=3,base_filters=16):
    choices={"unet":UNet,"unetpp":UNetPlusPlus,"attention_unet":AttentionUNet,"hybrid_cracktrnet":HybridCrackTrNet,
             "cracktrnet":CrackTrNet,"combined_cracktrnet":CombinedCrackTrNetPipeline}
    if name not in choices: raise ValueError(f"Unknown model: {name}")
    return choices[name](3,num_classes,base_filters)
