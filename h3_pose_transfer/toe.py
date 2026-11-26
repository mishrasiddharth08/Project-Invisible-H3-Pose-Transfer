"""Seat the image-left shoe's toe on its existing pavement plane."""
import cv2
import numpy as np
from PIL import Image

from .contact import shoe_outline


def seat_toe(image, outline, leg):
    sole=shoe_outline(outline,leg)
    if sole is None:
        return image
    xs,ys=sole
    width=float(xs[-1]-xs[0]+1)
    to_left=leg[-1,0] > np.median(xs)
    if not to_left:
        xs,ys=xs[::-1],ys[::-1]
    f=np.abs(xs-xs[0])/width
    floor=np.median(ys[(f>.30)&(f<.70)])
    gap=np.maximum(0.,floor-ys)
    if width<12 or np.percentile(gap[f<.14],75)<2:
        return image
    # Retain the toe cap's round edge. Close the gap under the forefoot,
    # feathering to zero before the arch so the heel stays in place.
    # Roll the forefoot down as one continuous section of sole, avoiding
    # local ripples from individual segmentation columns.
    lift=min(width*.096,float(np.percentile(gap[f<.075],80)))
    roll=np.clip(1-f/.42,0,1)
    displacement=lift*roll**1.45
    direction=1 if to_left else -1
    if not to_left:
        xs,ys,displacement=xs[::-1],ys[::-1],displacement[::-1]
    margin=int(width*.18)+2
    x0=max(0,int(xs.min())-margin); x1=min(image.width,int(xs.max())+margin+1)
    y0=max(0,int(floor-width*.65)); y1=min(image.height,int(floor+width*.25))
    xx,yy=np.meshgrid(np.arange(x0,x1),np.arange(y0,y1))
    edge=np.interp(xx,xs,ys)
    dx=np.maximum(xs[0]-xx,np.maximum(xx-xs[-1],0))
    delta=np.interp(xx,xs,displacement)*np.clip(1-dx/margin,0,1)
    weight=np.clip(1-(yy-floor-width*.04)/(.20*width),0,1)*np.clip(1+(yy-floor+width*.30)/(.30*width),0,1)
    rgb=np.array(image)
    roi=rgb[y0:y1,x0:x1].copy()
    result=cv2.remap(roi,(xx-x0).astype("float32"),(yy-y0-delta*weight).astype("float32"),
                     cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    pos=direction*(xx-(xs[0] if to_left else xs[-1]))/width
    dist=yy-edge-delta
    along=np.clip(pos/.07,0,1)*np.clip((.40-pos)/.18,0,1)
    shadow=along*(.32*np.exp(-.5*((dist-width*.012)/max(1.,width*.022))**2))
    adjusted=np.rint(result*(1-shadow[:,:,None])).astype("uint8")
    changed=(delta*weight>.01)|(shadow>.001)
    rgb[y0:y1,x0:x1][changed]=adjusted[changed]
    return Image.fromarray(rgb)
