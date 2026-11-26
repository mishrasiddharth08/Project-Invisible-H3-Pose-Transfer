"""Adjust head and shoe proportions without moving the neck or floor contacts."""
import cv2
import numpy as np
from PIL import Image

from .contact import shoe_outline
from .geometry import legs
from .pose import head_region, person_mask


def enlarge(image, mask, anchor, scale):
    # Premultiplied edges keep the background out of the enlarged part.
    softness=max(.65,image.width*.0005)
    matte=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),softness)
    rgb=np.asarray(image.convert("RGB")).astype(np.float32)
    x,y=anchor
    matrix=np.float32([[scale,0,(1-scale)*x],[0,scale,(1-scale)*y]])
    a=cv2.warpAffine(matte,matrix,image.size)[:,:,None]
    part=cv2.warpAffine(rgb*matte[:,:,None],matrix,image.size)
    return Image.fromarray(np.clip(np.rint(part+rgb*(1-a)),0,255).astype(np.uint8))


def adjust(image):
    outline=person_mask(image,"the finished figure")
    try:
        head,neck,length=head_region(image,outline)
    except ValueError:
        # Overlapping limbs can confuse the head detector. Keep the already
        # composited image when there is no reliable outline to enlarge.
        return image
    rows=np.arange(image.height)[:,None]
    head=np.rint(head*np.clip((neck[1]-rows)/max(1.,length*.15),0,1)).astype(np.uint8)
    result=enlarge(image,head,neck,1.18)
    chains=legs(image)
    if chains is None:
        return result
    cols=np.arange(image.width)[None,:]
    for leg in chains:
        sole=shoe_outline(outline,leg)
        if sole is None:
            continue
        xs,ys=sole
        width=xs[-1]-xs[0]+1
        floor=float(np.percentile(ys,95))
        ankle=leg[-1]
        # Feather into the trouser cuff. Scaling about the sole keeps the
        # contact line on the pavement while increasing length and height.
        cuff=min(ankle[1],floor-width*.34)
        ramp=np.clip((rows-cuff+width*.22)/max(1.,width*.22),0,1)
        region=(cols>=xs[0]-width*.22)&(cols<=xs[-1]+width*.22)&(rows<=floor+width*.055)
        mask=np.rint(outline*ramp*region).astype(np.uint8)
        result=enlarge(result,mask,(float(np.median(xs)),floor),1.24)
    from .toe import seat_toe
    enlarged_outline=person_mask(result,"the finished shoes")
    return seat_toe(result,enlarged_outline,chains[0])
