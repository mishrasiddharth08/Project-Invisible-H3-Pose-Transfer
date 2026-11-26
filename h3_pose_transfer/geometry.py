"""Match leg geometry using measured joints, keeping the upper body rigid."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image



@lru_cache(maxsize=1)
def estimator():
    from ultralytics import YOLO
    return YOLO(str(Path(__file__).resolve().parents[1]/"weights"/"yolo11x-pose.pt"))


def legs(image):
    out = estimator()(image.convert("RGB"), imgsz=768, device="cpu", verbose=False)[0]
    from .pose import person
    try:
        index = person(out, "the leg reference")
    except ValueError:
        return None
    k = out.keypoints.data[index].cpu().numpy()
    indices = ([11,13,15],[12,14,16])
    if min(k[11:17,2]) < .5:
        return None
    return sorted([k[i,:2] for i in indices], key=lambda chain: chain[1,0])


def unit(vector):
    return vector/max(1e-5,np.linalg.norm(vector))


def bend(chain):
    a,b,c=chain
    return np.degrees(np.arccos(np.clip(unit(a-b)@unit(c-b),-1,1)))


def retarget(image, mask, reference):
    src = legs(image)
    if src is None or reference is None:
        return image, mask
    if max(abs(bend(s)-bend(r)) for s,r in zip(src,reference)) < 4:
        return image, mask
    dst=[]
    for s,r in zip(src,reference):
        bones=np.diff(s,axis=0)
        directions=[unit(v) for v in np.diff(r,axis=0)]
        lengths=np.linalg.norm(bones,axis=1)
        dst.append(np.vstack((s[0],s[0]+np.cumsum(np.array(directions)*lengths[:,None],axis=0))))
    # Keep the feet on the original floor plane and preserve the hip spacing.
    lower=float(np.mean([s[-1,1]-d[-1,1] for s,d in zip(src,dst)]))
    shift=np.array([0,lower])
    dst=[d+shift for d in dst]
    # Invert each articulated limb transform. Blend neighboring bones
    # only around their shared joint; the face, torso and shoes remain rigid.
    w,h=image.size
    gw,gh=max(64,w//5),max(64,h//5)
    xx,yy=np.meshgrid(np.linspace(0,w-1,gw),np.linspace(0,h-1,gh))
    coords=np.stack((xx,yy),axis=-1)
    def smooth(v):
        v=np.clip(v,0,1)
        return v*v*(3-2*v)
    def inverse(s,d,i):
        sd=unit(s[i+1]-s[i]); dd=unit(d[i+1]-d[i])
        local=coords-d[i]
        along=local@dd
        across=local@np.array([-dd[1],dd[0]])
        ratio=np.linalg.norm(s[i+1]-s[i])/np.linalg.norm(d[i+1]-d[i])
        return s[i]+along[:,:,None]*sd*ratio+across[:,:,None]*np.array([-sd[1],sd[0]])
    fields=[]; distances=[]
    for s,d in zip(src,dst):
        thigh,shin=np.diff(d,axis=0)
        upper,lower=unit(thigh),unit(shin)
        mappings=[coords-shift,inverse(s,d,0),inverse(s,d,1),coords-(d[-1]-s[-1])]
        axes=[unit(np.array([0.,1.])+upper),unit(upper+lower),unit(lower+np.array([0.,1.]))]
        field=mappings[0]
        for i,axis in enumerate(axes):
            width=max(2.,np.linalg.norm(thigh)*(.28 if i==0 else .17))
            blend=smooth(.5+((coords-d[i])@axis)/(2*width))[:,:,None]
            field=field*(1-blend)+mappings[i+1]*blend
        fields.append(field)
        ds=[]
        for a,b in zip(d,d[1:]):
            ab=b-a
            t=np.clip(((coords-a)@ab)/(ab@ab),0,1)
            ds.append(np.linalg.norm(coords-a-t[:,:,None]*ab,axis=-1))
        distances.append(np.minimum(*ds))
    mix=smooth(.5+(distances[0]-distances[1])/max(8.,w*.055))[:,:,None]
    field=fields[0]*(1-mix)+fields[1]*mix
    offset=field-coords
    maps=cv2.resize(offset.astype(np.float32),(w,h))
    maps[:,:,0]+=np.arange(w,dtype=np.float32)[None,:]
    maps[:,:,1]+=np.arange(h,dtype=np.float32)[:,None]
    frame=cv2.remap(np.asarray(image),maps,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    alpha=cv2.remap(mask,maps,None,cv2.INTER_LINEAR)
    return Image.fromarray(frame),alpha


def board_layer(image, person):
    from .pose import detector
    rgb=np.asarray(image.convert("RGB"))
    result=detector("segment").predict(rgb[:,:,::-1].copy(),classes=[36],device="cpu",
                                       verbose=False,retina_masks=True)[0]
    if result.masks is None:
        return None
    layer=rgb.copy(); alpha=np.zeros(person.shape,np.uint8)
    for tensor in result.masks.data:
        board=cv2.resize(tensor.cpu().numpy(),image.size,interpolation=cv2.INTER_NEAREST)>0
        ys,xs=np.where(board)
        if not len(xs): continue
        # Wheels and the visible deck come from the original photo. Extend
        # the grip tape across columns hidden behind the rider's shoes.
        occupied=np.any(board,axis=0)
        top=np.argmax(board,axis=0)
        span=int(np.ptp(xs))
        margin=max(3,round(span*.09))
        occ=cv2.dilate(person,np.ones((5,5),np.uint8))>0
        hidden=np.array([occupied[x] and occ[max(0,top[x]-margin):top[x]+4,x].any()
                         for x in range(image.width)])
        # Only reconstruct a side-on deck with exposed samples at both ends.
        clean=np.flatnonzero(occupied & ~hidden)
        if len(clean)>8 and span>2*np.ptp(ys) and hidden.any():
            left,right=int(xs.min()),int(xs.max())
            mid=(left+right)/2
            usable=clean[np.abs(clean-mid)<span*.30]
            if len(usable)>3 and clean.min()<mid and clean.max()>mid:
                curve=np.polyfit((clean-mid)/span,top[clean],2)
                height=max(4,round(span*.084))
                # Use a median of clear vertical slices through the intact deck.
                # Each slice includes the grip tape, timber edge and underside.
                samples=np.stack([rgb[np.clip(top[x]+np.arange(height),0,image.height-1),x]
                                  for x in usable])
                profile=np.median(samples,axis=0)
                floor_l=np.median(rgb[:,max(0,left-margin):max(1,left-2)],axis=1)
                floor_r=np.median(rgb[:,min(image.width-1,right+2):min(image.width,right+margin)],axis=1)
                if np.isfinite(floor_l).all() and np.isfinite(floor_r).all():
                    for x in range(left,right+1):
                        frac=(x-left)/span
                        # Retain the real wheels and curved tips, fading into
                        # the uninterrupted reconstructed center deck.
                        mix=float(np.clip(min((frac-.075)/.085,(.94-frac)/.085),0,1))
                        if not mix: continue
                        curve_y=float(np.polyval(curve,(x-mid)/span))
                        surface=int(np.floor(curve_y))
                        floor=floor_l*(1-frac)+floor_r*frac
                        # Blend into the already cleaned photographic plate,
                        # never back into the source shoes.
                        start=max(0,surface-margin)
                        for y in range(start,surface):
                            feather=min(1.,(y-start+1)/max(2.,margin*.32))*mix
                            layer[y,x]=floor[y]
                            board[y,x]=False
                            alpha[y,x]=round(255*feather)
                        stop=min(image.height,surface+height)
                        for y in range(surface,stop):
                            dy=y-curve_y
                            if (frac<.18 or frac>.81) and dy>height*.65: continue
                            color=np.array([np.interp(dy,np.arange(height),profile[:,i]) for i in range(3)])
                            if dy<0: color=color*(1+dy)+floor[y]*(-dy)
                            layer[y,x]=rgb[y,x]*(1-mix)+color*mix
                            board[y,x]=True
        alpha[board]=255
    return Image.fromarray(layer),Image.fromarray(alpha)

def adjusted_targets(requested, observed, current):
    """Correct residual landmark error measured on the composited image."""
    targets=[]
    for req,obs,cur in zip(requested,observed,current):
        bones=[]
        for desired,seen,previous in zip(np.diff(req,axis=0),np.diff(obs,axis=0),np.diff(cur,axis=0)):
            a=np.arctan2(desired[1],desired[0])-np.arctan2(seen[1],seen[0])
            a=np.clip(np.arctan2(np.sin(a),np.cos(a)),-.18,.18)
            rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
            bones.append(rot@previous)
        targets.append(np.vstack((cur[0],cur[0]+np.cumsum(bones,axis=0))))
    return targets
