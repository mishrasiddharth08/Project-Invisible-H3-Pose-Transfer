"""Place a standing figure on the subject's floor and shade shoe contacts."""
import cv2
import numpy as np
from PIL import Image


def shoe_outline(mask, leg):
    """Sample the bottom edge of the silhouette near a visible ankle."""
    ankle = leg[-1]
    length = np.linalg.norm(leg[-1] - leg[-2])
    h, w = mask.shape
    x0, x1 = np.clip(np.rint(ankle[0] + np.array([-.62, .62])*length).astype(int), 0, w)
    y0, y1 = np.clip(np.rint(ankle[1] + np.array([-.10, .42])*length).astype(int), 0, h)
    region = mask[y0:y1, x0:x1] > 110
    if not region.size or not region.any():
        return None
    xs = np.flatnonzero(region.any(axis=0))
    ys = y1 - 1 - region[::-1, xs].argmax(axis=0)
    near = ys > np.percentile(ys, 95) - length*.12
    if near.sum() < 5:
        return None
    return xs[near]+x0, ys[near]


def ref_is_standing(reference):
    if reference is None:
        return False
    length = np.mean([np.linalg.norm(np.diff(c,axis=0),axis=1).sum() for c in reference])
    return (all(c[2,1]-c[0,1] > .25*length for c in reference)
            and abs(reference[0][-1,1]-reference[1][-1,1]) < .18*length)


def ground_level(board, source_mask, height):
    if board is not None:
        mask = np.asarray(board[1]) > 160
    else:
        mask = source_mask > 160
    rows, cols = np.nonzero(mask)
    if len(rows) < 10:
        return None
    # Isolated edge pixels can extend below the wheels or soles.
    edge = np.array([np.flatnonzero(mask[:,x])[-1] for x in np.unique(cols)])
    return float(np.percentile(edge, 97))*height/mask.shape[0]


def shaded_floor(plate, edges):
    pixels = np.array(plate.convert("RGB"))
    for xs, ys in edges:
        width = max(8.,float(xs[-1]-xs[0]))
        pad = int(width*.7)+4
        x0,x1=max(0,xs[0]-pad),min(plate.width,xs[-1]+pad+1)
        y0,y1=max(0,int(ys.min()-pad)),min(plate.height,int(ys.max()+pad+1))
        yy,xx=np.ogrid[y0:y1,x0:x1]
        cx=(xs[0]+xs[-1])/2
        floor=float(np.percentile(ys,90))
        sole=np.interp(xx[0],xs,ys)
        local=np.maximum(0.,1.-((xx-cx)/(.55*width))**4)
        # Tight occlusion follows the sole; the broader soft shadow extends
        # behind it on the pavement. Multiplication retains the floor texture.
        tight=.53*local*np.exp(-.5*((yy-sole-1)/max(1.,width*.027))**2)
        ambient=.29*np.exp(-.5*(((xx-cx-width*.06)/(width*.51))**2+
                                ((yy-floor-width*.025)/(width*.065))**2))
        opacity=1.-(1.-tight)*(1.-ambient)
        patch=pixels[y0:y1,x0:x1]
        patch[:]=np.rint(patch*(1.-opacity[:,:,None])).astype(np.uint8)
    return Image.fromarray(pixels)


def plant(scene, plate, silhouette, source_mask, board, reference):
    from .geometry import legs
    if not ref_is_standing(reference):
        return scene
    chains=legs(scene)
    if chains is None:
        return scene
    # The renderer already owns the figure matte, including narrow gloves
    # and shoelaces. A second segmentation can drop them or include the pole.
    mask=silhouette.copy()
    # Recover the replacement head from its actual composite on this plate.
    # The upper band lies above the raised hands in the standing pose.
    delta=np.max(np.abs(np.asarray(scene).astype(np.int16)-np.asarray(plate).astype(np.int16)),axis=2)
    body_y=np.where(mask>100)[0]
    if not len(body_y): return scene
    top=body_y.min()
    hip=min(c[0,1] for c in chains)
    limit=int(top+.42*(hip-top))
    band=np.uint8(delta[:limit]>5)*255
    # Fill small interior mask holes where clothing happens to match the wall.
    components,_=cv2.findContours(band,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in components:
        if cv2.contourArea(contour)>8:
            cv2.drawContours(band,[contour],0,255,cv2.FILLED)
    mask[:limit]=band
    contacts=[shoe_outline(mask,c) for c in chains]
    if any(c is None for c in contacts):
        return scene
    points=np.array([[np.median(x),np.percentile(y,95)] for x,y in contacts])
    line=points[1]-points[0]
    ground=ground_level(board,source_mask,scene.height)
    if ground is None or abs(line[0])<scene.width*.12:
        return scene
    # Translate the upper body as one piece, then move each foot along
    # its shin axis. This preserves the direction of each lower leg and
    # keeps every pixel above the knees at the original scale.
    dy=ground-points[:,1].mean()
    if abs(dy)>scene.height*.14:
        return scene
    h,w=mask.shape
    gw,gh=max(80,w//4),max(80,h//4)
    gx,gy=np.meshgrid(np.linspace(0,w-1,gw),np.linspace(0,h-1,gh))
    uv=np.stack((gx,gy-dy),axis=-1)
    inverse=uv.copy()
    shifts=[]
    split=float(points[:,0].mean())
    for index,(c,point) in enumerate(zip(chains,points)):
        axis=c[-1]-c[-2]
        if axis[1]<.15*np.linalg.norm(axis):
            return scene
        delta=axis*((ground-dy-point[1])/axis[1])
        shifts.append(delta)
        # The shoe receives only a translation; stretch is confined to
        # the jeans between the knee and the cuff.
        end=c[-1]+delta
        t=np.clip((uv[:,:,1]-c[-2,1])/max(1.,end[1]-c[-2,1]),0,1)
        side=(gx<split) if index==0 else (gx>=split)
        inverse-=delta*(t*side)[:,:,None]
    disp=inverse-np.stack((gx,gy),axis=-1)
    maps=cv2.resize(disp.astype(np.float32),(w,h))
    maps[:,:,0]+=np.arange(w,dtype=np.float32)
    maps[:,:,1]+=np.arange(h,dtype=np.float32)[:,None]
    rgb=cv2.remap(np.asarray(scene),maps,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    moved_mask=cv2.remap(mask,maps,None,cv2.INTER_LINEAR)
    footprints=[]
    for c,delta in zip(chains,shifts):
        shoe=shoe_outline(moved_mask,c+delta+[0,dy])
        if shoe is None:
            return scene
        footprints.append(shoe)
    floor=shaded_floor(plate,footprints)
    alpha=cv2.GaussianBlur(moved_mask,(0,0),max(.6,w*.00045))
    return Image.composite(Image.fromarray(rgb),floor,Image.fromarray(alpha))
