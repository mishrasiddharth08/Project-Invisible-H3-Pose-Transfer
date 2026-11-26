"""Isolate the donor's joint positions and preserve the subject's surroundings."""

from pathlib import Path
from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


@lru_cache(maxsize=2)
def detector(name):
    from ultralytics import YOLO
    path = WEIGHTS / ("yolov8n-" + {"segment":"seg","pose":"pose"}[name] + ".pt")
    if not path.is_file():
        raise ValueError(f"Missing {path.name}. Copy the extension's weights folder when installing.")
    return YOLO(str(path), task=name)


def detect(image, kind):
    rgb = np.asarray(image.convert("RGB"))
    return detector(kind).predict(rgb[:, :, ::-1].copy(), classes=[0], device="cpu",
                                  imgsz=640, verbose=False, retina_masks=True)[0]


def person(result, role):
    if len(result.boxes) == 1:
        return 0
    if len(result.boxes) > 1:
        areas = result.boxes.xywh[:, 2:].prod(dim=1)
        ranked = areas.argsort(descending=True)
        if areas[ranked[0]] > 5 * areas[ranked[1]]:
            return int(ranked[0])
    raise ValueError(f"{role} needs one clearly visible main person. Detected {len(result.boxes)}.")


def joints(image, role):
    r = detect(image, "pose")
    k = r.keypoints.data[person(r, role)].cpu().numpy()
    if min(k[[5, 6], 2]) < .45 or max(k[[9, 10], 2]) < .45:
        raise ValueError(f"Show the shoulders and at least one wrist in {role}.")
    return k


def pose_guide(image):
    im = ImageOps.exif_transpose(image).convert("RGB")
    k = joints(im, "Picture 1")
    visible = k[:, 2] >= .4
    # Human-shaped neutral figure. The diffusion engine never sees donor pixels.
    scale = 1024 / max(im.size)
    k[:, :2] *= scale
    xy = k[:, :2]
    guide = Image.new("RGB", tuple(max(1, round(v*scale)) for v in im.size), (208, 211, 214))
    draw = ImageDraw.Draw(guide)
    shoulder = max(10., float(np.linalg.norm(xy[5]-xy[6])))
    if visible[11] and visible[12]:
        torso = float(np.linalg.norm((xy[5]+xy[6]-xy[11]-xy[12])/2))
    else:
        torso = shoulder*1.35
    unit = max(8., torso*.17)
    def point(i):
        return tuple(map(float, xy[i]))
    def disk(x, y, radius, color):
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=color)
    for a,b,w in [(11,13,1.85),(13,15,1.3),(12,14,1.85),(14,16,1.3),
                  (5,7,1.22),(7,9,.92),(6,8,1.22),(8,10,.92)]:
        if visible[a] and visible[b]:
            width=max(2,round(w*unit))
            draw.line((point(a),point(b)),fill=(85,98,111),width=width)
            for i in (a,b):
                disk(*point(i),width/2,(85,98,111))
    if all(visible[i] for i in (5,6,11,12)):
        draw.polygon([point(i) for i in (5,6,12,11)],fill=(73,87,102))
    if visible[0]:
        center=(xy[5]+xy[6])/2
        head=np.mean(xy[:5][visible[:5]],axis=0)
        draw.line((tuple(center),tuple(head)),fill=(85,98,111),width=max(2,round(unit*.8)))
        disk(*head,unit*1.4,(91,104,116))
    notes=[]
    for shoulder_i,elbow,wrist in ((5,7,9),(6,8,10)):
        if not all(visible[i] for i in (shoulder_i,elbow,wrist)):
            continue
        dx,dy=xy[wrist]-xy[shoulder_i]
        side="left" if dx<0 else "right"
        if abs(dx)>torso*.6 and abs(dy)<abs(dx)*.32:
            notes.append(f"Extend the arm toward the {side} side of the frame at shoulder height.")
        elif dy < -torso*.45:
            notes.append(f"Raise the wrist on the {side} side of the frame above the shoulder.")
    for h,n,a in ((11,13,15),(12,14,16)):
        if not all(visible[i] for i in (h,n,a)):
            continue
        ab,cb=xy[h]-xy[n],xy[a]-xy[n]
        cosine=np.dot(ab,cb)/max(1.,np.linalg.norm(ab)*np.linalg.norm(cb))
        angle=math.degrees(math.acos(float(np.clip(cosine,-1,1))))
        side="left" if xy[n,0] < (xy[5,0]+xy[6,0])/2 else "right"
        if angle<145: notes.append(f"Lower the hips into a wide stance and bend the knee on the {side} side of the frame, matching the diagram.")
        elif angle>155: notes.append(f"Keep the leg on the {side} side of the frame straight.")
    return guide, " ".join(notes)


def person_mask(image, role):
    r=detect(image,"segment")
    index=person(r,role)
    if r.masks is None:
        raise ValueError(f"Could not outline the person in {role}.")
    mask=r.masks.data[index].cpu().numpy()
    return cv2.resize(mask,(image.width,image.height),interpolation=cv2.INTER_NEAREST).astype("uint8")*255


def restore_scene(output, source, source_mask, reference=None, *, copy_source_head=True):
    from .geometry import adjusted_targets, bend, board_layer, legs, retarget
    board = board_layer(source,source_mask)
    source = source.resize(output.size,Image.Resampling.LANCZOS)
    old = cv2.resize(source_mask,output.size,interpolation=cv2.INTER_NEAREST)
    original = person_mask(output,"the generated image")
    foreground_mask=original.copy()
    # The source supplies all visible scenery. H3 fills the area vacated
    # by the original subject where it generated background.
    size=output.size
    radius=max(2,round(min(size)*.004))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,)*2)
    original=cv2.dilate(original,kernel)
    old=cv2.dilate(old,kernel)
    background=np.array(source)
    cleared=(old>0)&(original==0)
    background[cleared]=np.asarray(output)[cleared]
    holes=(old>0)&(original>0)
    if holes.any():
        scale=min(1.,900/max(size))
        tiny=(round(size[0]*scale),round(size[1]*scale))
        sm=cv2.resize(background,tiny,interpolation=cv2.INTER_AREA)
        unknown=cv2.resize(holes.astype(np.uint8),tiny,interpolation=cv2.INTER_AREA)
        fill=cv2.inpaint(sm,cv2.dilate(unknown,np.ones((3,3),np.uint8)),4,cv2.INPAINT_TELEA)
        background[holes]=cv2.resize(fill,size,interpolation=cv2.INTER_CUBIC)[holes]
    plate=Image.fromarray(background)
    if board:
        layer,alpha=board
        plate=Image.composite(layer.resize(size,Image.Resampling.LANCZOS),plate,
                              alpha.resize(size,Image.Resampling.LANCZOS))
    subject_outline=cv2.resize(source_mask,size,interpolation=cv2.INTER_NEAREST)
    target=reference
    best_error=float("inf")
    best=None
    for attempt in range(8):
        posed,new=retarget(output,foreground_mask,target)
        alpha=cv2.GaussianBlur(new,(0,0),max(.6,radius*.25))
        scene=Image.composite(posed,plate,Image.fromarray(alpha))
        if copy_source_head:
            scene=preserve_head(scene,source,subject_outline,scene,new)
        measured=legs(scene) if reference is not None else None
        if measured is None:
            return scene if best is None else best
        error=max(abs(bend(a)-bend(b)) for a,b in zip(measured,reference))
        print(f'[H3 Pose] knee-angle error {error:.1f} degrees')
        if error<best_error:
            best,best_error=scene,error
            best_mask=new
        if error<=2.0:
            break
        target=adjusted_targets(reference,measured,target)
    from .contact import plant
    from .proportions import adjust
    planted=plant(best,plate,best_mask,source_mask,board,reference)
    return adjust(planted) if copy_source_head else planted

def head_region(image, silhouette):
    """Select the original helmet, hair and face down to the base of the neck."""
    k = joints(image, "the portrait")
    eyes = k[1:3]
    useful = eyes[:, 2] > .4
    if not useful.any():
        raise ValueError("Use a photo with a clearly visible face.")
    eye = eyes[useful, :2].mean(axis=0)
    shoulders = k[[5, 6], :2].mean(axis=0)
    neck = eye + .73 * (shoulders - eye)
    length = float(np.linalg.norm(shoulders - eye))
    if length < 4:
        raise ValueError("The face is too small to preserve.")
    ears = k[[3, 4]]
    visible = ears[:, 2] > .45
    center = .5*(eye[0]+ears[visible,0].mean()) if visible.any() else eye[0]
    yy, xx = np.ogrid[:image.height,:image.width]
    region = ((yy <= neck[1]) & (yy >= eye[1]-1.35*length)
              & (np.abs(xx-center) < length*.95))
    mask = np.where(region,silhouette,0).astype(np.uint8)
    # Keep the connected head if a raised wrist also falls in the crop.
    _, labels = cv2.connectedComponents(mask)
    x,y=np.rint(eye).astype(int)
    label=labels[np.clip(y,0,image.height-1),np.clip(x,0,image.width-1)]
    if not label:
        raise ValueError("Could not separate the face from the background.")
    mask[labels != label]=0
    low = np.nonzero((mask>0) & (yy>neck[1]-.13*length))
    anchor = (float(np.median(low[1])) if len(low[1]) else float(neck[0]),float(neck[1]))
    return mask, anchor, length


def character_reference(source, silhouette):
    """Separate scene and garment details so the donor cannot dictate identity or build."""
    k = joints(source,"Picture 2")
    shoulders = k[[5,6],:2].mean(axis=0)
    hips = k[[11,12],:2].mean(axis=0)
    if min(k[[11,12],2])<.4:
        hips = shoulders + [0, max(16, np.linalg.norm(k[5,:2]-k[6,:2])*1.15)]
    torso = max(12.,np.linalg.norm(hips-shoulders))
    width = max(8.,np.linalg.norm(k[5,:2]-k[6,:2])*.85)
    rgb = np.asarray(source)
    neutral = Image.fromarray(np.where(silhouette[:,:,None]>128,rgb,180).astype(np.uint8))
    def sample(center, height):
        x,y=center
        box=(max(0,int(x-width/2)),max(0,int(y-height/2)),min(source.width,int(x+width/2)),min(source.height,int(y+height/2)))
        return neutral.crop(box).resize((384,384),Image.Resampling.LANCZOS)
    fabric=Image.new("RGB",(768,384))
    fabric.paste(sample((shoulders+hips)/2,torso*.70),(0,0))
    fabric.paste(sample(hips+[0,torso*.27],torso*.48),(384,0))
    radius=max(3,round(torso*.075))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    scene=cv2.inpaint(rgb,cv2.dilate(silhouette,kernel),radius,cv2.INPAINT_TELEA)
    return Image.fromarray(scene),fabric


def preserve_head(scene, source, source_mask, generated, generated_mask):
    old, src_anchor, src_len = head_region(source,source_mask)
    new, dst_anchor, dst_len = head_region(generated,generated_mask)
    # Uniform scaling preserves the source face's shape and orientation.
    scale = 1.0  # Subject canvas retains the original camera scale and head size.
    offset = np.array(dst_anchor)-scale*np.array(src_anchor)
    affine = np.float32([[scale,0,offset[0]],[0,scale,offset[1]]])
    size = generated.size
    radius = max(1,round(dst_len*.035))
    # Feather the neck into the generated collar. Keep the helmet and face opaque.
    y_source = np.arange(source.height)[:,None]
    fade = np.clip((src_anchor[1]-y_source)/max(2.,src_len*.20),0.,1.)
    old = np.rint(old*fade).astype(np.uint8)
    soft = cv2.GaussianBlur(old,(0,0),max(.7,radius*.55)).astype(np.float32)/255
    alpha = cv2.warpAffine(soft,affine,size,flags=cv2.INTER_LINEAR)
    rgb = np.asarray(source).astype(np.float32)*soft[:,:,None]
    patch = cv2.warpAffine(rgb,affine,size,flags=cv2.INTER_LINEAR)
    # Exposed pixels beside the replaced head use Picture 2 where available.
    # Only newly uncovered, previously hidden pixels require reconstruction.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    erase=cv2.dilate(new,kernel)
    yy=np.arange(size[1])[:,None]
    # Keep the generated collar and shoulders under the original face.
    fade = np.clip((dst_anchor[1]-yy)/max(2.,dst_len*.28),0.,1.)
    cx = int(round(dst_anchor[0]))
    narrow = np.abs(np.arange(size[0])[None,:]-cx) / max(dst_len,1.)
    neck_edge = np.clip((dst_anchor[1]-.18*dst_len-yy)/max(2.,dst_len*.25),0.,1.)
    fade = np.where(narrow>.39, np.minimum(fade,neck_edge),fade)
    erase=np.rint(erase*fade).astype(np.uint8)
    erase=cv2.GaussianBlur(erase,(0,0),max(.7,radius*.5))
    background=np.asarray(source).copy()
    # Reconstruct only from known scenery. Using the edge of a narrow hole
    # as the boundary could duplicate pieces of the original face.
    clean_size=(max(1,round(size[0]*min(1.,800/max(size)))),
                max(1,round(size[1]*min(1.,800/max(size)))))
    small=cv2.resize(background,clean_size,interpolation=cv2.INTER_AREA)
    hidden=cv2.resize(source_mask,clean_size,interpolation=cv2.INTER_NEAREST)
    hidden=cv2.dilate(hidden,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    plate=cv2.inpaint(small,hidden,5,cv2.INPAINT_TELEA)
    region=cv2.resize(hidden,size,interpolation=cv2.INTER_NEAREST)>0
    plate=cv2.resize(plate,size,interpolation=cv2.INTER_CUBIC)
    background[region]=plate[region]
    scene=np.asarray(Image.composite(Image.fromarray(background),scene,Image.fromarray(erase)))
    return Image.fromarray(np.clip(patch+scene*(1-alpha[:,:,None]),0,255).astype(np.uint8))
