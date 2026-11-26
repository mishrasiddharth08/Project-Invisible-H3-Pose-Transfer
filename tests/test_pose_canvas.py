
from importlib.util import spec_from_file_location, module_from_spec
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock
from PIL import Image
from h3_pose_transfer import backend, pose, geometry

def test_grid():
    for w,h in [(512,512),(639,991),(3741,289),(1,99999),(99999,1)]:
        a,b=backend.subject_canvas_size(w,h,5472)
        assert 64<=a<=5472 and 64<=b<=5472 and not (a%32 or b%32)
        assert a*b <= 16*1024**2
    assert backend.subject_canvas_size(512,512,5472)==(4096,4096)

def test_selected_script_and_postprocess(monkeypatch,tmp_path):
    class Processing: pass
    class Extension:
        def __init__(self,title,start,end):
            self.name,self.args_from,self.args_to=title,start,end
        def title(self):return self.name
    save=Mock(side_effect=lambda p: p)
    processing=NS(StableDiffusionProcessingImg2Img=Processing,process_images=save)
    monkeypatch.setitem(sys.modules,"modules",NS(processing=processing,shared=NS(opts=NS(forge_additional_modules=[])),scripts=NS(Script=object,AlwaysVisible=True)))
    h3=Extension("Project Invisible H3 Image",1,2)
    stitch=Extension("ImageStitch Integrated",2,4)
    validate=Mock()
    subject=Image.new("RGB",(384,512),(5,6,7))
    donor=Image.new("RGB",(512,640))
    matte=object()
    limb=object()
    monkeypatch.setitem(sys.modules,"pi_h3_image",NS(integration=NS(validate_processing=Mock(),LATENT_UPSCALE=3,select_h3=lambda p:NS(filename="image"),module_paths=lambda x:x,REFERENCE_SETTING="refs"),pictures=NS(stitch_gallery=lambda p:[subject],IMAGE_STITCH=stitch.title())))
    monkeypatch.setitem(sys.modules,"pi_h3_image.models",NS(resolve_components=lambda *a:NS(profile=NS(name="h3image"))))
    monkeypatch.setitem(sys.modules,"pi_h3_image.contracts",NS(GenerationRequest=validate,MIN_SIDE=64))
    monkeypatch.setitem(sys.modules,"pi_h3_image.dimensions",NS(MAX_SIDE=5472,validate_dimensions=validate))
    w=tmp_path/"lora";w.touch()
    monkeypatch.setitem(sys.modules,"networks",NS(available_networks={backend.DEFAULT_LORA:NS(filename=str(w),name=backend.DEFAULT_LORA)}))
    monkeypatch.setattr(pose,"pose_guide",lambda img:(img,""))
    monkeypatch.setattr(pose,"person_mask",lambda *args:matte)
    monkeypatch.setattr(geometry,"legs",lambda img:limb)
    restored=Mock(side_effect=lambda out,*args:out)
    monkeypatch.setattr(pose,"restore_scene",restored)
    spec=spec_from_file_location("h3_pose_entry","scripts/h3_pose.py")
    module=module_from_spec(spec);spec.loader.exec_module(module)
    p=Processing()
    for mode in backend.CANVAS_CHOICES:
        p.scripts=NS(alwayson_scripts=[h3,stitch])
        p.init_images=[donor];p.prompt="";p.extra_generation_params={}
        p.override_settings={};p.width,p.height=1024,768
        p.script_args=(1,"1/2",True,[(subject,None)])
        got=module.Script().run(p,canvas=mode)
        assert got is p and save.call_args.args[0] is p
        assert p.steps==6 and p.cfg_scale==1 and p.sampler_name=="LCM" and p.scheduler=="Simple"
        assert p.init_images[0].size==backend.reference_size(*donor.size)
        assert p.script_args[3][0][0].size==backend.reference_size(*subject.size)
        assert p.script_args[1]==("1" if mode==backend.SUBJECT_CANVAS_16 else "1/2")
        expected=mode in (backend.SUBJECT_CANVAS,backend.SUBJECT_CANVAS_16)
        if expected: assert p.h3_pose_scene[1:] == (matte,limb)
        else: assert p.h3_pose_scene is None
        if mode==backend.SUBJECT_CANVAS_16: assert (p.width,p.height)==backend.subject_canvas_size(*subject.size,5472)
        pp=NS(image=subject);restored.reset_mock()
        module.PreservePoseBackground().postprocess_image_after_composite(p,pp)
        assert restored.called is expected
        assert p.extra_generation_params.get("H3 Pose background restored",False) is expected
