"""Prepare a native H3 img2img request; Forge owns loading, sampling and saving."""

import math
import re
from pathlib import Path


DEFAULT_LORA = "minimax-h3-image_pose-transfer_v2"
POSE_CANVAS = "Pose (4 MP)"
SUBJECT_CANVAS = "Subject (4 MP)"
FORGE_CANVAS = "Forge width and height"
SUBJECT_CANVAS_16 = "Subject (16 MP)"
CANVAS_CHOICES = (POSE_CANVAS, SUBJECT_CANVAS, SUBJECT_CANVAS_16, FORGE_CANVAS)


def subject_canvas_size(width, height, max_side, min_side=64):
    """Fit the source framing on the H3 grid without exceeding 16 Mi pixels."""
    scale = min(math.sqrt(16 * 1024 ** 2 / (width * height)), max_side / max(width, height))
    sides = tuple(max(min_side, min(max_side, math.floor(v * scale / 32 + 1e-8) * 32))
                  for v in (width, height))
    return sides


def reference_size(width, height):
    """Comfy ImageScaleToTotalPixels: 4 * 1024² pixels, rounded to 32."""
    scale = math.sqrt(4 * 1024 * 1024 / (width * height))
    return tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))


def resize_reference(image):
    from PIL import Image
    from PIL.ImageOps import exif_transpose
    image = exif_transpose(image).convert("RGB")
    return image.resize(reference_size(*image.size), Image.Resampling.LANCZOS)


def lora_tag(name, strength):
    """Forge's two positional scales are text encoder, then diffusion model."""
    name = str(name).strip()
    if not name or any(char in name for char in "<>:\r\n"):
        raise ValueError("Choose an installed pose-transfer LoRA.")
    try:
        strength = float(strength)
    except (TypeError, ValueError):
        raise ValueError("LoRA strength must be a number.") from None
    if not math.isfinite(strength) or not 0 < strength <= 2:
        raise ValueError("LoRA strength must be greater than 0 and at most 2.")
    return f"<lora:{name}:0:{strength:g}>"


def prepare(p, instruction, lora_name=DEFAULT_LORA, lora_strength=1.0, canvas=SUBJECT_CANVAS):
    """Call from selected Script.run, immediately before processing.process_images.

    Picture 1 is the img2img pose photo. Picture 2 is the sole enabled
    ImageStitch Integrated gallery image, supplying the subject's appearance.
    The H3 extension subsequently builds both native reference embeddings.
    """
    from modules import processing, shared
    try:
        from pi_h3_image import integration, pictures
        from pi_h3_image.models import resolve_components
    except ImportError:
        raise ValueError("Install and enable Project Invisible MiniMax H3, then restart Forge.") from None

    if not isinstance(p, processing.StableDiffusionProcessingImg2Img):
        raise ValueError("Pose transfer runs in img2img. Put the pose photo in its main image box.")
    if len(getattr(p, "init_images", None) or []) != 1:
        raise ValueError("Add one pose photo to the main img2img image box.")
    subject_images = pictures.stitch_gallery(p)
    if len(subject_images) != 1:
        raise ValueError("Enable ImageStitch Integrated and add exactly one subject photo to its gallery.")
    active_scripts = getattr(getattr(p, "scripts", None), "alwayson_scripts", [])
    h3_script = next((script for script in active_scripts if script.title() == "Project Invisible H3 Image"), None)
    if h3_script is None:
        raise ValueError("The native MiniMax H3 integration is inactive. Restart Forge and check its startup console.")
    integration.validate_processing(p)
    if getattr(p, "resize_mode", 0) == integration.LATENT_UPSCALE:
        raise ValueError("Choose a resize mode other than latent upscale.")

    info = integration.select_h3(p)
    if info is None:
        raise ValueError("Select a MiniMax-H3-Image checkpoint before generating.")
    overrides = dict(getattr(p, "override_settings", None) or {})
    components = resolve_components(info.filename, integration.module_paths(
        overrides.get("forge_additional_modules", shared.opts.forge_additional_modules)))
    if components.profile.name != "h3image":
        raise ValueError("This pose-transfer LoRA requires MiniMax-H3-Image, not P-H3-Image.")
    if canvas not in CANVAS_CHOICES:
        raise ValueError("Choose a valid output canvas.")
    from PIL import ImageOps
    from .pose import pose_guide, person_mask
    pose_only, geometry = pose_guide(p.init_images[0])
    source = ImageOps.exif_transpose(subject_images[0]).convert("RGB")
    fabric = None
    matte = None
    condition = source
    if getattr(p, "h3_pose_character", False):
        from .pose import character_reference
        matte = person_mask(source, "Picture 2")
        condition, fabric = character_reference(source, matte)
    pose, subject = resize_reference(pose_only), resize_reference(condition)
    instruction += " " + geometry
    from pi_h3_image.contracts import GenerationRequest, MIN_SIDE
    from pi_h3_image.dimensions import MAX_SIDE, validate_dimensions
    if canvas == FORGE_CANVAS:
        width, height = p.width, p.height
    elif canvas == POSE_CANVAS:
        width, height = pose.size
    elif canvas == SUBJECT_CANVAS_16:
        width, height = subject_canvas_size(*source.size, MAX_SIDE, MIN_SIDE)
    else:
        width, height = subject.size
    GenerationRequest(width=width, height=height, references=3 if fabric is not None else 2)
    validate_dimensions(components.profile.name, width, height)
    if canvas in (SUBJECT_CANVAS, SUBJECT_CANVAS_16):
        from .geometry import legs
        p.h3_pose_scene = (source, matte if matte is not None else person_mask(source, "Picture 2"), legs(ImageOps.exif_transpose(p.init_images[0])))
        p.extra_generation_params["H3 Pose background"] = "Original outside person masks"
    else:
        p.h3_pose_scene = None

    import networks
    name = str(lora_name).strip()
    if name.lower().endswith(".safetensors"):
        name = name[:-12]
    lora_tag(name, lora_strength)
    if name not in networks.available_networks:
        networks.update_available_networks_by_names([name])
    entry = networks.available_networks.get(name)
    if entry is None:
        raise ValueError(f"Install {name}.safetensors in Forge's models/Lora folder, then try again.")
    if not Path(entry.filename).is_file():
        raise ValueError("The selected LoRA file is missing. Refresh Forge's LoRA list.")
    tag = lora_tag(entry.name, lora_strength)
    instruction = str(instruction).strip()
    if not instruction:
        raise ValueError("The pose-transfer instruction is empty.")
    existing = getattr(p, "prompt", "")
    if not isinstance(existing, str):
        raise ValueError("Pose transfer needs a single prompt; disable prompt-list scripts.")

    # This applies only to this request; Forge restores overridden settings.
    overrides[integration.REFERENCE_SETTING] = True
    p.override_settings = overrides
    p.override_settings_restore_afterwards = True
    p.denoising_strength = 1.0
    p.width, p.height = width, height
    p.init_images = [pose]
    script_args = list(p.script_args)
    for script in active_scripts:
        if script.title() == pictures.IMAGE_STITCH:
            gallery = [(subject, "Subject scene (Picture 2)")]
            if fabric is not None:
                gallery.append((fabric, "Clothing details (Picture 3)"))
            script_args[script.args_from + 1] = gallery
            break
    if canvas == SUBJECT_CANVAS_16:
        # The primary H3 always-on script consumes its first UI/API arg as output scale.
        # A stale downscale preference must not silently halve the selected 16 MP canvas.
        if not h3_script.args_from < h3_script.args_to:
            raise ValueError("Update Project Invisible MiniMax H3 to use the full-resolution subject canvas.")
        script_args[h3_script.args_from] = "1"
    p.script_args = tuple(script_args) if isinstance(p.script_args, tuple) else script_args
    # Preserve user details and additional LoRAs, replacing this adapter's tag.
    existing = re.sub(r"<lora:" + re.escape(name) + r":[^>]*>", "", existing).strip()
    p.prompt = "\n\n".join(part for part in (instruction, existing, tag) if part)
    p.extra_generation_params["H3 Pose transfer"] = "Picture 1: pose; Picture 2: subject"
    p.extra_generation_params["H3 Pose LoRA strength"] = float(lora_strength)
    p.extra_generation_params["H3 Pose canvas"] = canvas
    return p
