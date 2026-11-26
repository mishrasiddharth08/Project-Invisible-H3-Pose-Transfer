"""Selected img2img script for the MiniMax H3 Image pose-transfer LoRA."""

import sys
from pathlib import Path

import gradio as gr
from modules import processing, scripts

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from h3_pose_transfer.backend import CANVAS_CHOICES, SUBJECT_CANVAS, prepare


INSTRUCTION = ("Edit Picture 2. Keep the same person, their facial features, hair, outfit, fabric colors, "
               "accessories and location from Picture 2. Adjust only their posture to the body diagram "
               "in Picture 1. Match its shoulder, elbow, wrist, hip, knee and ankle positions. Keep "
               "the original camera view and background of Picture 2.")


class Script(scripts.Script):
    def title(self):
        return "MiniMax H3 Pose Transfer"

    def show(self, is_img2img):
        return is_img2img

    def ui(self, is_img2img):
        gr.Markdown("Put the **pose** in img2img. Enable **ImageStitch Integrated** "
                    "and add one photo of the **subject and background**.")
        strength = gr.Slider(0.05, 2.0, value=1.0, step=0.05, label="Pose LoRA strength")
        canvas = gr.Radio(CANVAS_CHOICES, value=SUBJECT_CANVAS, label="Output size")
        recipe = gr.Checkbox(value=True, label="Use author's sampling settings (6 steps, CFG 1, LCM, Simple)")
        character = gr.Checkbox(value=False, label="Use character adapter face and body", info="Add an H3 Image character LoRA or LoKr tag and its trigger to the prompt.")
        return [strength, canvas, recipe, character]

    def run(self, p, strength=1.0, canvas=SUBJECT_CANVAS, recipe=True, character=False):
        p.h3_pose_character = bool(character)
        instruction = INSTRUCTION
        if character:
            instruction = ("Generate the prompted character with their own face, hair, and body proportions. Use the fabrics and outfit details in Picture 3, "
                           "accessories and location. Move the character into the pose in Picture 1.")
            p.extra_generation_params["H3 Pose face source"] = "Character adapter"
        prepare(p, instruction, lora_strength=strength, canvas=canvas)
        if recipe:
            p.steps = 6
            p.cfg_scale = 1.0
            p.sampler_name = "LCM"
            p.scheduler = "Simple"
        return processing.process_images(p)

class PreservePoseBackground(scripts.Script):
    create_group = False

    def title(self):
        return "H3 Pose background preservation"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if is_img2img else False

    def ui(self, is_img2img):
        return []

    def postprocess_image_after_composite(self, p, pp, *args):
        scene = getattr(p, "h3_pose_scene", None)
        if scene is None:
            return
        from h3_pose_transfer.pose import restore_scene
        if getattr(p, "h3_pose_character", False):
            pp.image = restore_scene(pp.image, *scene, copy_source_head=False)
        else:
            pp.image = restore_scene(pp.image, *scene)
        p.extra_generation_params["H3 Pose background restored"] = True
