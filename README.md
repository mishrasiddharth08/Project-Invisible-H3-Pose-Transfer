# MiniMax H3 Pose Transfer for Forge Neo

Move a subject into another picture’s pose while asking H3 to keep the subject’s original background. Results vary with pose, framing and body proportions.

## Install

1. Enable [Project Invisible MiniMax H3](https://github.com/mishrasiddharth08/Project-Invisible-H3-extension) and Forge's ImageStitch Integrated. Clone this repository into Forge's extensions folder, or extract the repository ZIP there.
2. Download [the pose LoRA](https://huggingface.co/supermansundies/Minimax-H3-Image-Pose-Transfer-Lora/resolve/47745121a0c8d51188f9899382d0781fa329774f/minimax-h3-image_pose-transfer_v2.safetensors) into Forge's `models/Lora`.
3. Create a `weights` folder inside this extension. Place [yolov8n-pose.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt), [yolov8n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt), and [yolo11x-pose.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-pose.pt) there. Restart Forge.

## Generate

1. Open **img2img** and select the **MiniMax-H3-Image** checkpoint. Select its 32B H3 text encoder and still-image VAE. On this machine, use the **INT4 ConvRot 32B encoder** and **minimax_h3_image_vae_fp16**. The installed H3 engine rejects the author’s NVFP4 AWQ encoder.
2. Put the **pose** in the main image box. Enable **ImageStitch Integrated** and add exactly one image of the **subject and background** to its gallery.
3. Under **Script**, select **MiniMax H3 Pose Transfer**. Leave the prompt empty or add details. Choose **Full size** in the H3 output controls to keep the selected canvas. Set batch size to 1 and click **Generate**.

The extension detects the joints in Picture 1 and draws a plain figure. H3 receives that diagram and the subject photo. The default **Subject (4 MP)** canvas keeps Picture 2's framing. Before saving, the extension restores the background outside the edited areas and places the original visible head at the new neck position. Previously hidden scenery and clothing around bent limbs are reconstructed. Use photos of one person with a clear face, shoulders and wrists. Include both full bodies for a leg pose.

On the Subject canvas, the extension copies the head from Picture 2, then enlarges the head by 18% and the shoes by 24%. For clearly visible full legs it measures the donor and output hip, knee and ankle locations, corrects the limb directions, then checks the resulting angles. These are estimates from a flat photograph. If a side-on skateboard is detected, the extension keeps its visible tips and wheels and reconstructs deck sections covered by the original shoes. The pose comparison uses YOLO11x-pose.

Both **Subject (4 MP)** and **Subject (16 MP)** keep subject framing and enable the same face and background restoration. The 16 MP choice keeps conditioning references at about 4 MP and outputs the largest grid-aligned canvas near or below 16 MP for that framing. It forces full H3 output for this job only. The legacy Pose and Forge canvas choices still use H3-generated face and background. The sampling preset uses six steps, CFG 1, LCM and Simple. The LoRA affects only the diffusion model. The CPU pose and segmentation steps use Ultralytics, OpenCV, NumPy and Pillow, present in the tested Forge environment. [Detector weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

## Character LoRAs and LoKrs

On the Subject canvas, enable **Use character adapter face and body** to generate the face and build using your character adapter. This mode separates the scene and clothing samples from Picture 2 before conditioning. Leave it off to copy Picture 2's face. Select a MiniMax H3 Image character LoRA or LoKr from Forge's LoRA browser and add its trigger word to the prompt. Both formats use Forge's usual `<lora:filename:0:0.85>` model-only tag. The pose LoRA is added separately by the extension. Compatibility depends on matching the H3 Image layers and tensor shapes.

## Research and compatibility

The original ComfyUI graph uses two photographs directly. It has no skeleton detector or extra speed LoRA. Its negative conditioning is zeroed. Forge uses its own conditioning and scheduler implementation, so matching settings do not establish pixel-for-pixel parity. The author reports that the adapter helped preserve likeness. [Published workflow](https://huggingface.co/supermansundies/Minimax-H3-Image-Pose-Transfer-Lora/blob/47745121a0c8d51188f9899382d0781fa329774f/minimax-image_pose-transfer_workflow.json) · [Author discussion](https://www.reddit.com/r/StableDiffusion/comments/1y50mmr/minimax_h3_image_pose_transfer_lora/)

The adapter contains 200 rank-32 targets covering attention and feed-forward layers in 50 blocks. The linked file is the original v2 weight by supermansundies, with SHA-256 `0bb3f6ffbe31acbf6f7ace31d3f6afac80df67a4f6ca1abdd322e433578a61de`. [Original model and terms](https://huggingface.co/supermansundies/Minimax-H3-Image-Pose-Transfer-Lora/tree/47745121a0c8d51188f9899382d0781fa329774f)

## Pavement contact test

The image-left toe is lowered locally toward the existing sole line. The shadow fades before the arch. The 4 MP test used seed 27431 with a [pose photo from MediaPipe](https://storage.googleapis.com/mediapipe-assets/pose.jpg) and [the skateboarder from torchvision](https://github.com/pytorch/vision/blob/main/gallery/assets/person1.jpg).
