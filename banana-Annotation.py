
#  Please upadate the code according to you local setup or Google Colab environment. 
# And make sure to have the required libraries installed.
# And mke sure you enter the correct path to the image directory.



# !pip install -q transformers torch accelerate pillow matplotlib

# ==========================================
# Florence-2 Banana Detection
# Single banana = individual count
# Banana bunch = ONE object
# YOLO annotation ready
# ==========================================

!pip install -q transformers torch accelerate pillow matplotlib

import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import matplotlib.pyplot as plt
import os
import shutil
from google.colab import files

# --------- DEVICE ---------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# --------- LOAD MODEL ---------
model_name = "microsoft/Florence-2-large"

processor = AutoProcessor.from_pretrained(
    model_name,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    attn_implementation="eager"
).to(device)

model.eval()

# --------- CONFIG ---------
IMAGE_DIR = "/content/img"
LABEL_DIR = "/content/yolo_labels_banana12"
VIS_DIR = "/content/annotated_banana12"

OBJECT_NAME = "banana"
CLASS_ID = 0

BANANA_BUNCH_THRESHOLD = 5   # 🔥 >= 5 bananas = bunch

os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# --------- HELPER FUNCTION ---------
def merge_all_boxes(boxes):
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return [[x1, y1, x2, y2]]

# --------- PROCESS IMAGES ---------
image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
]

for img_name in image_files:
    print(f"\nProcessing: {img_name}")

    img_path = os.path.join(IMAGE_DIR, img_name)
    image = Image.open(img_path).convert("RGB")
    img_w, img_h = image.size

    # --------- DETECTION ---------
    prompt = f"<OPEN_VOCABULARY_DETECTION> {OBJECT_NAME}"

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            use_cache=False
        )

    generated_text = processor.batch_decode(
        outputs, skip_special_tokens=False
    )[0]

    result = processor.post_process_generation(
        generated_text,
        task="<OPEN_VOCABULARY_DETECTION>",
        image_size=image.size
    )

    boxes = result["<OPEN_VOCABULARY_DETECTION>"]["bboxes"]
    raw_count = len(boxes)

    # --------- FINAL COUNT LOGIC ---------
    if raw_count == 0:
        FINAL_BOXES = []

    elif raw_count >= BANANA_BUNCH_THRESHOLD:
        # 🍌 DEFINITELY A BUNCH
        FINAL_BOXES = merge_all_boxes(boxes)

    else:
        # 🍌🍌 singles
        FINAL_BOXES = boxes

    boxes = FINAL_BOXES
    print(f"🍌 Raw detections: {raw_count} → Final Count: {len(boxes)}")

    # --------- SAVE YOLO LABEL ---------
    label_path = os.path.join(
        LABEL_DIR, os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_path, "w") as f:
        for x1, y1, x2, y2 in boxes:
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            width = (x2 - x1) / img_w
            height = (y2 - y1) / img_h

            f.write(
                f"{CLASS_ID} "
                f"{x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}\n"
            )

    # --------- VISUALIZATION ---------
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    ax.axis("off")

    for x1, y1, x2, y2 in boxes:
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=3
            )
        )

    ax.set_title(f"Banana Count: {len(boxes)}")

    vis_path = os.path.join(VIS_DIR, img_name)
    plt.savefig(vis_path, bbox_inches="tight", pad_inches=0)
    plt.close()

# --------- ZIP & DOWNLOAD ---------
if os.listdir(LABEL_DIR):
    shutil.make_archive("yolo_labels_banana", "zip", LABEL_DIR)
    files.download("yolo_labels_banana.zip")

if os.listdir(VIS_DIR):
    shutil.make_archive("annotated_banana", "zip", VIS_DIR)
    files.download("annotated_banana.zip")

print("\n🎉 DONE! Banana detection + counting is FIXED.")
