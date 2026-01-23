# !pip install -q transformers torch accelerate pillow matplotlib

import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import matplotlib.pyplot as plt
import os
import shutil
from google.colab import files

# ---------------- DEVICE ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# ---------------- MODEL ----------------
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

# ---------------- PATHS ----------------
IMAGE_DIR = "/content/img3"                     # green orange images
LABEL_DIR = "/content/yolo_labels_green_orange"
VIS_DIR   = "/content/annotated_images_green_orange"

os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# ---------------- CONFIG ----------------
CLASS_ID = 0   # green orange class

OBJECT_PROMPT = (
    "each individual green orange fruit on the tree, "
    "separate bounding box for every fruit"
)

# ---------------- UTILS ----------------
def remove_cluster_boxes(boxes, img_w, img_h):
    """Remove very large boxes covering full clusters"""
    filtered = []
    img_area = img_w * img_h

    for x1, y1, x2, y2 in boxes:
        area = (x2 - x1) * (y2 - y1)
        if area / img_area < 0.35:   # threshold for cluster removal
            filtered.append([x1, y1, x2, y2])

    return filtered

# ---------------- PROCESS ----------------
image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".png", ".jpeg"))
]

for img_name in image_files:
    print(f"\nProcessing: {img_name}")

    img_path = os.path.join(IMAGE_DIR, img_name)

    try:
        image = Image.open(img_path).convert("RGB")
    except Exception as e:
        print("❌ Skipped image:", e)
        continue

    img_w, img_h = image.size

    # -------- PROMPT --------
    prompt = f"<OPEN_VOCABULARY_DETECTION> {OBJECT_PROMPT}"

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)

    # -------- INFERENCE --------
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

    # -------- FILTER CLUSTER BOXES --------
    boxes = remove_cluster_boxes(boxes, img_w, img_h)

    print(f"🍊 Green Orange Count:", len(boxes))

    # -------- SAVE YOLO LABELS --------
    label_path = os.path.join(
        LABEL_DIR, os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_path, "w") as f:
        for x1, y1, x2, y2 in boxes:
            xc = ((x1 + x2) / 2) / img_w
            yc = ((y1 + y2) / 2) / img_h
            w  = (x2 - x1) / img_w
            h  = (y2 - y1) / img_h

            f.write(
                f"{CLASS_ID} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n"
            )

    # -------- VISUALIZATION --------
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
                linewidth=2
            )
        )

    ax.set_title(f"Green Orange Count: {len(boxes)}")

    plt.savefig(
        os.path.join(VIS_DIR, img_name),
        bbox_inches="tight",
        pad_inches=0
    )
    plt.close()

# ---------------- ZIP & DOWNLOAD ----------------
shutil.make_archive("yolo_labels_green_orange", "zip", LABEL_DIR)
shutil.make_archive("annotated_images_green_orange", "zip", VIS_DIR)

files.download("yolo_labels_green_orange.zip")
files.download("annotated_images_green_orange.zip")

print("\n🎉 DONE! Green orange dataset generated successfully.")
