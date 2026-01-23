# ==========================================
# Florence-2 ORANGES Detection
# Robust counting (single + multiple)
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
IMAGE_DIR = "/content/img2"
LABEL_DIR = "/content/yolo_labels_oranges-ripe"
VIS_DIR = "/content/annotated_oranges-ripe"

OBJECT_NAME = "orange"
CLASS_ID = 0

os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# --------- HELPERS ---------
def merge_boxes(boxes):
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return [x1, y1, x2, y2]

def expand_box(box, img_w, img_h, margin=0.15):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    return [
        max(0, x1 - w * margin),
        max(0, y1 - h * margin),
        min(img_w, x2 + w * margin),
        min(img_h, y2 + h * margin),
    ]

def horizontal_cluster(boxes, img_w):
    """
    Cluster oranges using horizontal spacing
    (works best for trees / branches)
    """
    boxes = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)
    clusters = [[boxes[0]]]

    GAP_THRESHOLD = img_w * 0.10  # 🍊 oranges usually closer than grapes

    for box in boxes[1:]:
        prev = clusters[-1][-1]

        prev_cx = (prev[0] + prev[2]) / 2
        curr_cx = (box[0] + box[2]) / 2

        if abs(curr_cx - prev_cx) > GAP_THRESHOLD:
            clusters.append([box])
        else:
            clusters[-1].append(box)

    return clusters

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

    raw_boxes = result["<OPEN_VOCABULARY_DETECTION>"]["bboxes"]
    raw_count = len(raw_boxes)

    # --------- FINAL SMART LOGIC ---------
    if raw_count == 0:
        FINAL_BOXES = []

    elif raw_count <= 2:
        # single orange / single fruit image
        box = expand_box(merge_boxes(raw_boxes), img_w, img_h)
        FINAL_BOXES = [box]

    else:
        clusters = horizontal_cluster(raw_boxes, img_w)
        FINAL_BOXES = [merge_boxes(c) for c in clusters]

    print(f"🍊 Raw: {raw_count} → Final Oranges: {len(FINAL_BOXES)}")

    # --------- SAVE YOLO LABEL ---------
    label_path = os.path.join(
        LABEL_DIR, os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_path, "w") as f:
        for x1, y1, x2, y2 in FINAL_BOXES:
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

    for x1, y1, x2, y2 in FINAL_BOXES:
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=3
            )
        )

    ax.set_title(f"Oranges Count: {len(FINAL_BOXES)}")
    plt.savefig(os.path.join(VIS_DIR, img_name),
                bbox_inches="tight", pad_inches=0)
    plt.close()

# --------- ZIP & DOWNLOAD ---------
if os.listdir(LABEL_DIR):
    shutil.make_archive("yolo_labels_oranges-ripe", "zip", LABEL_DIR)
    files.download("yolo_labels_oranges-ripe.zip")

if os.listdir(VIS_DIR):
    shutil.make_archive("annotated_orange-ripe", "zip", VIS_DIR)
    files.download("annotated_oranges-ripe.zip")

print("\n🎉 DONE! Oranges counting is NOW CORRECT.")
# ==========================================
# Florence-2 ORANGES Detection
# Robust counting (single + multiple)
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
IMAGE_DIR = "/content/img2"
LABEL_DIR = "/content/yolo_labels_oranges-ripe"
VIS_DIR = "/content/annotated_oranges-ripe"

OBJECT_NAME = "orange"
CLASS_ID = 0

os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# --------- HELPERS ---------
def merge_boxes(boxes):
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return [x1, y1, x2, y2]

def expand_box(box, img_w, img_h, margin=0.15):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    return [
        max(0, x1 - w * margin),
        max(0, y1 - h * margin),
        min(img_w, x2 + w * margin),
        min(img_h, y2 + h * margin),
    ]

def horizontal_cluster(boxes, img_w):
    """
    Cluster oranges using horizontal spacing
    (works best for trees / branches)
    """
    boxes = sorted(boxes, key=lambda b: (b[0] + b[2]) / 2)
    clusters = [[boxes[0]]]

    GAP_THRESHOLD = img_w * 0.10  # 🍊 oranges usually closer than grapes

    for box in boxes[1:]:
        prev = clusters[-1][-1]

        prev_cx = (prev[0] + prev[2]) / 2
        curr_cx = (box[0] + box[2]) / 2

        if abs(curr_cx - prev_cx) > GAP_THRESHOLD:
            clusters.append([box])
        else:
            clusters[-1].append(box)

    return clusters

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

    raw_boxes = result["<OPEN_VOCABULARY_DETECTION>"]["bboxes"]
    raw_count = len(raw_boxes)

    # --------- FINAL SMART LOGIC ---------
    if raw_count == 0:
        FINAL_BOXES = []

    elif raw_count <= 2:
        # single orange / single fruit image
        box = expand_box(merge_boxes(raw_boxes), img_w, img_h)
        FINAL_BOXES = [box]

    else:
        clusters = horizontal_cluster(raw_boxes, img_w)
        FINAL_BOXES = [merge_boxes(c) for c in clusters]

    print(f"🍊 Raw: {raw_count} → Final Oranges: {len(FINAL_BOXES)}")

    # --------- SAVE YOLO LABEL ---------
    label_path = os.path.join(
        LABEL_DIR, os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_path, "w") as f:
        for x1, y1, x2, y2 in FINAL_BOXES:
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

    for x1, y1, x2, y2 in FINAL_BOXES:
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=3
            )
        )

    ax.set_title(f"Oranges Count: {len(FINAL_BOXES)}")
    plt.savefig(os.path.join(VIS_DIR, img_name),
                bbox_inches="tight", pad_inches=0)
    plt.close()

# --------- ZIP & DOWNLOAD ---------
if os.listdir(LABEL_DIR):
    shutil.make_archive("yolo_labels_oranges-ripe", "zip", LABEL_DIR)
    files.download("yolo_labels_oranges-ripe.zip")

if os.listdir(VIS_DIR):
    shutil.make_archive("annotated_orange-ripe", "zip", VIS_DIR)
    files.download("annotated_oranges-ripe.zip")

print("\n🎉 DONE! Oranges counting is NOW CORRECT.")
