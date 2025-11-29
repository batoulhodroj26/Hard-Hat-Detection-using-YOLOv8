# Hard-Hat-Detection-using-YOLOv8
This project implements an object detection system to identify workers with and without hard hats in industrial environments. It uses YOLOv8, a state-of-the-art deep learning model for real-time object detection.
The system can be used for:

Workplace safety inspections

Monitoring compliance in construction or factory environments

Real-time detection using webcam or video footage

This project demonstrates the workflow of preparing data, training a YOLO model, and evaluating its performance.

Dataset

We use the Hard Hat Detection Dataset
 from Kaggle.

Images annotated with bounding boxes in Pascal VOC (.xml) format

Classes:

helmet

no_helmet (person without helmet)

Optionally: head (if simplified)

You can filter the dataset to detect helmet vs no helmet for simplicity.

Project Folder Structure
hardhat-project/
│── scripts/
│     ├── voc2yolo.py           # Converts XML annotations to YOLO format
│     ├── split_dataset.py      # Splits dataset into train/val
│     └── postprocess_person_nohelmet.py (optional)
│
│── data.yaml                   # YOLOv8 configuration file
│
│── data/
│     ├── images/
│     │     ├── train/
│     │     └── val/
│     └── labels/
│           ├── train/
│           └── val/
│
│── labels_raw/                 # YOLO label files before splitting
│
│── train.py                    # Python script to train YOLOv8 model

Setup Instructions

Clone the repository

git clone <your-repo-url>
cd hardhat-project


Install dependencies

pip install ultralytics
pip install opencv-python
pip install matplotlib


Prepare dataset

Place images in raw_images/

Place Pascal VOC annotations in annotations/

Convert XML to YOLO format

python scripts\scripts\scripts\voc2yolo.py --voc "path_to_annotations" --images "path_to_raw_images" --out "labels_raw"


Split dataset into train/validation

python scripts\scripts\scripts\split_dataset.py --images "path_to_raw_images" --labels "labels_raw" --out "data"


Update data.yaml

train: C:\hardhat-project\data\images\train
val: C:\hardhat-project\data\images\val

nc: 2
names: ["helmet", "no_helmet"]

Training

Run the YOLOv8 training script:

yolo detect train model=yolov8s.pt data=data.yaml epochs=30 imgsz=640


model: yolov8s.pt (pretrained small model for faster training)

epochs: number of training iterations

imgsz: input image size

After training, YOLO will save the results in:

C:\Users\admin\runs\detect\train

Evaluation

Check mAP, precision, recall metrics in training logs

Visualize predictions on validation images:

yolo detect predict model=runs\detect\train\weights\best.pt source=data/images/val


Optionally run real-time detection using webcam:

yolo detect predict model=runs\detect\train\weights\best.pt source=0

Bonus / Optional

Run real-time detection on video or webcam

Deploy the model using Streamlit or Gradio for interactive use

Add more classes (like head) for finer detection

Learning Outcomes

Understand object detection workflow

Learn data preprocessing for YOLO

Train and evaluate a YOLOv8 model

Gain hands-on experience with real-time detection

Understand real-world application of AI in workplace safety

References

YOLOv8: Ultralytics Documentation

Dataset: Hard Hat Detection Dataset on Kaggle
Make sure your project looks like this:

C:\hardhat-project
│── scripts/
│     ├── voc2yolo.py
│     ├── split_dataset.py
│     └── postprocess_person_nohelmet.py (optional)
│
│── data.yaml
│
│── data/
│     ├── images/
│     │     ├── train/
│     │     └── val/
│     └── labels/
│           ├── train/
│           └── val/
│
│── labels_raw/   # YOLO labels before split
│
│── train.py      # Training script

2️⃣ voc2yolo.py
import os
import argparse
import xml.etree.ElementTree as ET

def convert(xml_folder, img_folder, output_folder, classes):
    os.makedirs(output_folder, exist_ok=True)

    for xml_file in os.listdir(xml_folder):
        if not xml_file.endswith('.xml'):
            continue

        xml_path = os.path.join(xml_folder, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()

        image_name = root.find('filename').text
        img_path = os.path.join(img_folder, image_name)

        if not os.path.exists(img_path):
            print(f"Warning: Image not found for {xml_file}")
            continue

        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)

        yolo_lines = []

        for obj in root.iter("object"):
            class_name = obj.find("name").text
            if class_name not in classes:
                continue

            cls_id = classes.index(class_name)
            bbox = obj.find("bndbox")

            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)

            x_center = (xmin + xmax) / 2.0 / w
            y_center = (ymin + ymax) / 2.0 / h
            width = (xmax - xmin) / w
            height = (ymax - ymin) / h

            yolo_lines.append(f"{cls_id} {x_center} {y_center} {width} {height}")

        txt_name = xml_file.replace('.xml', '.txt')
        with open(os.path.join(output_folder, txt_name), "w") as f:
            f.write("\n".join(yolo_lines))

    print("YOLO conversion completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc", type=str, required=True)
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    classes = ["helmet", "no_helmet"]
    convert(args.voc, args.images, args.out, classes)

3️⃣ split_dataset.py
import os
import shutil
import argparse
import random

def split_dataset(images_folder, labels_folder, output_folder, split_ratio=0.8):
    train_img_dir = os.path.join(output_folder, "images/train")
    val_img_dir = os.path.join(output_folder, "images/val")
    train_label_dir = os.path.join(output_folder, "labels/train")
    val_label_dir = os.path.join(output_folder, "labels/val")

    for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
        os.makedirs(d, exist_ok=True)

    images = [f for f in os.listdir(images_folder) if f.endswith(('.jpg', '.png'))]
    random.shuffle(images)

    train_count = int(len(images) * split_ratio)
    train_images = images[:train_count]
    val_images = images[train_count:]

    for img_list, img_dest, label_dest in [
        (train_images, train_img_dir, train_label_dir),
        (val_images, val_img_dir, val_label_dir)
    ]:
        for img_file in img_list:
            # copy image
            shutil.copy2(os.path.join(images_folder, img_file), os.path.join(img_dest, img_file))
            # copy label
            label_file = img_file.rsplit('.',1)[0] + '.txt'
            shutil.copy2(os.path.join(labels_folder, label_file), os.path.join(label_dest, label_file))

    print("Dataset split completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    split_dataset(args.images, args.labels, args.out)

4️⃣ data.yaml
train: C:/hardhat-project/data/images/train
val: C:/hardhat-project/data/images/val

nc: 2
names: ["helmet", "no_helmet"]


⚠ Make sure to use forward slashes / in paths for YOLO.

5️⃣ train.py
from ultralytics import YOLO

# Initialize model (YOLOv8 small, pretrained)
model = YOLO("yolov8s.pt")

# Train the model
model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    device="cpu"  # Change to "0" if you have GPU
)

6️⃣ How to run in VS Code

Open C:\hardhat-project in VS Code

Open Terminal → New Terminal

Run the scripts in order:

Step 1 — Convert XML to YOLO
python scripts\voc2yolo.py --voc "C:\Users\admin\Downloads\archive (1)\annotations" --images "C:\Users\admin\Downloads\archive (1)\raw_images" --out "C:\hardhat-project\labels_raw"

Step 2 — Split dataset
python scripts\split_dataset.py --images "C:\Users\admin\Downloads\archive (1)\raw_images" --labels "C:\hardhat-project\labels_raw" --out "C:\hardhat-project\data"

Step 3 — Train YOLO
python train.py

7️⃣ Test / Predict

After training, test your model on validation images:

yolo detect predict model=runs/detect/train/weights/best.pt source=C:/hardhat-project/data/images/val


Or run real-time detection via webcam:

yolo detect predict model=runs/detect/train/weights/best.pt source=0

✅ All done!

Now your project is ready to run in VS Code.
