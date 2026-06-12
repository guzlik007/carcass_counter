from google.colab import drive
drive.mount('/content/drive')

!pip install -q ultralytics

import os
import json
import shutil
import time
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import torch

from google.colab import files
from ultralytics import YOLO

BASE_DIR = '/content/drive/MyDrive/chicken_counter_project'
DATA_DIR = os.path.join(BASE_DIR, 'data')
RUNS_DIR = os.path.join(BASE_DIR, 'runs')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
VIDEOS_DIR = os.path.join(BASE_DIR, 'videos')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

for d in [BASE_DIR, DATA_DIR, RUNS_DIR, RESULTS_DIR, WEIGHTS_DIR, VIDEOS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('BASE_DIR:', BASE_DIR)

uploaded = files.upload()

!rm -rf /content/work /content/datasets

!mkdir -p /content/work
!mkdir -p /content/datasets/chicken/images/train
!mkdir -p /content/datasets/chicken/images/val
!mkdir -p /content/datasets/chicken/images/test
!mkdir -p /content/datasets/chicken/labels/train
!mkdir -p /content/datasets/chicken/labels/val
!mkdir -p /content/datasets/chicken/labels/test

!unzip -q /content/train_frames.zip -d /content/work/
!unzip -q /content/val_frames.zip -d /content/work/
!unzip -q /content/test_frames.zip -d /content/work/

!unzip -q /content/yolo_train_1_77.zip -d /content/work/train_labels
!unzip -q /content/yolo_val_1_22.zip -d /content/work/val_labels
!unzip -q /content/yolo_test_1_19.zip -d /content/work/test_labels

!cp /content/work/train_frames/*.jpg /content/datasets/chicken/images/train/
!cp /content/work/val_frames/*.jpg /content/datasets/chicken/images/val/
!cp /content/work/test_frames/*.jpg /content/datasets/chicken/images/test/

!cp /content/work/train_labels/obj_train_data/*.txt /content/datasets/chicken/labels/train/
!cp /content/work/val_labels/obj_Validation_data/*.txt /content/datasets/chicken/labels/val/
!cp /content/work/test_labels/obj_Test_data/*.txt /content/datasets/chicken/labels/test/

for split in ['train', 'val', 'test']:
    img_dir = f'/content/datasets/chicken/images/{split}'
    lbl_dir = f'/content/datasets/chicken/labels/{split}'
    print(split)
    print('images:', len(os.listdir(img_dir)))
    print('labels:', len(os.listdir(lbl_dir)))
    print('-' * 20)

yaml_text = '''
path: /content/datasets/chicken
train: images/train
val: images/val
test: images/test

names:
  0: carcass
'''

with open('/content/datasets/chicken/dataset.yaml', 'w', encoding='utf-8') as f:
    f.write(yaml_text)

print(open('/content/datasets/chicken/dataset.yaml', 'r', encoding='utf-8').read())

DATA_YAML = '/content/datasets/chicken/dataset.yaml'


def train_model(model_name, run_name):
    """Обучает модель и сохраняет лучшие веса."""
    model = YOLO(model_name)

    model.train(
        data=DATA_YAML,
        epochs=120,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        project=RUNS_DIR,
        name=run_name,
        pretrained=True,
        patience=50,
    )

    best_path = os.path.join(RUNS_DIR, run_name, 'weights', 'best.pt')
    saved_best = os.path.join(WEIGHTS_DIR, run_name + '_best.pt')
    shutil.copy(best_path, saved_best)

    return saved_best

MODEL_SPECS = [
    ('yolov8n.pt', 'yolov8n_carcass'),
    ('yolov8s.pt', 'yolov8s_carcass'),
    ('yolo11n.pt', 'yolo11n_carcass'),
    ('yolo11s.pt', 'yolo11s_carcass')
]

trained_models = {}

for model_name, run_name in MODEL_SPECS:
    best_path = train_model(model_name, run_name)
    trained_models[run_name] = best_path
    print(run_name, '->', best_path)


def eval_detector(weights_path, model_tag):
    """Считает детекционные метрики на тестовом сплите."""
    model = YOLO(weights_path)
    metrics = model.val(
        data=DATA_YAML,
        split='test'
    )

    return {
        'model': model_tag,
        'map50': float(metrics.box.map50),
        'map50_95': float(metrics.box.map),
        'f1': float(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr + 1e-9))
    }

detector_metrics = {}

for run_name, weights_path in trained_models.items():
    detector_metrics[run_name] = eval_detector(weights_path, run_name)
    print(detector_metrics[run_name])

import json

metrics_path = os.path.join(RESULTS_DIR, 'detector_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(detector_metrics, f)

print('saved to:', metrics_path)
