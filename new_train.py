from google.colab import drive
drive.mount('/content/drive')

!pip install -q -U ultralytics

import os, shutil, json, torch
from ultralytics import YOLO

BASE_DIR = '/content/drive/MyDrive/chicken_counter_new'
WEIGHTS_DIR = os.path.join(BASE_DIR, 'weights')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
for d in [BASE_DIR, WEIGHTS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))

import zipfile
DATA_ZIP = '/content/drive/MyDrive/yolo_dataset.zip'
with zipfile.ZipFile(DATA_ZIP) as z:
    z.extractall('/content/yolo_dataset')
DATA_YAML = '/content/yolo_dataset/data.yaml'
print(open(DATA_YAML).read())

MODELS = ['yolov8n', 'yolov8s', 'yolo11n', 'yolo11s']
trained_models = {}

for name in MODELS:
    model = YOLO(name + '.pt')
    model.train(
        data=DATA_YAML,
        epochs=120,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        patience=50,
        pretrained=True,
        project='/content/runs',
        name='count_' + name,
    )

    best = '/content/runs/count_' + name + '/weights/best.pt'
    dst = os.path.join(WEIGHTS_DIR, name + '_best.pt')
    shutil.copy(best, dst)
    trained_models[name] = dst
    print('SAVED ->', dst)

print(trained_models)

detector_metrics = {}
for name, w in trained_models.items():
    m = YOLO(w).val(data=DATA_YAML, split='test')
    detector_metrics[name] = {
        'model': name,
        'map50': float(m.box.map50),
        'map50_95': float(m.box.map),
        'f1': float(2 * m.box.mp * m.box.mr / (m.box.mp + m.box.mr + 1e-9)),
    }
    print(detector_metrics[name])

with open(os.path.join(RESULTS_DIR, 'detector_metrics.json'), 'w') as f:
    json.dump(detector_metrics, f)
print('metrics saved to Drive')
