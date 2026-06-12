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

BASE_DIR = '/content/drive/MyDrive/chicken_counter_new'
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
for d in [BASE_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

WEIGHTS_DIR = '/content/drive/MyDrive/chicken_counter_new/weights'
trained_models = {
    'yolov8n': f'{WEIGHTS_DIR}/yolov8n_best.pt',
    'yolov8s': f'{WEIGHTS_DIR}/yolov8s_best.pt',
    'yolo11n': f'{WEIGHTS_DIR}/yolo11n_best.pt',
    'yolo11s': f'{WEIGHTS_DIR}/yolo11s_best.pt',
}

DATA_ZIP = '/content/drive/MyDrive/yolo_dataset.zip'
if not os.path.exists('/content/yolo_dataset'):
    import zipfile
    with zipfile.ZipFile(DATA_ZIP) as _z:
        _z.extractall('/content/yolo_dataset')
DATA_YAML = '/content/yolo_dataset/data.yaml'

print('CUDA:', torch.cuda.is_available())
for k, v in trained_models.items():
    print(k, os.path.exists(v), v)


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

metrics_path = os.path.join(RESULTS_DIR, 'detector_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(detector_metrics, f)
print('saved to:', metrics_path)


class CentroidTracker:
    """Трекер по центроидам с учётом направления движения."""
    def __init__(
        self,
        frame_width,
        max_disappeared=6,
        max_backward=3,
        max_distance=70,
        exit_zone=35
    ):
        """Задаёт параметры трекера."""
        self.next_object_id = 0
        self.objects = {}
        self.boxes = {}
        self.disappeared = {}
        self.counted = set()
        self.frame_width = frame_width
        self.max_disappeared = max_disappeared
        self.max_backward = max_backward
        self.max_distance = max_distance
        self.exit_zone = exit_zone

    def register(self, centroid, bbox):
        """Регистрирует новый объект."""
        self.objects[self.next_object_id] = centroid
        self.boxes[self.next_object_id] = bbox
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        """Убирает объект из отслеживания."""
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.boxes:
            del self.boxes[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]

    def in_exit_zone(self, bbox):
        """Проверяет, находится ли объект в зоне выхода."""
        x1, y1, x2, y2 = bbox
        return x2 >= self.frame_width - self.exit_zone

    def update(self, detections):
        """Обновляет треки по детекциям текущего кадра."""
        matched_ids = set()

        if len(detections) == 0:
            for object_id in list(self.objects.keys()):
                last_box = self.boxes[object_id]
                if self.in_exit_zone(last_box):
                    self.deregister(object_id)
                    continue
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects, self.boxes, matched_ids

        if len(self.objects) == 0:
            for det in detections:
                self.register(det['centroid'], det['bbox'])
                matched_ids.add(self.next_object_id - 1)
            return self.objects, self.boxes, matched_ids

        object_ids = list(self.objects.keys())
        pairs = []
        for object_id in object_ids:
            ox, oy = self.objects[object_id]
            old_box = self.boxes[object_id]
            old_in_exit = self.in_exit_zone(old_box)
            for det_idx, det in enumerate(detections):
                nx, ny = det['centroid']
                new_box = det['bbox']
                new_in_exit = self.in_exit_zone(new_box)
                if nx < ox - self.max_backward:
                    continue
                dist = ((nx - ox) ** 2 + (ny - oy) ** 2) ** 0.5
                if dist > self.max_distance:
                    continue
                if old_in_exit and not new_in_exit:
                    continue
                pairs.append((dist, object_id, det_idx))

        pairs.sort(key=lambda x: x[0])
        used_ids = set()
        used_det = set()
        for dist, object_id, det_idx in pairs:
            if object_id in used_ids or det_idx in used_det:
                continue
            det = detections[det_idx]
            self.objects[object_id] = det['centroid']
            self.boxes[object_id] = det['bbox']
            self.disappeared[object_id] = 0
            used_ids.add(object_id)
            used_det.add(det_idx)
            matched_ids.add(object_id)

        for object_id in list(self.objects.keys()):
            if object_id in used_ids:
                continue
            old_box = self.boxes[object_id]
            if self.in_exit_zone(old_box):
                self.deregister(object_id)
                continue
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        for det_idx, det in enumerate(detections):
            if det_idx in used_det:
                continue
            self.register(det['centroid'], det['bbox'])
            matched_ids.add(self.next_object_id - 1)

        return self.objects, self.boxes, matched_ids


def run_yolo_counter_bytetrack(weights_path, video_path, output_path, x_line):
    """Считает объекты по линии с трекером ByteTrack."""
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(video_path)
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_video, (width, height))
    track_history = defaultdict(list)
    counted_ids = set()
    counter = 0
    frame_count = 0
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        result = model.track(
            frame, persist=True, tracker='bytetrack.yaml',
            conf=CONF, iou=IOU, classes=[0], verbose=False
        )[0]
        draw_frame = frame.copy()
        cv2.line(draw_frame, (x_line, 0), (x_line, height), (255, 0, 255), 2)
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().tolist()
            for box, track_id in zip(xyxy, ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                track_history[track_id].append((cx, cy))
                if len(track_history[track_id]) > 10:
                    track_history[track_id].pop(0)
                cv2.rectangle(draw_frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
                cv2.putText(draw_frame, 'ID ' + str(track_id), (x1, max(y1 - 6, 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                history = track_history[track_id]
                if len(history) >= 2 and track_id not in counted_ids:
                    prev_x = history[-2][0]
                    curr_x = history[-1][0]
                    if prev_x < x_line <= curr_x:
                        counter += 1
                        counted_ids.add(track_id)
        panel_w, panel_h, margin_r, margin_b = 170, 28, 10, 2
        panel_x2 = width - margin_r
        panel_y2 = height - margin_b
        panel_x1 = panel_x2 - panel_w
        panel_y1 = panel_y2 - panel_h
        overlay = draw_frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (15, 15, 15), -1)
        draw_frame = cv2.addWeighted(overlay, 0.72, draw_frame, 0.28, 0)
        cv2.putText(draw_frame, 'Count: ' + str(counter), (panel_x1 + 10, panel_y1 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(draw_frame)
    elapsed = time.time() - start_time
    cap.release()
    out.release()
    fps_proc = frame_count / elapsed if elapsed > 0 else 0.0
    return {'pred_count': counter, 'fps': fps_proc, 'output_video': output_path}


def run_yolo_counter_centroid(weights_path, video_path, output_path, x_line):
    """Считает объекты по линии с центроидным трекером."""
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(video_path)
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_video, (width, height))
    tracker = CentroidTracker(
        frame_width=width, max_disappeared=6, max_backward=3,
        max_distance=70, exit_zone=35
    )
    prev_positions = {}
    counter = 0
    frame_count = 0
    start_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        result = model.predict(frame, conf=CONF, iou=IOU, classes=[0], verbose=False)[0]
        detections = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            for box in xyxy:
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                detections.append({'bbox': (x1, y1, x2, y2), 'centroid': (cx, cy)})
        objects, boxes, matched_ids = tracker.update(detections)
        cv2.line(frame, (x_line, 0), (x_line, height), (255, 0, 255), 2)
        for object_id in matched_ids:
            if object_id not in objects or object_id not in boxes:
                continue
            cx, cy = objects[object_id]
            x1, y1, x2, y2 = boxes[object_id]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(frame, 'ID ' + str(object_id), (x1, max(y1 - 6, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            if object_id in prev_positions and object_id not in tracker.counted:
                prev_x = prev_positions[object_id][0]
                curr_x = cx
                if prev_x < x_line <= curr_x:
                    counter += 1
                    tracker.counted.add(object_id)
            prev_positions[object_id] = (cx, cy)
        panel_w, panel_h, margin_r, margin_b = 170, 28, 10, 2
        panel_x2 = width - margin_r
        panel_y2 = height - margin_b
        panel_x1 = panel_x2 - panel_w
        panel_y1 = panel_y2 - panel_h
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (15, 15, 15), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        cv2.putText(frame, 'Count: ' + str(counter), (panel_x1 + 10, panel_y1 + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)
    elapsed = time.time() - start_time
    cap.release()
    out.release()
    fps_proc = frame_count / elapsed if elapsed > 0 else 0.0
    return {'pred_count': counter, 'fps': fps_proc, 'output_video': output_path}

VIDEO_PATH = '/content/drive/MyDrive/chicken_counter_new/unseen_clip.mp4'
assert os.path.exists(VIDEO_PATH), 'Net fayla: ' + VIDEO_PATH
print('video:', VIDEO_PATH)

cap_tmp = cv2.VideoCapture(VIDEO_PATH)
video_width = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap_tmp.release()

x_line = int(video_width * 0.48)

CONF = 0.5
IOU = 0.5
print('w =', video_width, 'h =', video_height, 'x_line =', x_line, 'CONF =', CONF)

try:
    detector_metrics
except NameError:
    detector_metrics = {}

rows = []
for run_name, weights_path in trained_models.items():
    dm = detector_metrics.get(run_name, {})

    out_bt = os.path.join(RESULTS_DIR, f'{run_name}_bytetrack.mp4')
    info_bt = run_yolo_counter_bytetrack(weights_path, VIDEO_PATH, out_bt, x_line)
    rows.append({'model': run_name, 'tracker': 'ByteTrack',
                 'map50': dm.get('map50'),
                 'map50_95': dm.get('map50_95'),
                 'pred_count': info_bt['pred_count'], 'fps': info_bt['fps'],
                 'video': info_bt['output_video']})

    out_ct = os.path.join(RESULTS_DIR, f'{run_name}_centroid.mp4')
    info_ct = run_yolo_counter_centroid(weights_path, VIDEO_PATH, out_ct, x_line)
    rows.append({'model': run_name, 'tracker': 'Centroid',
                 'map50': dm.get('map50'),
                 'map50_95': dm.get('map50_95'),
                 'pred_count': info_ct['pred_count'], 'fps': info_ct['fps'],
                 'video': info_ct['output_video']})

df = pd.DataFrame(rows)

TRUE_COUNT = 21
df['count_accuracy'] = 1 - (df['pred_count'] - TRUE_COUNT).abs() / TRUE_COUNT

print(df[['model', 'tracker', 'map50', 'map50_95', 'fps', 'pred_count', 'count_accuracy']].to_string(index=False))

from google.colab import files as _files
for v in df['video']:
    print('download', v)
    _files.download(v)

model_order = ['yolov8n', 'yolov8s', 'yolo11n', 'yolo11s']
name_map = {'yolov8n': 'YOLOv8n', 'yolov8s': 'YOLOv8s', 'yolo11n': 'YOLO11n', 'yolo11s': 'YOLO11s'}

det_df = pd.DataFrame(detector_metrics.values()).copy()
det_df['model'] = pd.Categorical(det_df['model'], categories=model_order, ordered=True)
det_df = det_df.sort_values('model').reset_index(drop=True)
det_df['model_label'] = det_df['model'].astype(str).map(name_map)

fig, ax = plt.subplots(figsize=(11, 5))
x = list(range(len(det_df))); w = 0.42
b1 = ax.bar([i - w/2 for i in x], det_df['map50'], width=w, label='mAP50')
b2 = ax.bar([i + w/2 for i in x], det_df['map50_95'], width=w, label='mAP50-95')
ax.set_xticks(x); ax.set_xticklabels(det_df['model_label'])
ax.set_ylim(0, 1.05); ax.set_title('Detection Metrics by Model', fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.35); ax.set_axisbelow(True)
ax.bar_label(b1, labels=[f'{v:.3f}' for v in det_df['map50']], padding=3, fontsize=9)
ax.bar_label(b2, labels=[f'{v:.3f}' for v in det_df['map50_95']], padding=3, fontsize=9)
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'detector_metrics.png'), dpi=300, bbox_inches='tight')
plt.show()

fps_pivot = df.pivot(index='model', columns='tracker', values='fps').reindex(model_order)
fps_pivot.index = [name_map[m] for m in fps_pivot.index]
fig, ax = plt.subplots(figsize=(11, 5))
fps_pivot.plot(kind='bar', ax=ax, width=0.65)
ax.set_title('Processing Speed by Model and Tracker', fontweight='bold')
ax.set_ylabel('FPS'); ax.grid(axis='y', linestyle='--', alpha=0.35); ax.set_axisbelow(True)
for c in ax.containers:
    ax.bar_label(c, labels=[f'{h.get_height():.2f}' for h in c], padding=3, fontsize=9)
plt.xticks(rotation=0)
ax.legend(title='Tracker', loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'fps.png'), dpi=300, bbox_inches='tight')
plt.show()

ca_pivot = df.pivot(index='model', columns='tracker', values='count_accuracy').reindex(model_order)
ca_pivot.index = [name_map[m] for m in ca_pivot.index]
fig, ax = plt.subplots(figsize=(11, 5))
ca_pivot.plot(kind='bar', ax=ax, width=0.65)
ax.set_ylim(0, 1.05)
ax.set_ylabel('count accuracy'); ax.set_title('Count Accuracy (TRUE_COUNT = 21)', fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.35); ax.set_axisbelow(True)
for c in ax.containers:
    ax.bar_label(c, labels=[f'{h.get_height():.3f}' for h in c], padding=3, fontsize=9)
plt.xticks(rotation=0)
ax.legend(title='Tracker', loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'count_accuracy.png'), dpi=300, bbox_inches='tight')
plt.show()

pc_pivot = df.pivot(index='model', columns='tracker', values='pred_count').reindex(model_order)
pc_pivot.index = [name_map[m] for m in pc_pivot.index]
fig, ax = plt.subplots(figsize=(11, 5))
pc_pivot.plot(kind='bar', ax=ax, width=0.65)
ax.axhline(TRUE_COUNT, color='red', linestyle='--', label=f'true = {TRUE_COUNT}')
ax.set_ylabel('predicted count'); ax.set_title('Predicted Count vs True', fontweight='bold')
ax.grid(axis='y', linestyle='--', alpha=0.35); ax.set_axisbelow(True)
for c in ax.containers[:2]:
    ax.bar_label(c, labels=[f'{int(h.get_height())}' for h in c], padding=3, fontsize=9)
plt.xticks(rotation=0)
ax.legend(title='Tracker', loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'pred_count.png'), dpi=300, bbox_inches='tight')
plt.show()
