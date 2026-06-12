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

trained_models = {
    'yolov8n_carcass': os.path.join(WEIGHTS_DIR, 'yolov8n_carcass_best.pt'),
    'yolov8s_carcass': os.path.join(WEIGHTS_DIR, 'yolov8s_carcass_best.pt'),
    'yolo11n_carcass': os.path.join(WEIGHTS_DIR, 'yolo11n_carcass_best.pt'),
    'yolo11s_carcass': os.path.join(WEIGHTS_DIR, 'yolo11s_carcass_best.pt'),
}

metrics_path = os.path.join(RESULTS_DIR, "detector_metrics.json")
with open(metrics_path, "r") as f:
    detector_metrics = json.load(f)

print("models:", list(trained_models.keys()))
print("metrics:", detector_metrics)

VIDEO_PATH = '/content/test.mp4'
TRUE_COUNT = 12

uploaded = files.upload()
video_filename = list(uploaded.keys())[0]
VIDEO_PATH = f'/content/{video_filename}'
print('video:', VIDEO_PATH)

cap_tmp = cv2.VideoCapture(VIDEO_PATH)
video_width = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap_tmp.release()

x_line = int(video_width * 0.48)

print('video_width =', video_width)
print('video_height =', video_height)
print('x_line =', x_line)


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
            frame,
            persist=True,
            tracker='bytetrack.yaml',
            conf=0.5,
            iou=0.5,
            classes=[0],
            verbose=False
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

                cv2.putText(
                    draw_frame,
                    'ID ' + str(track_id),
                    (x1, max(y1 - 6, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                history = track_history[track_id]
                if len(history) >= 2 and track_id not in counted_ids:
                    prev_x = history[-2][0]
                    curr_x = history[-1][0]

                    if prev_x < x_line <= curr_x:
                        counter += 1
                        counted_ids.add(track_id)

        panel_w = 170
        panel_h = 28
        margin_r = 10
        margin_b = 2

        panel_x2 = width - margin_r
        panel_y2 = height - margin_b
        panel_x1 = panel_x2 - panel_w
        panel_y1 = panel_y2 - panel_h

        overlay = draw_frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (15, 15, 15), -1)
        draw_frame = cv2.addWeighted(overlay, 0.72, draw_frame, 0.28, 0)

        cv2.putText(
            draw_frame,
            'Count: ' + str(counter),
            (panel_x1 + 10, panel_y1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        out.write(draw_frame)

    elapsed = time.time() - start_time

    cap.release()
    out.release()

    fps_proc = frame_count / elapsed if elapsed > 0 else 0.0

    return {
        'pred_count': counter,
        'fps': fps_proc,
        'output_video': output_path
    }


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
        frame_width=width,
        max_disappeared=6,
        max_backward=3,
        max_distance=70,
        exit_zone=35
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

        result = model.predict(frame, conf=0.5, iou=0.5, classes=[0], verbose=False)[0]

        detections = []
        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            for box in xyxy:
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'centroid': (cx, cy)
                })

        objects, boxes, matched_ids = tracker.update(detections)

        cv2.line(frame, (x_line, 0), (x_line, height), (255, 0, 255), 2)

        for object_id in matched_ids:
            if object_id not in objects or object_id not in boxes:
                continue

            cx, cy = objects[object_id]
            x1, y1, x2, y2 = boxes[object_id]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)

            cv2.putText(
                frame,
                'ID ' + str(object_id),
                (x1, max(y1 - 6, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            if object_id in prev_positions and object_id not in tracker.counted:
                prev_x = prev_positions[object_id][0]
                curr_x = cx

                if prev_x < x_line <= curr_x:
                    counter += 1
                    tracker.counted.add(object_id)

            prev_positions[object_id] = (cx, cy)

        panel_w = 170
        panel_h = 28
        margin_r = 10
        margin_b = 2

        panel_x2 = width - margin_r
        panel_y2 = height - margin_b
        panel_x1 = panel_x2 - panel_w
        panel_y1 = panel_y2 - panel_h

        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), (15, 15, 15), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

        cv2.putText(
            frame,
            'Count: ' + str(counter),
            (panel_x1 + 10, panel_y1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        out.write(frame)

    elapsed = time.time() - start_time

    cap.release()
    out.release()

    fps_proc = frame_count / elapsed if elapsed > 0 else 0.0

    return {
        'pred_count': counter,
        'fps': fps_proc,
        'output_video': output_path
    }


def add_count_metrics(info, model_name, tracker_name, map50_value, map50_95_value):
    """Собирает метрики подсчёта в одну запись."""
    pred_count = info['pred_count']
    abs_error = abs(pred_count - TRUE_COUNT)
    count_accuracy = 1.0 - abs_error / TRUE_COUNT if TRUE_COUNT > 0 else 0.0

    return {
        'model': model_name,
        'tracker': tracker_name,
        'map50': map50_value,
        'map50_95': map50_95_value,
        'fps': info['fps'],
        'true_count': TRUE_COUNT,
        'pred_count': pred_count,
        'abs_error': abs_error,
        'count_accuracy': count_accuracy,
        'output_video': info['output_video']
    }

model_order = ['yolov8n_carcass', 'yolov8s_carcass', 'yolo11n_carcass', 'yolo11s_carcass']
model_name_map = {
    'yolov8n_carcass': 'YOLOv8n',
    'yolov8s_carcass': 'YOLOv8s',
    'yolo11n_carcass': 'YOLO11n',
    'yolo11s_carcass': 'YOLO11s',
}
tracker_order = ['bytetrack', 'centroid']
tracker_name_map = {'bytetrack': 'ByteTrack', 'centroid': 'Centroid'}

all_results = []

for run_name, weights_path in trained_models.items():
    map50 = detector_metrics[run_name]['map50']
    map50_95 = detector_metrics[run_name]['map50_95']

    out_bt = os.path.join(RESULTS_DIR, f'{run_name}_bytetrack.mp4')
    info_bt = run_yolo_counter_bytetrack(weights_path, VIDEO_PATH, out_bt, x_line)
    all_results.append(add_count_metrics(info_bt, run_name, 'bytetrack', map50, map50_95))

    out_ct = os.path.join(RESULTS_DIR, f'{run_name}_centroid.mp4')
    info_ct = run_yolo_counter_centroid(weights_path, VIDEO_PATH, out_ct, x_line)
    all_results.append(add_count_metrics(info_ct, run_name, 'centroid', map50, map50_95))

df = pd.DataFrame(all_results)
df['count_accuracy_pct'] = df['count_accuracy'] * 100
df['model_label'] = df['model'].map(model_name_map)
df['tracker_label'] = df['tracker'].map(tracker_name_map)

print(df[['model_label', 'tracker_label', 'map50', 'fps', 'pred_count', 'abs_error', 'count_accuracy_pct']])

os.makedirs(PLOTS_DIR, exist_ok=True)

plt.rcParams['figure.dpi'] = 120
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10


def style_axes(ax, title, ylabel, ylim=None):
    """Применяет единое оформление к осям графика."""
    ax.set_title(title, pad=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(ylim)

det_df = pd.DataFrame(detector_metrics.values()).copy()
det_df['model'] = pd.Categorical(det_df['model'], categories=model_order, ordered=True)
det_df = det_df.sort_values('model').reset_index(drop=True)
det_df['model_label'] = det_df['model'].astype(str).map(model_name_map).fillna(det_df['model'].astype(str))

fig, ax = plt.subplots(figsize=(11, 5))
x = list(range(len(det_df)))
w = 0.42

x1 = [i - w / 2 for i in x]
x2 = [i + w / 2 for i in x]

bars1 = ax.bar(x1, det_df['map50'], width=w, label='mAP50')
bars2 = ax.bar(x2, det_df['map50_95'], width=w, label='mAP50-95')

ax.set_xticks(x)
ax.set_xticklabels(det_df['model_label'])
style_axes(ax, 'Detection Metrics by Model', 'Score', ylim=(0, 1.05))

ax.legend(
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    frameon=False,
    borderaxespad=0.0
)

ax.bar_label(bars1, labels=[f'{v:.3f}' for v in det_df['map50']], padding=3, fontsize=9)
ax.bar_label(bars2, labels=[f'{v:.3f}' for v in det_df['map50_95']], padding=3, fontsize=9)

plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'detector_metrics.png'), dpi=300, bbox_inches='tight')
plt.show()

fps_pivot = df.pivot(index='model_label', columns='tracker_label', values='fps')
fps_pivot = fps_pivot.reindex([model_name_map[m] for m in model_order])
fps_pivot = fps_pivot[[tracker_name_map[t] for t in tracker_order]]

fig, ax = plt.subplots(figsize=(11, 5))
fps_pivot.plot(kind='bar', ax=ax, width=0.65)
style_axes(ax, 'Processing Speed by Model and Tracker', 'FPS')

ax.legend(
    title='Tracker',
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    frameon=False,
    borderaxespad=0.0
)

for container in ax.containers:
    labels = []
    for bar in container:
        h = bar.get_height()
        labels.append(f'{h:.2f}' if pd.notna(h) else '')
    ax.bar_label(container, labels=labels, padding=3, fontsize=9)

plt.xticks(rotation=0)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'fps.png'), dpi=300, bbox_inches='tight')
plt.show()

acc_pivot = df.pivot(index='model_label', columns='tracker_label', values='count_accuracy_pct')
acc_pivot = acc_pivot.reindex([model_name_map[m] for m in model_order])
acc_pivot = acc_pivot[[tracker_name_map[t] for t in tracker_order]]

fig, ax = plt.subplots(figsize=(11, 5))
acc_pivot.plot(kind='bar', ax=ax, width=0.65)
style_axes(ax, 'Count Accuracy by Model and Tracker', 'Accuracy, %', ylim=(0, 105))

ax.legend(
    title='Tracker',
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    frameon=False,
    borderaxespad=0.0
)

for container in ax.containers:
    labels = []
    for bar in container:
        h = bar.get_height()
        labels.append(f'{h:.1f}%' if pd.notna(h) else '')
    ax.bar_label(container, labels=labels, padding=3, fontsize=9)

plt.xticks(rotation=0)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'count_accuracy.png'), dpi=300, bbox_inches='tight')
plt.show()

pred_pivot = df.pivot(index='model_label', columns='tracker_label', values='pred_count')
pred_pivot = pred_pivot.reindex([model_name_map[m] for m in model_order])
pred_pivot = pred_pivot[[tracker_name_map[t] for t in tracker_order]]

fig, ax = plt.subplots(figsize=(11, 5))
pred_pivot.plot(kind='bar', ax=ax, width=0.65)
ax.axhline(TRUE_COUNT, color='red', linestyle='--', linewidth=1.5, label='True Count')
style_axes(ax, 'Predicted Count by Model and Tracker', 'Objects')

ax.legend(
    title='Tracker',
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    frameon=False,
    borderaxespad=0.0
)

for container in ax.containers:
    labels = []
    for bar in container:
        h = bar.get_height()
        labels.append(f'{h:.0f}' if pd.notna(h) else '')
    ax.bar_label(container, labels=labels, padding=3, fontsize=9)

plt.xticks(rotation=0)
plt.tight_layout(rect=[0, 0, 0.86, 1])
plt.savefig(os.path.join(PLOTS_DIR, 'pred_count.png'), dpi=300, bbox_inches='tight')
plt.show()

print('plots saved to:', PLOTS_DIR)
