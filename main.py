from dataclasses import dataclass
from typing import Iterable

import cv2
from ultralytics import YOLO


@dataclass
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    input_video: str = "sample.mp4"
    output_video: str = "output.mp4"
    conf_threshold: float = 0.4
    img_size: int = 640
    interesting_labels: Iterable[str] = (
        "person",
        "car",
        "truck",
        "bus",
        "horse",
        "sheep",
        "cow",
    )


def normalize_channels(frame):
    if frame is None:
        return None

    if frame.ndim == 2 or frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def paint_box_with_label(img, box_xyxy, class_name: str, score: float):
    coords = box_xyxy.detach().cpu().numpy().astype(int).tolist()
    x_min, y_min, x_max, y_max = coords

    caption = f"{class_name}: {score:.2f}"

    cv2.rectangle(
        img,
        (x_min, y_min),
        (x_max, y_max),
        (0, 200, 0),
        2,
    )

    (txt_w, txt_h), baseline = cv2.getTextSize(
        caption,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        1,
    )

    text_y_top = max(0, y_min - txt_h - baseline - 6)
    text_y_bottom = y_min

    cv2.rectangle(
        img,
        (x_min, text_y_top),
        (x_min + txt_w + 8, text_y_bottom),
        (0, 200, 0),
        thickness=-1,
    )

    cv2.putText(
        img,
        caption,
        (x_min + 4, text_y_bottom - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def init_video_streams(cfg: DetectionConfig):
    cap = cv2.VideoCapture(cfg.input_video)

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("failed")

    frame = normalize_channels(frame)
    h, w = frame.shape[:2]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        cfg.output_video,
        fourcc,
        fps,
        (w, h),
    )

    return cap, writer, frame


def run_detection(cfg: DetectionConfig):
    model = YOLO(cfg.model_path)

    cap, writer, frame = init_video_streams(cfg)

    try:
        while True:
            frame = normalize_channels(frame)

            results = model(
                frame,
                imgsz=cfg.img_size,
                conf=cfg.conf_threshold,
                verbose=False,
            )[0]

            boxes_xyxy = results.boxes.xyxy
            classes = results.boxes.cls
            scores = results.boxes.conf

            for box_xyxy, cls_id, score in zip(boxes_xyxy, classes, scores):
                cls_id_int = int(cls_id.item())
                score_float = float(score.item())
                label = model.names[cls_id_int]

                if label not in cfg.interesting_labels:
                    continue

                paint_box_with_label(frame, box_xyxy, label, score_float)

            writer.write(frame)

            cv2.imshow("Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in [27]:
                break

            ok, frame = cap.read()
            if not ok:
                break

    finally:
        pass


def main():
    config = DetectionConfig()
    run_detection(config)

main()
