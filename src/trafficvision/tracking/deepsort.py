"""Class-specific DeepSORT association with one shared MobileNetV2 encoder."""

import numpy as np

from .base import Track


class DeepSORT:
    def __init__(self, confidence=0.25, device="cpu", **settings):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        from deep_sort_realtime.embedder.embedder_pytorch import MobileNetv2_Embedder

        self.backend = DeepSort
        self.settings = settings
        self.confidence = confidence
        self.encoder = MobileNetv2_Embedder(gpu=str(device).startswith("cuda"), half=False, bgr=True)
        self.reset()

    def reset(self):
        self.trackers = {}
        self.ids = {}

    def update(self, detections, frame=None):
        grouped, crops = {}, []
        for box, score, label in zip(detections["boxes"], detections["scores"], detections["labels"]):
            if float(score) < self.confidence:
                continue
            if frame is None:
                raise ValueError("DeepSORT requires a BGR frame for appearance features")
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = np.clip(np.asarray(box, dtype=float), 0, [width, height] * 2)
            if x2 <= x1 or y2 <= y1:
                continue
            label = int(label)
            if label not in self.trackers:
                self.trackers[label] = self.backend(embedder=None, **self.settings)
            raw = ([x1, y1, x2 - x1, y2 - y1], float(score), label)
            grouped.setdefault(label, []).append((len(crops), raw))
            crops.append(frame[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))])
        features = self.encoder.predict(crops) if crops else []
        output = []
        for label, tracker in self.trackers.items():
            group = grouped.get(label, [])
            tracks = tracker.update_tracks([r for _, r in group], embeds=[features[i] for i, _ in group])
            for track in tracks:
                if not track.is_confirmed() or track.time_since_update:
                    continue
                tid = self.ids.setdefault((label, track.track_id), len(self.ids) + 1)
                output.append(Track(tid, track.to_ltrb(), label, float(track.get_det_conf())))
        return output
