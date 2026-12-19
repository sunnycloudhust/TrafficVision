"""OC-SORT variant with the project's xyxy Kalman state and class-aware matching."""

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from .base import Track
from .sort import KalmanBox, iou_matrix


def center(box):
    return (box[..., :2] + box[..., 2:]) / 2


class ObservedBox(KalmanBox):
    def __init__(self, box, tid, label, score, step, delta):
        super().__init__(box, tid, label, score)
        self.history = deque([(step, box)], maxlen=delta + 1)
        self.velocity = None
        self.posterior = self.x.copy(), self.P.copy()
        self.streak = 1

    def observe(self, box, score, step, delta):
        last_step, last = self.history[-1]
        gap = step - last_step
        origin = next((b for t, b in self.history if t >= step - delta), last)
        motion = center(box) - center(origin)
        norm = np.linalg.norm(motion)
        self.velocity = motion / norm if norm > 1e-6 else None
        if gap > 1:
            # Rebuild the filter from its last observed posterior using virtual
            # observations. Never emit these interpolated positions as measurements.
            self.x, self.P = self.posterior
            for i in range(1, gap):
                self.predict()
                self.correct(last + (box - last) * (i / gap), score)
            self.predict()
        self.correct(box, score)
        self.posterior = self.x.copy(), self.P.copy()
        self.history.append((step, box))
        self.streak = self.streak + 1 if gap == 1 else 1


class OCSORT:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3, confidence=0.25, delta_t=3, inertia=0.2):
        if min_hits < 1 or max_age < 0 or delta_t < 1 or not 0 <= iou_threshold <= 1 or inertia < 0:
            raise ValueError("Invalid OC-SORT settings")
        self.max_age, self.min_hits = max_age, min_hits
        self.iou_threshold, self.confidence = iou_threshold, confidence
        self.delta, self.inertia = delta_t, inertia
        self.reset()

    def reset(self):
        self.tracks, self.next_id, self.step = [], 1, 0

    def update(self, detections, frame=None):
        self.step += 1
        boxes = np.asarray(detections["boxes"], dtype=float).reshape(-1, 4)
        scores = np.asarray(detections["scores"], dtype=float)
        labels = np.asarray(detections["labels"], dtype=int)
        keep = scores >= self.confidence
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        for track in self.tracks:
            track.predict()

        unmatched = list(self.tracks)
        remaining = list(range(len(boxes)))
        for recovery in (False, True):
            if not unmatched or not remaining:
                break
            anchors = [t.history[-1][1] if recovery else t.x[:4] for t in unmatched]
            overlap = iou_matrix(anchors, boxes[remaining])
            affinity = overlap.copy()
            if not recovery:
                for i, track in enumerate(unmatched):
                    if track.velocity is None:
                        continue
                    origin = next(
                        (b for t, b in track.history if t >= self.step - self.delta), track.history[-1][1]
                    )
                    direction = center(boxes[remaining]) - center(origin)
                    cosine = (direction @ track.velocity) / np.maximum(
                        np.linalg.norm(direction, axis=1), 1e-6
                    )
                    affinity[i] += self.inertia * scores[remaining] * np.arcsin(cosine.clip(-1, 1)) / np.pi
            same = np.array([t.label for t in unmatched])[:, None] == labels[remaining][None]
            valid = same & (overlap >= self.iou_threshold)
            rows, cols = linear_sum_assignment(np.where(valid, -affinity, 1e6))
            used = set()
            for i, j in zip(rows, cols):
                if valid[i, j]:
                    k = remaining[j]
                    unmatched[i].observe(boxes[k], scores[k], self.step, self.delta)
                    used.add(k)
            unmatched = [track for track in unmatched if track.age]
            remaining = [k for k in remaining if k not in used]
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        for k in remaining:
            self.tracks.append(
                ObservedBox(boxes[k], self.next_id, int(labels[k]), float(scores[k]), self.step, self.delta)
            )
            self.next_id += 1
        return [
            Track(t.id, t.history[-1][1].copy(), t.label, float(t.score))
            for t in self.tracks
            if t.age == 0 and (t.streak >= self.min_hits or self.step <= self.min_hits)
        ]
