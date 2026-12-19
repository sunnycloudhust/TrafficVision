from ..geometry.coordinates import bottom_center
from ..speed.kalman_speed import KalmanSpeedEstimator, pixel_jacobian
from ..zones.zone_manager import ZoneManager


class DetectionTrackingPipeline:
    def __init__(self, detector, tracker, zones=None, homography=None, speed_config=None):
        self.detector, self.tracker = detector, tracker
        self.zones = zones or ZoneManager()
        self.homography = homography
        self.speed = KalmanSpeedEstimator(**(speed_config or {}))

    def process(self, image, timestamp, frame=None):
        detections = self.zones.detect(self.detector, image)
        return self.process_detections(detections, timestamp, frame)

    def process_detections(self, detections, timestamp, frame=None):
        tracks = self.tracker.update(detections, frame)
        self.speed.prune(timestamp)
        results = []
        for track in tracks:
            assigned = self.zones.assignments(track.box)
            world, kmh = None, None
            measure = any(z.measure_speed for z in assigned) if self.zones.zones else True
            if self.homography is not None and measure:
                try:
                    point = bottom_center(track.box)
                    world = self.homography.project(point)
                    kmh = self.speed.update(
                        track.track_id, world, timestamp, pixel_jacobian(self.homography, point)
                    )
                except ValueError:  # A horizon point is not a world observation.
                    self.speed.reset(track.track_id)
            else:
                self.speed.reset(track.track_id)
            results.append(dict(track=track, world=world, speed_kmh=kmh, zones=[z.name for z in assigned]))
        return results
