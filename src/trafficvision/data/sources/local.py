import json
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm
from .base import DatasetSource


class LocalDatasetSource(DatasetSource):
    def __init__(self, manifest, split, stride=1):
        self.path = Path(manifest)
        self.records = []
        videos = {}
        with self.path.open() as handle:
            for line in tqdm(handle, desc=f"Loading {split} manifest", unit="record", leave=False):
                row = json.loads(line)
                if row["split"] == split and (row["frame_id"] - 1) % stride == 0:
                    self.records.append(row)
                previous = videos.setdefault(row["video_id"], row["split"])
                if previous != row["split"]:
                    raise ValueError("Sequence leakage in manifest")
        if not self.records:
            raise ValueError(f"No records for split {split!r} in {manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.path.parent / record["image"]) as image:
            return image.convert("RGB"), record

    def iter_prefixes(self, limit):
        for index, record in enumerate(self.records):
            if record["frame_id"] <= limit:
                yield self[index]

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]
