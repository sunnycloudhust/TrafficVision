# TrafficVision — Deep Learning course project

Pipeline modular: **UA-DETRAC → detector → tracker → polygon zones → homography → speed → MP4/CSV/JSON**.

## Quy trình so sánh cho đồ án

Chạy từ thư mục gốc sau khi cài dependency và chuẩn bị manifest. Train, đánh giá và demo tự chọn CUDA khi PyTorch nhận GPU CUDA, nếu không sẽ dùng CPU. Có thể thêm `--device cpu` để ép chạy CPU. Ba kiến trúc mới là các bản gọn dùng CNN chung ở stride 8/16/32 và các thành phần Torchvision. RetinaNet và FCOS có FPN, SSD dùng trực tiếp các feature map và ảnh vuông 512. Cả ba khởi tạo ngẫu nhiên và che vùng ignore lúc train như YOLO, giữ lại bbox dương.

### Vai trò từng lệnh

| Lệnh | Chức năng |
|---|---|
| `scripts/train.py` | Train tuần tự các run đã chọn. Nếu đã có checkpoint, tiếp tục đến tổng số epoch yêu cầu. Mỗi run tự lưu biểu đồ và bảng lịch sử sau khi train xong. |
| `scripts/run_trafficvision.py train` | Train một cấu hình, cho phép chỉ định checkpoint bằng `--resume`. |
| `scripts/evaluate_all_detectors.py` | Chỉ suy luận và chấm detection, tracking, tốc độ trên cùng split. Gọi `track-dataset` rồi `compare_runs.py`. Không nhận `--train`, `--epochs` hay `--resume`. |

### Train tuần tự theo cấu hình

Kích hoạt môi trường Python của project rồi chạy từ thư mục gốc.

```bash
./scripts/train.sh --dry-run                  # xem số epoch đã hoàn thành của từng model
./scripts/train.sh                            # chạy toàn bộ run theo thứ tự đăng ký
./scripts/train.sh fcos_scratch rtdetr_scratch # chỉ chạy hai model theo thứ tự này
./scripts/train.sh yolo                       # chạy sáu biến thể YOLO
```

Script đọc `training.epochs` từ YAML sau khi áp dụng kế thừa. Terminal hiện `[SKIP]` khi đủ epoch và có `best.pt`, `[RESUME]` khi có checkpoint tiếp tục được, và `[START]` khi bắt đầu run mới. Với YOLO cũ có `last.pt` đã loại optimizer, script đọc epoch từ `results.csv` cùng run để nhận biết lượt đã hoàn thành. Nếu train lỗi, script báo tên model rồi dừng. Chạy lại cùng lệnh để tiếp tục.

### Sáu biến thể YOLO

Nhóm `yolo` gồm YOLOv5nu, YOLOv8n, YOLOv8s, YOLOv9t, YOLOv10n và YOLO11n. Có thể thay `yolo` bằng một hoặc nhiều tên `yolov5nu yolov8n yolov8s yolov9t yolov10n yolo11n`. Hai bản v8 cho phép so sánh kích cỡ n và s trong cùng họ. Mỗi cấu hình kế thừa `yolov8_baseline.yaml` với ảnh 640, batch 16, train stride 5 và validation stride 10. Mỗi model có thư mục `outputs/<tên>/train/weights/` riêng. Dữ liệu export dùng chung ở `outputs/yolo_datasets/` theo nội dung manifest và cấu hình lấy mẫu.

```bash
# 1. Train hoặc tiếp tục cả sáu đến tổng cộng 20 epoch cho mỗi model.
python scripts/train.py --models yolo --epochs 20

# 2. Đánh giá sáu best.pt đã fine-tune. Thiếu model được yêu cầu thì báo lỗi.
python scripts/evaluate_all_detectors.py --models yolo --split val --tracker bytetrack

# 3. Tùy chọn chấm sáu trọng số COCO gốc mà không cần train.
python scripts/evaluate_all_detectors.py --models yolo_coco --split val
```

Ultralytics tải trọng số khởi tạo khi chưa có trên máy. Nhóm COCO dùng ánh xạ car, bus và truck sang others, thiếu van. Kết quả riêng của nhóm này ở thư mục con `coco/`. Ghi rõ giới hạn ánh xạ khi báo cáo.

### Tiếp tục các lượt cũ

Run `yolov8n` bắt đầu từ trọng số COCO `yolov8n.pt` và lưu vào `outputs/yolov8n`. Nếu đã có `last.pt` hoặc `resume.pt` ở đó, `train.py` sẽ tiếp tục run này. Dùng `yolov8_finetuned` khi cần đánh giá checkpoint cũ trong `outputs/yolov8`.

```bash
python scripts/train.py --models yolov8n --epochs 20
python scripts/evaluate_all_detectors.py --models yolov8_finetuned yolov8n --split val

# Tiếp tục Faster R-CNN từ last.pt đến tổng cộng 30 epoch.
python scripts/run_trafficvision.py train --config configs/experiments/faster_rcnn_scratch.yaml \
  --resume --epochs 30

# Train các detector khác rồi đánh giá ở bước riêng.
python scripts/train.py --models retinanet_scratch fcos_scratch ssd_scratch --epochs 20
python scripts/evaluate_all_detectors.py --split val --frames-per-video 100
python scripts/evaluate_all_detectors.py --split test --tracker bytetrack
```

- `train.py` yêu cầu `--models`. Lệnh train riêng có thể dùng `--resume` hoặc `--resume <đường_dẫn>`. `--epochs` là tổng số epoch, bao gồm phần đã hoàn thành.
- Model PyTorch lưu `outputs/<model>/last.pt` gồm optimizer, scheduler, epoch và RNG. `best.pt` dựa trên mAP50–95 validation. Khi tiếp tục run cũ từng giới hạn số batch, hệ thống chấm lại best cũ trên tập validation mới. Không thể khôi phục những epoch cũ đã mất checkpoint.
- Các lượt YOLO mới giữ thêm `resume.pt` trước khi Ultralytics loại optimizer lúc kết thúc. Nếu checkpoint cũ đã mất optimizer, chỉ dùng để suy luận hoặc khởi tạo một lần fine-tune mới ở thư mục khác. YOLO chọn best bằng mAP50–95 của validator native trên ảnh export. Báo cáo cuối chạy lại evaluator chung trên ảnh gốc.
- Mặc định validation trong train dùng các frame 1, 11, 21… của từng video (`data.validation_stride`). YOLO dùng `yolo_stride` cho train và chỉ export các split trong `yolo_splits`. Tensor, kích thước ảnh, pretrained, số bước và batch size có thể khác theo cấu hình. Nêu rõ ngân sách train và loại khởi tạo khi phân tích kết quả.
- Có thể truyền `--dataset-config configs/evaluation/ua_detrac.yaml` hoặc YAML chung có khóa `data` cho nguồn khác. Với Colab, giữ thư mục output trên ổ bền vững để resume sau khi runtime bị xóa.

### Đọc kết quả

Kết quả ở `outputs/evaluation/<split>/<tracker>/<full hoặc first_N>/<proxy hoặc measured>/comparison.csv`. Mỗi model có thêm `.metrics.json`, file dự đoán CSV/JSON, nhãn `.gt.jsonl` và cặp tốc độ `.speed.csv`. Script luôn tính lại. Chỉ các checkpoint đã có được chấm mặc định. Chỉ định `--models` để yêu cầu đủ model. Baseline `yolov8_coco` cần chọn tường minh.

| Nhóm | Cột chính | Cách đọc |
|---|---|---|
| Detection | map, map_50, map_75, map_small, precision, recall | COCO AP, P/R ở confidence 0.25 và IoU 0.5. AP theo lớp trong JSON. Giá trị -1 là không đủ mẫu. |
| Tracking | HOTA, IDF1, MOTA, ID_switches, fragments | TrackEval theo lớp. Tracker được reset ở đầu video, cập nhật rỗng khi thiếu frame. |
| Tốc độ | speed_mae, speed_rmse, speed_mape, speed_coverage | MAE và RMSE theo km/h, MAPE theo % loại tốc độ tham chiếu bằng 0. Coverage là tỷ lệ quan sát tham chiếu có dự đoán ghép được. |
| So sánh tốc độ | common_speed_observations, common_speed_mae, common_speed_rmse, common_speed_mape | Chỉ dùng cùng xe, cùng video, cùng frame ghép được ở tất cả model. Nếu giao rỗng thì không báo sai số chung. |
| Hiệu năng | prediction_fps, latency_ms, parameter_count, gpu_peak_memory_bytes | FPS đo riêng detector. Đo trên cùng thiết bị. |

Mỗi frame chỉ chạy detector một lần cho cả ba nhóm. Kiểm tra mã băm của danh sách frame và nhãn trước khi ghép báo cáo. So sánh các detector với cùng tracker trước, sau đó có thể chạy lại với `--tracker sort` hoặc `--tracker botsort`. Không dùng số liệu cũ trong `outputs/evaluation/detection_comparison.csv` để xếp hạng chung.

**Độ tin cậy của tốc độ.** Mặc định `trajectory_proxy` ước tính tham chiếu từ độ dịch chuyển đáy giữa bbox nhãn ở hai đầu cửa sổ 0,8 giây trên mặt đường. Chỉ dùng quỹ đạo nhãn liên tục. Dự đoán và tham chiếu cùng phụ thuộc homography nên sai số này không xác nhận độ chính xác tốc độ thực tế. Không tự coi trường speed trong XML là km/h.

Khi có tốc độ đo độc lập, thêm `--speed-gt measurements.csv`. CSV có header `video_id,frame_id,track_id,gt_kmh`, mỗi dòng dùng ID nhãn gốc. Ghép một-một bằng Hungarian theo lớp và IoU ≥ 0.5 tại cùng frame. Nếu thiếu camera hoặc không có cặp hợp lệ, metric tương ứng để trống. Để kiểm tra hiệu chuẩn, truyền `--check-points check.json` cho `scripts/calibrate_camera.py` với các mảng `image_points` và `world_points` độc lập với điểm fit. Xem `calibration.holdout` trong YAML xuất ra.

## 1. Cài đặt và chạy ngay

Python **3.10–3.12**. Dùng môi trường Python có đủ các dependency bên dưới.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CPU; với GPU hãy chọn torch/torchvision tương thích CUDA trước.
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[train,tracking-eval,dev]"
# Ultralytics có thể cài opencv-python; cài contrib cuối để Selective Search có ximgproc.
python -m pip install --force-reinstall --no-deps opencv-contrib-python-headless==4.10.0.84

python scripts/run_trafficvision.py --help
python -m pytest -q
```

`requirements.txt` cài project cùng các dependency cho train, tracking evaluation và phát triển. Với GPU, hãy cài PyTorch/Torchvision tương thích CUDA trước. Thiết lập trên Colab xem [docs/COLAB.md](docs/COLAB.md).

## 2. Phase 1 — Chuẩn bị UA-DETRAC

Tải ảnh và XML từ [trang tác giả](https://sites.google.com/view/daweidu/projects/ua-detrac) vào ổ runtime, ví dụ `/content/ua_detrac_raw`.

```bash
python scripts/prepare_ua_detrac.py \
  --images /content/ua_detrac_raw/images \
  --annotations /content/ua_detrac_raw/annotations \
  --output data/ua_detrac --seed 42 --shard-size 500
```

Script dò thư mục ảnh chứa tên sequence (`MVI_...`), nhận `img00001.jpg` hoặc `00001.jpg`, parse XML và kiểm tra thiếu/ảnh trùng. Đầu ra:

| File | Vai trò |
|---|---|
| `frames.jsonl` | Manifest local: ảnh, boxes, labels, track IDs, ignored regions |
| `splits.json` | Danh sách video train/val/test; mặc định 70/15/15 theo seed |
| `train-*.tar`, `val-*.tar`, `test-*.tar` | Shard gồm cặp ảnh JPEG và annotation JSON liên tiếp |
| `shards.json` | URL, SHA256, dung lượng, split và số sample của từng shard |

Để giữ official test riêng, tự tạo `splits.json` rồi truyền `--splits path/to/splits.json`. Mọi XML đầu vào phải được bao phủ đúng một lần. Mặc định cần đủ video để cả ba split không rỗng. Không chia frame cùng video vào các split khác nhau.

Class mapping chung: `background=0`, **`car=1, bus=2, van=3, others=4`**. YOLO export đổi sang 0–3. Loại xe lạ gây lỗi để nhóm quyết định mapping; không tự đoán `truck` trong annotation thành class khác. Frame index XML giữ one-based; bbox từ continuous `left,top,width,height` đổi sang `xyxy`, không tự trừ 1 pixel. Cần overlay một số frame thật để xác nhận convention của nguồn tải.

### Remote-first

Bước 3 trong [notebook Colab](notebooks/colab_parallel_train.ipynb) tạo `shards.remote.json` trỏ tới các shard đã có trên Hugging Face. Để đọc các shard này, cấu hình `configs/data/ua_detrac.yaml` như sau.

```yaml
data:
  source: huggingface  # hoặc cloud cho HTTP/S3/GCS
  manifest: data/ua_detrac/shards.remote.json
  mode: auto
  cache_dir: null
  seed: 42
```

`stream` đọc TAR tuần tự, không giải nén toàn bộ; checksum ảnh kiểm tra lúc đọc. `cache` tải shard bằng retry, kiểm tra size/SHA256 và đổi tên atomically. `auto` theo `preferred_mode` trong manifest, mặc định `cache` để train nhiều epoch. `cache_dir: null` dùng thư mục tạm tự dọn khi source kết thúc; đặt `/content/trafficvision-cache` để dùng chung giữa lần chạy trong cùng runtime. HTTP và multiworker streaming đã được kiểm tra bằng server local; HF/S3 thực cần token/bucket của nhóm. S3/GCS cần extra `[cloud]` và biến môi trường backend tương ứng.

## 3. Phase 2 — Train và evaluate detector

Sửa `data.manifest`, batch size và đường dẫn output trong YAML. Giữ `training.device: auto` để tự chọn thiết bị. Tất cả đường dẫn dữ liệu/output tính từ thư mục repo; `extends` tính tương đối với file YAML đang chứa nó.

```bash
python scripts/run_trafficvision.py train --model faster_rcnn --init random \
  --config configs/experiments/faster_rcnn_scratch.yaml

python scripts/run_trafficvision.py train --model fast_rcnn --init random \
  --config configs/experiments/fast_rcnn_scratch.yaml

python scripts/run_trafficvision.py train --model rcnn --init random \
  --config configs/experiments/rcnn_scratch.yaml

python scripts/run_trafficvision.py train --model rtdetr --init random \
  --config configs/experiments/rtdetr_scratch.yaml

python scripts/run_trafficvision.py train --model yolov8n --init pretrained \
  --config configs/experiments/yolov8n.yaml
```

Custom detectors tự lắp kiến trúc; mặc định CNN nhỏ train từ random để dễ debug. Faster/Fast/R-CNN hỗ trợ `params.backbone: resnet18`, `--init imagenet` cho transfer learning; không gọi đó là scratch. RT-DETR là **biến thể học tập rút gọn**, xem kiến trúc trước khi trình bày kết quả. R-CNN/Fast R-CNN mặc định dùng Selective Search; `proposal_strategy: grid` chỉ dành cho kiểm thử tự động nhẹ.

Khi mỗi model train xong, chương trình xuất `loss.png`, `validation_metrics.png` (mAP50–95, mAP50, precision, recall) và `training_history.csv`. Model PyTorch lưu trong `outputs/<model>/`; YOLO lưu trong `outputs/<model>/train/`. Khi resume, các file này được cập nhật từ toàn bộ lịch sử epoch của run. Loss YOLO là tổng các thành phần loss trong log Ultralytics.

Custom runs lưu `config.yaml`, `metrics.jsonl`, `last.pt`, `best.pt` (chọn theo validation COCO mAP). Checkpoint gồm model params, state, optimizer, scheduler, epoch, seed/config và RNG; resume tại ranh giới epoch:

```bash
python scripts/run_trafficvision.py train --config configs/experiments/faster_rcnn_scratch.yaml \
  --resume outputs/faster_rcnn/last.pt

python scripts/run_trafficvision.py evaluate --model faster_rcnn \
  --checkpoint outputs/faster_rcnn/best.pt --split test \
  --config configs/evaluation/ua_detrac.yaml --output outputs/evaluation/faster_rcnn.json
```

YOLO materialize split vào ổ runtime để dùng trainer native. Weights sau fine-tune ở `outputs/yolov8n/train/weights/best.pt`. Dùng cùng lệnh `evaluate`, thay `--model yolov8n` và checkpoint tương ứng để so sánh bằng evaluator chung. COCO pretrained không có class `van`; adapter kiểm tra tên class checkpoint, map `car→car`, `bus→bus`, `truck→others` và ghi hạn chế này trong metrics.

Evaluation báo mAP@.5, mAP@.5:.95, AP theo class, precision/recall tại threshold .25, thời gian predict, parameter count/bytes và CUDA peak memory nếu có. Cố định split, ignore policy, threshold và phần cứng khi so sánh. Không dùng test để tuning.

## 4. Phase 3 — Tracking và polygon

Chọn `--tracker sort`, `bytetrack`, `botsort`, `ocsort` hoặc `deepsort` trong demo, track-dataset và evaluate_all_detectors. Cấu hình nằm trong `configs/trackers/`.

- **OC-SORT** là bản triển khai trong project, dùng Kalman xyxy, hướng chuyển động quan sát được, ghép lại theo bbox quan sát cuối cùng và nội suy khi tái quan sát. Các điểm nội suy chỉ cập nhật bộ lọc.
- **DeepSORT** dùng deep-sort-realtime 1.3.2 với MobileNetV2 pretrained ImageNet để trích đặc trưng ảnh xe. Encoder này chưa được huấn luyện riêng cho nhận dạng lại xe. Dùng chung encoder giữa các lớp nhưng ghép ID riêng theo lớp. Chỉ xuất track đã xác nhận và có detection hiện tại.

```bash
python scripts/evaluate_all_detectors.py --models faster_rcnn_scratch --tracker ocsort --split val
python scripts/evaluate_all_detectors.py --models faster_rcnn_scratch --tracker deepsort --split val
python scripts/compare_runs.py outputs/evaluation/val/ocsort/full/proxy/faster_rcnn_scratch.metrics.json outputs/evaluation/val/deepsort/full/proxy/faster_rcnn_scratch.metrics.json --output outputs/evaluation/tracker_comparison.csv
```

`prediction_fps` chỉ đo detector. Dùng HOTA, IDF1, MOTA và số lần đổi ID để so sánh tracking.

 Đổi tracker không cần sửa model. SORT là biến thể Kalman xyxy+velocity; ByteTrack/BoT-SORT dùng adapter Ultralytics pin version. BoT-SORT mặc định camera cố định, GMC off, ReID off; bản adapter hiện tại từ chối bật ReID khi chưa có encoder.

Để đo tracking trên **toàn split**, không cần ghép ảnh thành MP4:

```bash
python scripts/run_trafficvision.py track-dataset --model faster_rcnn \
  --checkpoint outputs/faster_rcnn/best.pt --tracker bytetrack --split test \
  --config configs/evaluation/ua_detrac.yaml --output outputs/evaluation/faster_bytetrack.csv
```

Lệnh reset tracker giữa các video, kiểm tra thứ tự frame, xuất trajectories và chạy TrackEval **HOTA, IDF1, MOTA, ID switches, fragments** bằng GT IDs thực. Kết quả theo protocol class-aware của project; không phải leaderboard PR-MOTA chính thức UA-DETRAC. Các metric tỷ lệ lưu theo khoảng 0–1, MOTA có thể âm. Cần chạy đủ video để so sánh.

Polygon mẫu `configs/zones/MVI_20011.yaml` chưa phải calibration thật. Vẽ lại cho video rồi chỉnh `frame_size`, `confidence_threshold`, `inference_scale`, `measure_speed`. Dùng bottom-center để gán vùng; crop lượt riêng cho vùng có scale >1 rồi đưa box về frame gốc và NMS theo class. Threshold vùng thấp giữ candidate cho association; `new_track_thresh` vẫn kiểm soát việc sinh ID mới.

Có thể chạy zone labeler không cần tham số. Chương trình liệt kê các video trong
`data/ua_detrac`; video đã có `configs/zones/<VIDEO_ID>.yaml` sẽ được đánh dấu
`--done`. Sau khi chọn, chương trình chỉ đọc frame đầu tiên để kẻ polygon:

```bash
python data/data-labelling/zone_labeler.py
```

Mỗi video được lưu zone riêng theo ID để dễ kiểm tra tiến độ.

## 5. Phase 4 — Calibration và vận tốc

Với mỗi sequence, lưu tọa độ thực đã đo bằng **mét** tại `data/ua_detrac/world_points/world_points_<VIDEO_ID>.json`. Các điểm ảnh và điểm thực phải có cùng thứ tự, gồm ít nhất 4 điểm không thẳng hàng trên mặt đường. Không tự suy ra khoảng cách thực từ bbox.

```bash
python scripts/calibrate_camera.py \
  --image data/ua_detrac/raw/DETRAC/DETRAC-Images/DETRAC-Images/MVI_20011/img00001.jpg \
  --interactive --world-points data/ua_detrac/world_points/world_points_MVI_20011.json \
  --camera-id MVI_20011 --fps 25 --output configs/cameras/MVI_20011.yaml
```

Desktop có OpenCV GUI có thể thay `--image-points` bằng `--interactive`. Colab/headless dùng JSON. Không cài đồng thời nhiều biến thể OpenCV khi muốn dùng GUI; xem hướng dẫn môi trường. Kiểm tra phép chiếu trên điểm độc lập: reprojection thấp ở đúng bốn điểm fit không chứng minh calibration chính xác.

Pipeline dùng Kalman constant-velocity trên tọa độ mét; Jacobian homography truyền nhiễu pixel sang world coordinates. Speed trả `N/A` khi chưa đủ quan sát, uncertainty cao, timestamp lỗi, gap dài, innovation bị loại hoặc chưa có homography. Các tham số nằm trong `speed` của camera YAML; module hồi quy cũ vẫn được giữ để đối chiếu. Chỉ dùng quan sát detection hiện tại; không lấy vị trí track dự đoán qua occlusion làm phép đo.

```bash
python scripts/run_trafficvision.py evaluate-speed --pairs /path/to/matched_speed_pairs.csv
```

CSV cần cặp đã đối chiếu cùng phương tiện/thời gian: `gt_kmh,predicted_kmh`. Chỉ báo cáo MAE/RMSE/MAPE thực khi có GT speed; MAPE bỏ các GT bằng 0.

## 6. Phase 5 — Video demo

```bash
python scripts/run_trafficvision.py demo --source /path/to/traffic.mp4 \
  --model faster_rcnn --checkpoint outputs/faster_rcnn/best.pt --tracker bytetrack \
  --camera-config configs/cameras/MVI_20011.yaml --zone-config configs/zones/MVI_20011.yaml \
  --output outputs/demo/faster_bytetrack.mp4
```

Có thể bỏ camera/zone config để xem detection + tracking, speed `N/A`. Video pretrained chưa fine-tune:

```bash
python scripts/run_trafficvision.py demo --source /path/to/traffic.mp4 --model yolov8 \
  --config configs/models/yolov8.yaml --tracker bytetrack --output outputs/demo/yolo_coco.mp4
```

MP4 có bbox/class/ID/speed/zones; CSV và JSON lưu `video_id, frame_id, timestamp, track_id, label, class, confidence, bbox, world_x/y, speed_kmh, zones`. File `.summary.json` ghi FPS, frame size và trạng thái calibration. `--timestamp-mode pts` ưu tiên presentation timestamps cho video có timestamp đáng tin cậy và kiểm tra đơn điệu; mặc định `fps` phù hợp UA-DETRAC constant-FPS. `--video-id MVI_...` dùng khi tên file video khác sequence GT.

Tổng hợp số đo đã có:

```bash
python scripts/compare_runs.py outputs/evaluation/val/bytetrack/full/proxy/faster_rcnn_scratch.metrics.json \
  outputs/evaluation/val/bytetrack/full/proxy/fcos_scratch.metrics.json --output outputs/comparison.csv
```

## Tổ chức code và phân công

| Thư mục | Công việc |
|---|---|
| `data/` trong package | Parser, sources, shard/cache, split, PyTorch dataset |
| `models/`, `training/` | Kiến trúc, baseline, loss, train/resume |
| `tracking/`, `zones/` | Association và phân vùng camera |
| `geometry/`, `speed/` | Calibration và vận tốc theo timestamp |
| `evaluation/` | Metric detection/tracking/speed |
| `pipeline/`, `visualization/` | Điều phối, video và export |
| `configs/`, `scripts/`, `tests/` | Thí nghiệm, công cụ và regression tests |

Nhóm có thể chia theo các hàng trên; mỗi model/tracker phải giữ interface chung. Không commit dataset, checkpoint, token, output hoặc `.venv`. Làm việc trên branch riêng và gửi pull request để nhóm review trước khi merge.
