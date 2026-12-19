# LiveSwap AI — Android Real-Time Face Swap (On-Device)

Ứng dụng Android Native (Kotlin + Jetpack Compose + CameraX) thay khuôn mặt trực tiếp trên luồng camera theo thời gian thực (**100% chạy trực tiếp trên thiết bị**, không dùng Cloud API trả phí), tối ưu riêng cho cấu hình mạnh như **OnePlus Ace 5 (Snapdragon 8 Gen 3, arm64-v8a)**.

---

## 1. Kiến trúc AI & Thị giác máy tính (100% On-Device)

| Thành phần | Công nghệ / Model | Vai trò trong pipeline |
| :--- | :--- | :--- |
| **Theo dõi khuôn mặt & biểu cảm** | **MediaPipe Face Landmarker** (`face_landmarker.task`) | Phát hiện 478 điểm mốc 3D khuôn mặt, căn chỉnh 5 điểm (Umeyama Similarity Transform) và tạo mask mắt/miệng/viền mặt. |
| **Nhận diện danh tính** | **InsightFace ArcFace** (`w600k_r50.onnx`) | Trích xuất vector đặc trưng danh tính 512 chiều từ ảnh khuôn mặt đích (chỉ chạy 1 lần khi thêm ảnh và cache xuống máy). |
| **Thay thế khuôn mặt AI** | **InSwapper 128** (`inswapper_128.onnx` / FP16) | Tạo khuôn mặt thay thế chân thực theo góc quay & biểu cảm camera; tự động đọc và trích xuất ma trận `emap` (512×512) bằng bộ đọc Protobuf streaming viết thuần Kotlin (`OnnxEmapExtractor`). |
| **Runtime suy luận AI** | **ONNX Runtime Android 1.22.0** | Chạy model ONNX trực tiếp trên thiết bị với các backend **NNAPI (FP16 GPU/NPU)**, **XNNPACK (ARM64 đa luồng)** và **CPU**. |
| **Ghép mặt, màu & biến dạng 3D** | **OpenCV Android 4.11.0** | Xử lý gói gọn trong vùng ROI khuôn mặt: chuyển tông màu da **CIE Lab**, làm mượt viền **Gaussian Feather**, **Unsharp Mask**, đục lỗ mềm giữ mắt/miệng thật và chế độ **Biến dạng lưới 3D Delaunay**. |

---

## 2. Tính năng nổi bật

- **Thay khuôn mặt thời gian thực trên CameraX (`RGBA_8888`, `STRATEGY_KEEP_ONLY_LATEST`)**: Đổi camera trước/sau, lật gương, chế độ so sánh Trước/Sau 50-50, chụp ảnh kết quả lưu trực tiếp vào `Pictures/LiveSwapAI/`.
- **Thư viện nhiều khuôn mặt đích**: Thêm nhiều ảnh chân dung từ Thư viện ảnh; toàn bộ embedding 512 chiều, landmark 478 điểm và lưới tam giác được cache sẵn trên máy để **chuyển mặt tức thì (0ms delay)** ngay khi đang mở camera. Nhấn giữ vào avatar để xóa.
- **Hai chế độ xử lý linh hoạt**:
  1. **AI InSwapper (Chân thực)**: Thay mặt bằng mạng nơ-ron InSwapper 128 với độ chân thực cao.
  2. **Biến dạng lưới 3D theo biểu cảm**: Dùng MediaPipe 478 điểm + OpenCV Delaunay biến dạng trực tiếp khuôn mặt đích theo chuyển động biểu cảm (chạy siêu mượt 45–60 FPS ngay cả khi mới chỉ tải `face_landmarker.task`).
- **Tùy chọn bảo toàn biểu cảm**: Bật/tắt độc lập **Giữ mắt thật** và **Giữ miệng thật** (đục lỗ mềm bằng contour MediaPipe), kèm bộ lọc chống rung **One-Euro Filter**.
- **Bảng tinh chỉnh thời gian thực trong suốt**: Kéo trực tiếp 5 thanh trượt ngay trên camera để xem thay đổi tức thì:
  - *Khớp màu da (CIE Lab)*
  - *Độ mượt viền (Feather)*
  - *Độ sáng khuôn mặt (Exposure)*
  - *Độ hòa trộn (Blend Opacity)*
  - *Độ sắc nét (Unsharp Mask)*
- **Quản lý Model AI tích hợp sẵn**: Tải trực tiếp trong app (có tiến trình & hủy tải), tùy chỉnh URL mirror, hoặc **Nhập file cục bộ** (`.task` / `.onnx`) từ bộ nhớ điện thoại.

---

## 3. Cách build file APK

### Cách 1: Build tự động trên GitHub Actions (Không cần PC / Android Studio)
1. Đẩy thư mục dự án này lên một repository GitHub.
2. Vào tab **Actions** → workflow **Build LiveSwap AI APK** (đã cấu hình sẵn tại [`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml)) sẽ tự động biên dịch với JDK 17 + Gradle 8.10.2.
3. Tải artifact **`LiveSwapAI-debug-apk`** về điện thoại OnePlus Ace 5 và cài đặt.

### Cách 2: Mở bằng Android Studio trên PC
1. Mở thư mục dự án bằng **Android Studio Ladybug / Meerkat** trở lên (JDK 17).
2. Chờ Gradle Sync tải tự động các gói Maven (`mediapipe:tasks-vision`, `onnxruntime-android`, `org.opencv:opencv`, `androidx.camera`).
3. Cắm OnePlus Ace 5 (bật USB Debugging) hoặc chọn **Build → Build Bundle(s) / APK(s) → Build APK(s)**.

---

## 4. Cài đặt 3 file Model AI sau khi mở ứng dụng

Nhấn vào biểu tượng **Chip AI (Quản lý Model)** ở góc trên bên phải màn hình camera để tải trực tiếp hoặc nhập từ máy:

1. **`face_landmarker.task`** (~3.7 MB) — *Bắt buộc cho cả chế độ Lưới 3D và AI InSwapper*.
2. **`w600k_r50.onnx`** (~174 MB) — *ArcFace trích xuất danh tính khuôn mặt đích*.
3. **`inswapper_128.onnx`** (~554 MB bản FP32 hoặc ~277 MB bản FP16) — *Model thay mặt thời gian thực; ứng dụng tự động trích xuất và lưu cache `emap.bin` (1 MB) từ bên trong file này*.

> **Gợi ý hiệu năng cho OnePlus Ace 5 (Snapdragon 8 Gen 3):**
> - Dùng bản **`inswapper_128_fp16.onnx`** (nếu có) hoặc bản gốc FP32 cùng backend **NNAPI (FP16)** hoặc **XNNPACK** trong bảng *Tinh chỉnh*.
> - Ở chế độ phân tích **480p (Siêu mượt)** hoặc **720p (Cân bằng)**, khuôn mặt vẫn được crop đúng chuẩn 128×128 cho AI nên độ nét khuôn mặt thay thế không đổi nhưng FPS camera cao hơn đáng kể.

---

## 5. Lưu ý bản quyền (License Notice)

- Mã nguồn ứng dụng sử dụng **MediaPipe** (Apache 2.0), **ONNX Runtime** (MIT), **OpenCV** (Apache 2.0).
- **Quan trọng**: Các trọng số **InsightFace (`w600k_r50.onnx`)** và **InSwapper (`inswapper_128.onnx`)** chịu ràng buộc **giấy phép phi thương mại (Non-Commercial Research License)**. Việc tải xuống miễn phí chỉ phục vụ mục đích nghiên cứu, học tập và thử nghiệm cá nhân — **không được sử dụng cho mục đích thương mại** nếu không có thỏa thuận bản quyền từ tác giả gốc.
