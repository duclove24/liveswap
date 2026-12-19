# LiveSwap AI v2.0 (Full GPU & Qualcomm QNN Edition)

Ứng dụng Android Native (Kotlin + Jetpack Compose + CameraX + **OpenGL ES 3.0** + **Qualcomm QNN**) thay khuôn mặt trực tiếp trên camera theo thời gian thực (**100% chạy trên điện thoại**, không dùng Cloud API), tối ưu sâu cho **OnePlus Ace 5 (Snapdragon 8 Gen 3 — Adreno 750 GPU & Hexagon V75 NPU)**.

---

## 1. Kiến trúc tăng tốc phần cứng GPU / NPU toàn phần (V2)

| Giai đoạn | Phần cứng chạy | Công nghệ sử dụng |
| :--- | :--- | :--- |
| **Hiển thị Camera 60 FPS** | **Adreno 750 GPU** | CameraX `Preview` → Zero-copy `SurfaceTexture` (`GL_TEXTURE_EXTERNAL_OES`) chạy độc lập không chờ AI. |
| **Theo dõi 478 điểm mặt** | **Adreno 750 GPU** | MediaPipe Face Landmarker (`Delegate.GPU`) + bộ lọc chống rung One-Euro Filter. |
| **Thay mặt AI InSwapper** | **Adreno 750 GPU / Hexagon NPU** | **ONNX Runtime Qualcomm QNN (`onnxruntime-android-qnn:1.22.0`)** chạy `libQnnGpu.so` (OpenCL GPU) hoặc `libQnnHtp.so` (Hexagon NPU FP16 `burst`), mặc định bản nhẹ **`inswapper_128_fp16.onnx`** (~277 MB). |
| **Ghép mặt, khớp màu, viền & Lưới 3D** | **Adreno 750 GPU (< 1 ms)** | **OpenGL ES 3.0 Fragment/Vertex Shaders**: 2-ring oval feathering, 5-tap GPU Unsharp Mask, khớp màu da & ánh sáng, đục lỗ mềm giữ mắt/miệng thật (SDF ellipse), biến dạng lưới 3D Delaunay 60 FPS. |
| **Nhận diện danh tính đích** | **CPU (1 lần duy nhất)** | InsightFace ArcFace (`w600k_r50.onnx`) + tự trích xuất ma trận `emap` (512×512) bằng `OnnxEmapExtractor` và lưu cache xuống máy. |

---

## 2. Cấu hình bắt buộc cho Qualcomm GPU/NPU trên Android 15 (đã tích hợp sẵn)

- `app/build.gradle.kts`: `onnxruntime-android-qnn:1.22.0`, `abiFilters += "arm64-v8a"`, `jniLibs { useLegacyPackaging = true }` để hệ thống `dlopen()` trực tiếp `libQnnGpu.so` và `libQnnHtp.so`.
- `AndroidManifest.xml`: Khai báo `<uses-native-library android:name="libOpenCL.so" android:required="false" />` và `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` để Android 15 cấp quyền truy cập driver OpenCL Adreno và Hexagon DSP FastRPC.

---

## 3. Cách build APK

1. **GitHub Actions**: Đẩy lên GitHub → workflow [`.github/workflows/build-apk.yml`](.github/workflows/build-apk.yml) tự chạy trên mọi nhánh hoặc qua `Run workflow` → tải artifact `LiveSwapAI-GPU-debug-apk`.
2. **GitLab CI/CD (thay thế nếu GitHub hạn chế Actions)**: Đẩy lên GitLab → file [`.gitlab-ci.yml`](.gitlab-ci.yml) tự động build và xuất artifact `.apk`.
3. **Android Studio (PC)**: Mở thư mục dự án (JDK 17, AGP 8.8.0, Gradle 8.10.2) → **Build APK(s)**.

---

## 4. Lưu ý giấy phép

- Trọng số **InsightFace (`w600k_r50.onnx`)** và **InSwapper (`inswapper_128_fp16.onnx` / `inswapper_128.onnx`)** chỉ áp dụng cho mục đích **nghiên cứu / thử nghiệm cá nhân phi thương mại**.
