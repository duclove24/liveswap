package com.liveswap.ai.model

enum class ModelId(
    val fileName: String,
    val title: String,
    val roleVi: String,
    val approxSizeLabel: String,
    val minValidBytes: Long,
    val defaultUrl: String,
    val licenseNoteVi: String,
    val requiredForMeshMode: Boolean,
    val requiredForAiMode: Boolean
) {
    MEDIAPIPE_FACE_LANDMARKER(
        fileName = "face_landmarker.task",
        title = "MediaPipe Face Landmarker (GPU)",
        roleVi = "Theo dõi 478 điểm mốc 3D khuôn mặt trên GPU Adreno, biểu cảm mắt/miệng & căn chỉnh 5 điểm",
        approxSizeLabel = "~3.7 MB",
        minValidBytes = 1_000_000L,
        defaultUrl = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        licenseNoteVi = "Apache 2.0 (Google MediaPipe)",
        requiredForMeshMode = true,
        requiredForAiMode = true
    ),
    INSIGHTFACE_ARCFACE(
        fileName = "w600k_r50.onnx",
        title = "InsightFace ArcFace (w600k_r50)",
        roleVi = "Trích xuất vector đặc trưng danh tính 512 chiều từ ảnh khuôn mặt đích (chỉ chạy 1 lần lúc thêm ảnh)",
        approxSizeLabel = "~174 MB",
        minValidBytes = 50_000_000L,
        defaultUrl = "https://huggingface.co/karanjakhar/insightface_weights/resolve/main/w600k_r50.onnx",
        licenseNoteVi = "Phi thương mại (InsightFace Non-Commercial Research License)",
        requiredForMeshMode = false,
        requiredForAiMode = true
    ),
    INSWAPPER_128(
        fileName = "inswapper_128.onnx",
        title = "InSwapper 128 FP16 (GPU/NPU)",
        roleVi = "Mô hình AI thay khuôn mặt bản FP16 tối ưu GPU Adreno / Hexagon NPU (nhẹ gấp đôi, vẫn hỗ trợ nhập bản FP32)",
        approxSizeLabel = "~277 MB (FP16) hoặc ~554 MB (FP32)",
        minValidBytes = 100_000_000L,
        defaultUrl = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx",
        licenseNoteVi = "Phi thương mại — chỉ dùng cá nhân / nghiên cứu, không dùng thương mại",
        requiredForMeshMode = false,
        requiredForAiMode = true
    )
}

enum class ModelInstallState {
    MISSING,
    DOWNLOADING,
    IMPORTING,
    READY,
    ERROR
}

data class ModelStatus(
    val id: ModelId,
    val state: ModelInstallState = ModelInstallState.MISSING,
    val fileSizeBytes: Long = 0L,
    val progress: Float = 0f,
    val statusDetail: String = "",
    val customUrl: String = id.defaultUrl
)
