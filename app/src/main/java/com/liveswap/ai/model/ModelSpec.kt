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
        title = "MediaPipe Face Landmarker",
        roleVi = "Theo dõi 478 điểm mốc 3D khuôn mặt, biểu cảm mắt/miệng & căn chỉnh 5 điểm",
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
        roleVi = "Trích xuất vector đặc trưng danh tính 512 chiều từ ảnh khuôn mặt đích",
        approxSizeLabel = "~174 MB",
        minValidBytes = 50_000_000L,
        defaultUrl = "https://huggingface.co/karanjakhar/insightface_weights/resolve/main/w600k_r50.onnx",
        licenseNoteVi = "Phi thương mại (InsightFace Non-Commercial Research License)",
        requiredForMeshMode = false,
        requiredForAiMode = true
    ),
    INSWAPPER_128(
        fileName = "inswapper_128.onnx",
        title = "InSwapper 128 (ONNX)",
        roleVi = "Mô hình AI thay khuôn mặt thời gian thực (tự trích xuất ma trận emap)",
        approxSizeLabel = "~554 MB (hoặc ~277 MB bản FP16)",
        minValidBytes = 100_000_000L,
        defaultUrl = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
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
