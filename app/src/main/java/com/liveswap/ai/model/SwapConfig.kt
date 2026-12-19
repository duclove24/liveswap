package com.liveswap.ai.model

/**
 * Face swap rendering mode.
 * - [AI_INSWAPPER]: Photorealistic on-device neural swap (QNN Adreno GPU / Hexagon NPU + OpenGL ES 3.0 Shader).
 * - [MESH_3D_WARP]: Pure 60 FPS GPU 3D expression mesh warping (MediaPipe GPU + OpenGL ES 3.0 Delaunay Shader).
 */
enum class SwapMode(val labelVi: String, val shortLabel: String) {
    AI_INSWAPPER("AI InSwapper (GPU/NPU)", "AI InSwapper"),
    MESH_3D_WARP("Lưới 3D GPU (60 FPS)", "Lưới 3D GPU")
}

/**
 * ONNX Runtime hardware accelerator backend selectable at runtime.
 * Optimized for OnePlus Ace 5 (Qualcomm Snapdragon 8 Gen 3: Adreno 750 GPU + Hexagon V75 NPU).
 */
enum class ExecutionBackend(val label: String, val subtitleVi: String) {
    QNN_GPU("QNN GPU", "Adreno 750 GPU (OpenCL)"),
    QNN_HTP_FP16("QNN NPU", "Hexagon NPU FP16 Burst"),
    NNAPI_FP16("NNAPI", "Android NNAPI FP16"),
    XNNPACK("XNNPACK", "CPU ARM64 đa luồng"),
    CPU("CPU", "Tương thích chuẩn")
}

/**
 * Resolution used strictly by the background AI tracker/cropper.
 * Live Camera Preview ALWAYS runs independently at full HD 60 FPS on GPU!
 */
enum class AnalysisResolution(val width: Int, val height: Int, val label: String) {
    ULTRA_360P(360, 480, "360p (Nhanh nhất)"),
    FAST_480P(480, 640, "480p (Tối ưu)"),
    BALANCED_720P(720, 960, "720p (Chi tiết)")
}

/**
 * Real-time GPU shader & pipeline tuning configuration.
 */
data class SwapConfig(
    val swapEnabled: Boolean = true,
    val swapMode: SwapMode = SwapMode.AI_INSWAPPER,
    val backend: ExecutionBackend = ExecutionBackend.QNN_GPU,
    val resolution: AnalysisResolution = AnalysisResolution.FAST_480P,

    // Real-time GPU Fragment Shader sliders (applied at 60 FPS with <0.5ms GPU latency)
    val colorMatchStrength: Float = 0.72f,    // 0.0..1.0 perceptual skin tone & lighting transfer
    val maskFeather: Float = 0.55f,           // 0.05..1.0 GPU 2-ring oval feather width
    val brightnessOffset: Float = 0.0f,       // -0.35..+0.35 exposure offset
    val blendOpacity: Float = 1.0f,           // 0.0..1.0 final blend alpha
    val sharpenStrength: Float = 0.30f,       // 0.0..1.0 GPU 5-tap unsharp mask

    // Analytical GPU SDF cutouts for live eye/mouth expression preservation
    val keepRealEyes: Boolean = false,
    val keepRealMouth: Boolean = false,

    // Camera & debug controls
    val useFrontCamera: Boolean = true,
    val mirrorFrontCamera: Boolean = true,
    val splitComparison: Boolean = false,
    val showLandmarksOverlay: Boolean = false,
    val temporalSmoothing: Boolean = true
)
