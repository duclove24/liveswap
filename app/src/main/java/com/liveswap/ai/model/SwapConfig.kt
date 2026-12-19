package com.liveswap.ai.model

/**
 * Face swap rendering mode.
 * - [AI_INSWAPPER]: Photorealistic on-device neural swap (InsightFace ArcFace + InSwapper 128 + OpenCV blending).
 * - [MESH_3D_WARP]: Real-time 3D expression mesh warping using MediaPipe 478 landmarks + OpenCV Delaunay triangles.
 *   Also works immediately when only MediaPipe `face_landmarker.task` is installed.
 */
enum class SwapMode(val labelVi: String, val shortLabel: String) {
    AI_INSWAPPER("AI InSwapper (Chân thực)", "AI InSwapper"),
    MESH_3D_WARP("Biến dạng lưới 3D theo biểu cảm", "Lưới 3D")
}

/**
 * ONNX Runtime Execution Provider backend selectable at runtime.
 * Optimized for Qualcomm Snapdragon 8 Gen 3 (OnePlus Ace 5).
 */
enum class ExecutionBackend(val label: String, val subtitleVi: String) {
    NNAPI_FP16("NNAPI (FP16)", "Tăng tốc GPU/NPU Snapdragon"),
    XNNPACK("XNNPACK", "Tối ưu đa luồng CPU ARM64"),
    CPU("CPU", "Tương thích cao nhất")
}

/**
 * Camera analysis capture resolution preset.
 * Lower analysis resolution boosts real-time FPS while keeping face crop quality high.
 */
enum class AnalysisResolution(val width: Int, val height: Int, val label: String) {
    FAST_480P(480, 640, "480p (Siêu mượt)"),
    BALANCED_720P(720, 960, "720p (Cân bằng)")
}

/**
 * Real-time tuning configuration controlled by UI sliders and toggles.
 */
data class SwapConfig(
    val swapEnabled: Boolean = true,
    val swapMode: SwapMode = SwapMode.AI_INSWAPPER,
    val backend: ExecutionBackend = ExecutionBackend.NNAPI_FP16,
    val resolution: AnalysisResolution = AnalysisResolution.BALANCED_720P,

    // Real-time blending & appearance sliders
    val colorMatchStrength: Float = 0.72f,    // 0.0..1.0 CIE Lab skin tone transfer
    val maskFeather: Float = 0.55f,           // 0.0..1.0 edge softness / blur radius
    val brightnessOffset: Float = 0.0f,       // -0.35..+0.35 exposure match
    val blendOpacity: Float = 1.0f,           // 0.0..1.0 final swap intensity
    val sharpenStrength: Float = 0.25f,       // 0.0..1.0 unsharp mask for 128px neural output

    // Expression & occlusion preservation
    val keepRealEyes: Boolean = false,        // Preserve real eyes from camera feed
    val keepRealMouth: Boolean = false,       // Preserve real mouth/teeth when speaking

    // Camera & debug helpers
    val useFrontCamera: Boolean = true,
    val mirrorFrontCamera: Boolean = true,
    val splitComparison: Boolean = false,     // 50/50 Before/After live comparison
    val showLandmarksOverlay: Boolean = false,
    val temporalSmoothing: Boolean = true     // One-Euro filter to reduce landmark jitter
)
