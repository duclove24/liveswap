package com.liveswap.ai.gpu

/**
 * Thread-safe, zero-blocking data packet handed from the background AI worker
 * (MediaPipe GPU + ONNX QNN GPU/NPU) to the 60 FPS OpenGL ES 3.0 GPU renderer.
 */
class GpuSwapFrameData(
    val faceDetected: Boolean,
    val useAiSwapTexture: Boolean,
    val landmarks: FloatArray,            // 478 * 2 normalized upright image coords [0..1]
    val affineTo128Uv: FloatArray?,       // 6 floats mapping upright normalized (nx, ny) -> [0..1] UV in 128x128 crop
    val swap128Rgb: ByteArray?,           // 128 * 128 * 3 RGB bytes (49 KB)
    val swap128Version: Long,
    val srcMeanRgb: FloatArray,           // Swapped/Portrait face RGB mean [0..1]
    val srcStdRgb: FloatArray,            // Swapped/Portrait face RGB std
    val dstMeanRgb: FloatArray,           // Live camera face RGB mean [0..1]
    val dstStdRgb: FloatArray,            // Live camera face RGB std
    val rightEyeEllipse: FloatArray,      // [cx, cy, rx, ry, cosA, sinA]
    val leftEyeEllipse: FloatArray,       // [cx, cy, rx, ry, cosA, sinA]
    val mouthEllipse: FloatArray,         // [cx, cy, rx, ry, cosA, sinA]
    val portraitId: String?,
    val portraitRgbBytes: ByteArray?,
    val portraitWidth: Int,
    val portraitHeight: Int,
    val portraitLandmarks: FloatArray?,
    val delaunayTriangles: IntArray?,
    val timestampMs: Long
)
