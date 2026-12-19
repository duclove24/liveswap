package com.liveswap.ai.model

data class TelemetryStats(
    val renderFps: Float = 0f,          // OpenGL ES 3.0 live GPU display FPS (target 60 FPS)
    val aiFps: Float = 0f,              // Async AI face swap update rate
    val landmarkMs: Float = 0f,         // MediaPipe GPU landmark inference ms
    val inferenceMs: Float = 0f,        // QNN GPU/NPU InSwapper inference ms
    val gpuCompositeMs: Float = 0f,     // OpenGL ES shader compositing ms (< 1ms)
    val faceDetected: Boolean = false,
    val activeModeLabel: String = "Đang chờ model",
    val activeBackendLabel: String = "—",
    val mediaPipeDelegate: String = "—",
    val emapReady: Boolean = false
)
