package com.liveswap.ai.model

data class TelemetryStats(
    val fps: Float = 0f,
    val totalFrameMs: Float = 0f,
    val landmarkMs: Float = 0f,
    val inferenceMs: Float = 0f,
    val blendMs: Float = 0f,
    val faceDetected: Boolean = false,
    val activeModeLabel: String = "Đang chờ model",
    val activeBackendLabel: String = "—",
    val emapReady: Boolean = false,
    val frameWidth: Int = 0,
    val frameHeight: Int = 0
)
