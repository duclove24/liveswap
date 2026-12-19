package com.liveswap.ai.ai

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import java.io.File
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Manages MediaPipe FaceLandmarker (478 3D landmarks) loaded directly from local app storage
 * via memory-mapped [MappedByteBuffer], keeping separate VIDEO (real-time camera) and IMAGE
 * (target portrait import) instances so monotonic video timestamps are never disrupted.
 */
class MediaPipeTracker(private val context: Context) {

    companion object {
        private const val TAG = "MediaPipeTracker"
    }

    @Volatile
    private var videoLandmarker: FaceLandmarker? = null

    @Volatile
    private var imageLandmarker: FaceLandmarker? = null

    private var lastVideoTimestampMs: Long = 0L
    private val videoLandmarkBuffer = FloatArray(FaceAlignment.LANDMARK_COUNT * 2)

    val isReady: Boolean
        get() = videoLandmarker != null && imageLandmarker != null

    @Synchronized
    fun initialize(modelFile: File): Result<String> {
        close()
        if (!modelFile.exists() || modelFile.length() < 1_000_000L) {
            return Result.failure(IllegalStateException("Không tìm thấy file face_landmarker.task hợp lệ"))
        }

        return try {
            val videoBuffer = mapFileReadOnly(modelFile)
            val imageBuffer = mapFileReadOnly(modelFile)

            // Try GPU delegate for real-time VIDEO stream; gracefully fall back to CPU if unsupported
            val usedDelegate = try {
                videoLandmarker = createLandmarker(videoBuffer, RunningMode.VIDEO, Delegate.GPU)
                "GPU"
            } catch (gpuError: Throwable) {
                Log.w(TAG, "MediaPipe GPU delegate unavailable, falling back to CPU", gpuError)
                videoLandmarker = createLandmarker(mapFileReadOnly(modelFile), RunningMode.VIDEO, Delegate.CPU)
                "CPU"
            }

            // Use CPU for static portrait IMAGE mode for maximum reliability across threads
            imageLandmarker = createLandmarker(imageBuffer, RunningMode.IMAGE, Delegate.CPU)
            lastVideoTimestampMs = 0L

            Log.i(TAG, "MediaPipe FaceLandmarker initialized successfully (video delegate=$usedDelegate)")
            Result.success(usedDelegate)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize MediaPipe FaceLandmarker", t)
            close()
            Result.failure(t)
        }
    }

    private fun mapFileReadOnly(file: File): MappedByteBuffer {
        FileInputStream(file).use { fis ->
            fis.channel.use { channel ->
                return channel.map(FileChannel.MapMode.READ_ONLY, 0L, channel.size())
            }
        }
    }

    private fun createLandmarker(
        modelBuffer: MappedByteBuffer,
        mode: RunningMode,
        delegate: Delegate
    ): FaceLandmarker {
        val baseOptions = BaseOptions.builder()
            .setModelAssetBuffer(modelBuffer)
            .setDelegate(delegate)
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(mode)
            .setNumFaces(1)
            .setMinFaceDetectionConfidence(0.45f)
            .setMinFacePresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.45f)
            .setOutputFaceBlendshapes(false)
            .setOutputFacialTransformationMatrixes(false)
            .build()

        return FaceLandmarker.createFromOptions(context, options)
    }

    /**
     * Synchronous real-time detection for a portrait-oriented upright camera frame (ARGB_8888).
     * Returns an internal reusable FloatArray(478 * 2) of normalized (x, y) landmarks, or null.
     */
    @Synchronized
    fun detectVideoFrame(bitmap: Bitmap, timestampMs: Long): FloatArray? {
        val landmarker = videoLandmarker ?: return null
        val monotonicTs = if (timestampMs <= lastVideoTimestampMs) {
            lastVideoTimestampMs + 1L
        } else {
            timestampMs
        }
        lastVideoTimestampMs = monotonicTs

        val mpImage = BitmapImageBuilder(bitmap).build()
        val result: FaceLandmarkerResult = landmarker.detectForVideo(mpImage, monotonicTs)
        val faces = result.faceLandmarks()
        if (faces.isEmpty()) return null

        val landmarks = faces[0]
        if (landmarks.size < FaceAlignment.LANDMARK_COUNT) return null

        for (i in 0 until FaceAlignment.LANDMARK_COUNT) {
            val lm = landmarks[i]
            videoLandmarkBuffer[i * 2] = lm.x()
            videoLandmarkBuffer[i * 2 + 1] = lm.y()
        }
        return videoLandmarkBuffer
    }

    /**
     * Static detection for an imported target portrait image.
     * Returns a freshly allocated FloatArray(478 * 2) of normalized (x, y) coordinates, or null.
     */
    @Synchronized
    fun detectStaticPortrait(bitmap: Bitmap): FloatArray? {
        val landmarker = imageLandmarker ?: return null
        val argbBitmap = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }

        val mpImage = BitmapImageBuilder(argbBitmap).build()
        val result = landmarker.detect(mpImage)
        if (argbBitmap !== bitmap) argbBitmap.recycle()

        val faces = result.faceLandmarks()
        if (faces.isEmpty()) return null

        val landmarks = faces[0]
        if (landmarks.size < FaceAlignment.LANDMARK_COUNT) return null

        val out = FloatArray(FaceAlignment.LANDMARK_COUNT * 2)
        for (i in 0 until FaceAlignment.LANDMARK_COUNT) {
            val lm = landmarks[i]
            out[i * 2] = lm.x()
            out[i * 2 + 1] = lm.y()
        }
        return out
    }

    @Synchronized
    fun close() {
        runCatching { videoLandmarker?.close() }
        runCatching { imageLandmarker?.close() }
        videoLandmarker = null
        imageLandmarker = null
        lastVideoTimestampMs = 0L
    }
}
