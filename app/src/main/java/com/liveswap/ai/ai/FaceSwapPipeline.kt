package com.liveswap.ai.ai

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.liveswap.ai.model.ExecutionBackend
import com.liveswap.ai.model.LoadedTargetFace
import com.liveswap.ai.model.SwapConfig
import com.liveswap.ai.model.SwapMode
import com.liveswap.ai.model.TelemetryStats
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Unified real-time Face Swap orchestration pipeline.
 *
 * Frame flow (runs sequentially on CameraX's dedicated single-thread analysis executor):
 * 1. Camera RGBA Bitmap -> OpenCV rotate & front-mirror -> upright RGBA + RGB Mats.
 * 2. MediaPipe FaceLandmarker (`detectVideoFrame`) -> 478 normalized landmarks.
 * 3. Optional One-Euro temporal smoothing to eliminate jitter.
 * 4. Branch by [SwapMode]:
 *    - [SwapMode.AI_INSWAPPER]: 5-point Umeyama alignment -> 128x128 crop -> ONNX InSwapper -> OpenCV ROI blend.
 *    - [SwapMode.MESH_3D_WARP]: OpenCV Delaunay 3D triangle warp -> OpenCV ROI blend.
 * 5. Output rendered into an immutable ARGB_8888 Bitmap for smooth Compose Canvas rendering.
 */
class FaceSwapPipeline(context: Context) {

    companion object {
        private const val TAG = "FaceSwapPipeline"
    }

    private val lock = ReentrantLock()

    val mediaPipeTracker = MediaPipeTracker(context)
    val arcFaceRecognizer = ArcFaceRecognizer()
    val inSwapperEngine = InSwapperEngine()
    private val blender = OpenCvBlender()
    private val meshWarpEngine = Mesh3DWarpEngine()
    private val landmarkSmoother = LandmarkSmoother()

    @Volatile
    private var activeTargetFace: LoadedTargetFace? = null

    // Reusable working Mats (owned exclusively under `lock`)
    private var rawRgbaMat = Mat()
    private var orientedRgbaMat = Mat()
    private var workingRgbMat = Mat()
    private var aligned128RgbMat = Mat()
    private var swapped128RgbMat = Mat(InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE, CvType.CV_8UC3)
    private var mediaPipeBitmap: Bitmap? = null

    // Double-buffered display Bitmaps to avoid mutating a Bitmap while Compose UI is drawing it
    private var displayBitmapA: Bitmap? = null
    private var displayBitmapB: Bitmap? = null
    private var useBufferA = true

    // Exponential moving average telemetry trackers
    private var emaFps = 0f
    private var emaTotalMs = 0f
    private var emaLandmarkMs = 0f
    private var emaInferenceMs = 0f
    private var emaBlendMs = 0f
    private var lastFrameTickMs = 0L

    data class FrameOutput(
        val bitmap: Bitmap,
        val stats: TelemetryStats
    )

    val isMediaPipeReady: Boolean get() = mediaPipeTracker.isReady
    val isArcFaceReady: Boolean get() = arcFaceRecognizer.isReady
    val isInSwapperReady: Boolean get() = inSwapperEngine.isReady

    fun initializeMediaPipe(modelFile: File): Result<String> = lock.withLock {
        landmarkSmoother.reset()
        mediaPipeTracker.initialize(modelFile)
    }

    fun initializeArcFace(modelFile: File): Result<Unit> = lock.withLock {
        arcFaceRecognizer.initialize(modelFile)
    }

    fun initializeInSwapper(
        modelFile: File,
        emapCacheFile: File,
        backend: ExecutionBackend
    ): Result<String> = lock.withLock {
        val result = inSwapperEngine.initialize(modelFile, emapCacheFile, backend)
        // If a target face is already active and has an ArcFace embedding, compute its latent immediately
        if (result.isSuccess) {
            activeTargetFace?.let { target ->
                if (target.inSwapperLatent == null && target.arcFaceEmbedding != null) {
                    target.inSwapperLatent = inSwapperEngine.projectEmbeddingToLatent(target.arcFaceEmbedding)
                }
            }
        }
        result
    }

    fun setActiveTargetFace(target: LoadedTargetFace?) {
        if (target != null && target.inSwapperLatent == null && target.arcFaceEmbedding != null && inSwapperEngine.hasEmap) {
            target.inSwapperLatent = inSwapperEngine.projectEmbeddingToLatent(target.arcFaceEmbedding)
        }
        activeTargetFace = target
    }

    fun resetSmoothing() {
        landmarkSmoother.reset()
    }

    /**
     * Extracts both MediaPipe 478 landmarks, Delaunay triangles, and (if ArcFace is ready)
     * 512-dim identity embedding + InSwapper latent from an imported portrait Bitmap.
     */
    data class AnalyzedPortrait(
        val landmarks: FloatArray,
        val delaunayTriangles: IntArray,
        val arcFaceEmbedding: FloatArray?,
        val inSwapperLatent: FloatArray?,
        val portraitRgbBytes: ByteArray,
        val width: Int,
        val height: Int
    )

    fun analyzeTargetPortrait(portraitBitmap: Bitmap): Result<AnalyzedPortrait> = lock.withLock {
        if (!mediaPipeTracker.isReady) {
            return Result.failure(
                IllegalStateException("Cần tải MediaPipe Face Landmarker trước khi thêm khuôn mặt đích.")
            )
        }

        val landmarks = mediaPipeTracker.detectStaticPortrait(portraitBitmap)
            ?: return Result.failure(
                IllegalStateException("Không phát hiện khuôn mặt rõ ràng trong ảnh chân dung này.")
            )

        val w = portraitBitmap.width
        val h = portraitBitmap.height
        val rgba = Mat()
        val rgb = Mat()
        try {
            Utils.bitmapToMat(portraitBitmap, rgba)
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)

            val triangles = Mesh3DWarpEngine.computeDelaunayTriangles(landmarks, w, h)
            val embedding = if (arcFaceRecognizer.isReady) {
                arcFaceRecognizer.extractEmbedding(rgb, landmarks)
            } else {
                null
            }
            val latent = if (embedding != null && inSwapperEngine.hasEmap) {
                inSwapperEngine.projectEmbeddingToLatent(embedding)
            } else {
                null
            }

            val rgbBytes = ByteArray(w * h * 3)
            rgb.get(0, 0, rgbBytes)

            Result.success(
                AnalyzedPortrait(
                    landmarks = landmarks,
                    delaunayTriangles = triangles,
                    arcFaceEmbedding = embedding,
                    inSwapperLatent = latent,
                    portraitRgbBytes = rgbBytes,
                    width = w,
                    height = h
                )
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Failed analyzing portrait", t)
            Result.failure(t)
        } finally {
            rgba.release()
            rgb.release()
        }
    }

    /**
     * Computes ArcFace embedding + InSwapper latent for an already-imported target portrait
     * once ONNX models finish downloading.
     */
    fun computeEmbeddingForRgbBytes(
        rgbBytes: ByteArray,
        width: Int,
        height: Int,
        landmarks: FloatArray
    ): Pair<FloatArray?, FloatArray?> = lock.withLock {
        if (!arcFaceRecognizer.isReady) return Pair(null, null)
        val mat = Mat(height, width, CvType.CV_8UC3)
        try {
            mat.put(0, 0, rgbBytes)
            val emb = arcFaceRecognizer.extractEmbedding(mat, landmarks)
            val latent = if (emb != null && inSwapperEngine.hasEmap) {
                inSwapperEngine.projectEmbeddingToLatent(emb)
            } else {
                null
            }
            Pair(emb, latent)
        } finally {
            mat.release()
        }
    }

    /**
     * Processes a single camera frame end-to-end and returns the composited output Bitmap + telemetry.
     */
    fun processCameraFrame(
        rawCameraBitmap: Bitmap,
        rotationDegrees: Int,
        mirrorHorizontally: Boolean,
        config: SwapConfig
    ): FrameOutput = lock.withLock {
        val frameStartNs = SystemClock.elapsedRealtimeNanos()
        val nowMs = SystemClock.uptimeMillis()

        // 1. Orient camera frame upright (portrait) using OpenCV native SIMD rotate + flip
        Utils.bitmapToMat(rawCameraBitmap, rawRgbaMat)
        when ((rotationDegrees % 360 + 360) % 360) {
            90 -> Core.rotate(rawRgbaMat, orientedRgbaMat, Core.ROTATE_90_CLOCKWISE)
            180 -> Core.rotate(rawRgbaMat, orientedRgbaMat, Core.ROTATE_180)
            270 -> Core.rotate(rawRgbaMat, orientedRgbaMat, Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> rawRgbaMat.copyTo(orientedRgbaMat)
        }
        if (mirrorHorizontally) {
            Core.flip(orientedRgbaMat, orientedRgbaMat, 1)
        }

        val frameW = orientedRgbaMat.cols()
        val frameH = orientedRgbaMat.rows()
        Imgproc.cvtColor(orientedRgbaMat, workingRgbMat, Imgproc.COLOR_RGBA2RGB)

        var landmarkMs = 0f
        var inferenceMs = 0f
        var blendMs = 0f
        var faceDetected = false
        var activeModeLabel = "Camera gốc"
        var activeBackendLabel = "—"

        val target = activeTargetFace
        val shouldRunTracker = mediaPipeTracker.isReady &&
            (config.showLandmarksOverlay || (config.swapEnabled && target != null))

        if (shouldRunTracker) {
            val mpBmp = ensureBitmap(mediaPipeBitmap, frameW, frameH).also { mediaPipeBitmap = it }
            Utils.matToBitmap(orientedRgbaMat, mpBmp)

            val lmStartNs = SystemClock.elapsedRealtimeNanos()
            val rawLandmarks = mediaPipeTracker.detectVideoFrame(mpBmp, nowMs)
            landmarkMs = (SystemClock.elapsedRealtimeNanos() - lmStartNs) / 1_000_000f

            if (rawLandmarks != null) {
                faceDetected = true
                val landmarks = if (config.temporalSmoothing) {
                    landmarkSmoother.filter(rawLandmarks, nowMs)
                } else {
                    rawLandmarks
                }

                if (config.swapEnabled && target != null) {
                    val canRunAi = inSwapperEngine.isReady && target.inSwapperLatent != null
                    val runAiMode = config.swapMode == SwapMode.AI_INSWAPPER && canRunAi

                    if (runAiMode) {
                        activeModeLabel = "AI InSwapper 128"
                        activeBackendLabel = inSwapperEngine.activeBackendLabel

                        val infStartNs = SystemClock.elapsedRealtimeNanos()
                        val kps5 = FaceAlignment.extractFiveKeypoints(landmarks, frameW, frameH)
                        val m128 = FaceAlignment.estimateSimilarityTransform(kps5, FaceAlignment.ARCFACE_DST_128)
                        val invM128 = m128?.let { FaceAlignment.invertSimilarityTransform(it) }

                        if (m128 != null && invM128 != null) {
                            val affineMat = FaceAlignment.toAffineMat(m128)
                            try {
                                Imgproc.warpAffine(
                                    workingRgbMat,
                                    aligned128RgbMat,
                                    affineMat,
                                    Size(
                                        InSwapperEngine.INPUT_SIZE.toDouble(),
                                        InSwapperEngine.INPUT_SIZE.toDouble()
                                    ),
                                    Imgproc.INTER_LINEAR,
                                    Core.BORDER_CONSTANT,
                                    Scalar(0.0, 0.0, 0.0)
                                )
                            } finally {
                                affineMat.release()
                            }

                            val swappedOk = inSwapperEngine.swapAlignedFace(
                                targetAligned128Rgb = aligned128RgbMat,
                                sourceLatent = target.inSwapperLatent!!,
                                outSwapped128Rgb = swapped128RgbMat
                            )
                            inferenceMs = (SystemClock.elapsedRealtimeNanos() - infStartNs) / 1_000_000f

                            if (swappedOk) {
                                val blendStartNs = SystemClock.elapsedRealtimeNanos()
                                blender.blendInSwapperResult(
                                    frameRgb = workingRgbMat,
                                    swapped128Rgb = swapped128RgbMat,
                                    invAffineToFrame = invM128,
                                    landmarks = landmarks,
                                    config = config
                                )
                                if (config.splitComparison) {
                                    blender.drawSplitDivider(workingRgbMat)
                                }
                                blendMs = (SystemClock.elapsedRealtimeNanos() - blendStartNs) / 1_000_000f
                            }
                        }
                    } else if (target.meshLandmarks != null && target.delaunayTriangles != null) {
                        activeModeLabel = if (config.swapMode == SwapMode.AI_INSWAPPER) {
                            "Lưới 3D (Chờ ONNX)"
                        } else {
                            "Biến dạng lưới 3D"
                        }
                        activeBackendLabel = "OpenCV SIMD"

                        val blendStartNs = SystemClock.elapsedRealtimeNanos()
                        meshWarpEngine.warpAndBlend(
                            frameRgb = workingRgbMat,
                            liveLandmarks = landmarks,
                            targetFace = target,
                            blender = blender,
                            config = config
                        )
                        if (config.splitComparison) {
                            blender.drawSplitDivider(workingRgbMat)
                        }
                        blendMs = (SystemClock.elapsedRealtimeNanos() - blendStartNs) / 1_000_000f
                    }
                } else if (!config.swapEnabled) {
                    activeModeLabel = "Đang tắt đổi mặt"
                } else {
                    activeModeLabel = "Chưa chọn khuôn mặt đích"
                }

                if (config.showLandmarksOverlay) {
                    blender.drawLandmarksDebug(workingRgbMat, landmarks)
                }
            } else {
                activeModeLabel = if (!config.swapEnabled) "Đang tắt đổi mặt" else "Đưa mặt vào khung hình"
            }
        } else if (!mediaPipeTracker.isReady) {
            activeModeLabel = "Cần tải MediaPipe model"
        }

        // Convert final RGB back into RGBA and copy to alternating display Bitmap buffer
        Imgproc.cvtColor(workingRgbMat, orientedRgbaMat, Imgproc.COLOR_RGB2RGBA)
        val outBitmap = if (useBufferA) {
            ensureBitmap(displayBitmapA, frameW, frameH).also { displayBitmapA = it }
        } else {
            ensureBitmap(displayBitmapB, frameW, frameH).also { displayBitmapB = it }
        }
        useBufferA = !useBufferA
        Utils.matToBitmap(orientedRgbaMat, outBitmap)

        // Update smooth telemetry stats
        val totalMs = (SystemClock.elapsedRealtimeNanos() - frameStartNs) / 1_000_000f
        val deltaMs = (nowMs - lastFrameTickMs).coerceAtLeast(1L)
        val instantFps = if (lastFrameTickMs == 0L) 0f else (1000f / deltaMs).coerceIn(0f, 120f)
        lastFrameTickMs = nowMs

        val alpha = 0.2f
        emaFps = if (emaFps == 0f) instantFps else emaFps * (1f - alpha) + instantFps * alpha
        emaTotalMs = if (emaTotalMs == 0f) totalMs else emaTotalMs * (1f - alpha) + totalMs * alpha
        emaLandmarkMs = emaLandmarkMs * (1f - alpha) + landmarkMs * alpha
        emaInferenceMs = emaInferenceMs * (1f - alpha) + inferenceMs * alpha
        emaBlendMs = emaBlendMs * (1f - alpha) + blendMs * alpha

        FrameOutput(
            bitmap = outBitmap,
            stats = TelemetryStats(
                fps = emaFps,
                totalFrameMs = emaTotalMs,
                landmarkMs = emaLandmarkMs,
                inferenceMs = emaInferenceMs,
                blendMs = emaBlendMs,
                faceDetected = faceDetected,
                activeModeLabel = activeModeLabel,
                activeBackendLabel = activeBackendLabel,
                emapReady = inSwapperEngine.hasEmap,
                frameWidth = frameW,
                frameHeight = frameH
            )
        )
    }

    private fun ensureBitmap(existing: Bitmap?, w: Int, h: Int): Bitmap {
        if (existing != null && !existing.isRecycled && existing.width == w && existing.height == h) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
    }

    fun release() = lock.withLock {
        mediaPipeTracker.close()
        arcFaceRecognizer.close()
        inSwapperEngine.close()
        blender.release()
        meshWarpEngine.release()
        rawRgbaMat.release()
        orientedRgbaMat.release()
        workingRgbMat.release()
        aligned128RgbMat.release()
        swapped128RgbMat.release()
        mediaPipeBitmap?.recycle()
        displayBitmapA?.recycle()
        displayBitmapB?.recycle()
        mediaPipeBitmap = null
        displayBitmapA = null
        displayBitmapB = null
    }
}
