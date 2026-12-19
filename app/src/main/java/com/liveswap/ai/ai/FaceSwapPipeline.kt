package com.liveswap.ai.ai

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.liveswap.ai.gpu.GpuSwapFrameData
import com.liveswap.ai.model.ExecutionBackend
import com.liveswap.ai.model.LoadedTargetFace
import com.liveswap.ai.model.SwapConfig
import com.liveswap.ai.model.SwapMode
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Decoupled asynchronous AI pipeline running exclusively in the background while the live
 * camera preview renders continuously at 60 FPS on the Adreno 750 OpenGL ES 3.0 GPU.
 *
 * Zero CPU full-frame blending: outputs lightweight [GpuSwapFrameData] (49 KB 128x128 RGB +
 * landmarks + color stats + eye/mouth ellipses) directly to [GpuFaceSwapRenderer].
 */
class FaceSwapPipeline(context: Context) {

    companion object {
        private const val TAG = "FaceSwapPipeline"
    }

    private val lock = ReentrantLock()

    val mediaPipeTracker = MediaPipeTracker(context)
    val arcFaceRecognizer = ArcFaceRecognizer()
    val inSwapperEngine = InSwapperEngine(context)
    private val landmarkSmoother = LandmarkSmoother()

    @Volatile
    private var activeTargetFace: LoadedTargetFace? = null

    // Lightweight reusable Mats (analysis stream only — tiny 480p/360p)
    private var rawRgbaMat = Mat()
    private var orientedRgbaMat = Mat()
    private var workingRgbMat = Mat()
    private var aligned128RgbMat = Mat()
    private var mediaPipeBitmap: Bitmap? = null

    private var swapVersionCounter = 0L

    // Telemetry EMA trackers
    private var emaAiFps = 0f
    private var emaLandmarkMs = 0f
    private var emaInferenceMs = 0f
    private var lastAiTickMs = 0L

    data class AiFrameOutcome(
        val gpuFrame: GpuSwapFrameData,
        val aiFps: Float,
        val landmarkMs: Float,
        val inferenceMs: Float,
        val activeModeLabel: String,
        val activeBackendLabel: String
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

    data class AnalyzedPortrait(
        val landmarks: FloatArray,
        val delaunayTriangles: IntArray,
        val arcFaceEmbedding: FloatArray?,
        val inSwapperLatent: FloatArray?,
        val portraitRgbBytes: ByteArray,
        val width: Int,
        val height: Int,
        val meanRgb: FloatArray,
        val stdRgb: FloatArray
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
        val aligned128 = Mat()
        try {
            Utils.bitmapToMat(portraitBitmap, rgba)
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)

            val triangles = FaceAlignment.computeDelaunayTriangles(landmarks, w, h)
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

            // Compute portrait face skin color stats once for GPU 3D Mesh color matching
            val meanRgb = floatArrayOf(0.55f, 0.45f, 0.40f)
            val stdRgb = floatArrayOf(0.18f, 0.16f, 0.15f)
            val kps5 = FaceAlignment.extractFiveKeypoints(landmarks, w, h)
            val m128 = FaceAlignment.estimateSimilarityTransform(kps5, FaceAlignment.ARCFACE_DST_128)
            if (m128 != null) {
                val affine = FaceAlignment.toAffineMat(m128)
                try {
                    Imgproc.warpAffine(
                        rgb, aligned128, affine,
                        Size(InSwapperEngine.INPUT_SIZE.toDouble(), InSwapperEngine.INPUT_SIZE.toDouble())
                    )
                    val cropBytes = ByteArray(InSwapperEngine.RGB_BYTE_SIZE)
                    aligned128.get(0, 0, cropBytes)
                    FaceAlignment.computeCoreRgbStats(
                        cropBytes, InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE, meanRgb, stdRgb
                    )
                } finally {
                    affine.release()
                }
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
                    height = h,
                    meanRgb = meanRgb,
                    stdRgb = stdRgb
                )
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Failed analyzing portrait", t)
            Result.failure(t)
        } finally {
            rgba.release()
            rgb.release()
            aligned128.release()
        }
    }

    fun computeEmbeddingForRgbBytes(
        rgbBytes: ByteArray,
        width: Int,
        height: Int,
        landmarks: FloatArray
    ): Pair<FloatArray?, FloatArray?> = lock.withLock {
        if (!arcFaceRecognizer.isReady) return Pair(null, null)
        val mat = Mat(height, width, org.opencv.core.CvType.CV_8UC3)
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
     * Analyzes one background camera frame and produces a GPU-ready [GpuSwapFrameData] packet.
     */
    fun analyzeCameraFrameForGpu(
        rawCameraBitmap: Bitmap,
        rotationDegrees: Int,
        mirrorHorizontally: Boolean,
        config: SwapConfig
    ): AiFrameOutcome = lock.withLock {
        val nowMs = SystemClock.uptimeMillis()

        // 1. Orient small analysis frame upright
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
        val camAspect = frameW.toFloat() / frameH.toFloat()

        var landmarkMs = 0f
        var inferenceMs = 0f
        var activeModeLabel = "Camera gốc"
        var activeBackendLabel = "—"

        val target = activeTargetFace
        val shouldTrack = mediaPipeTracker.isReady &&
            (config.showLandmarksOverlay || (config.swapEnabled && target != null))

        if (!shouldTrack) {
            activeModeLabel = when {
                !mediaPipeTracker.isReady -> "Cần tải MediaPipe"
                !config.swapEnabled -> "Đang tắt đổi mặt"
                else -> "Chọn khuôn mặt đích"
            }
            return buildEmptyOutcome(activeModeLabel, activeBackendLabel, nowMs)
        }

        val mpBmp = ensureBitmap(mediaPipeBitmap, frameW, frameH).also { mediaPipeBitmap = it }
        Utils.matToBitmap(orientedRgbaMat, mpBmp)

        val lmStartNs = SystemClock.elapsedRealtimeNanos()
        val rawLandmarks = mediaPipeTracker.detectVideoFrame(mpBmp, nowMs)
        landmarkMs = (SystemClock.elapsedRealtimeNanos() - lmStartNs) / 1_000_000f

        if (rawLandmarks == null) {
            activeModeLabel = "Đưa mặt vào khung hình"
            return buildEmptyOutcome(activeModeLabel, activeBackendLabel, nowMs, landmarkMs)
        }

        val landmarks = (if (config.temporalSmoothing) {
            landmarkSmoother.filter(rawLandmarks, nowMs)
        } else {
            rawLandmarks
        }).clone()

        // Compute oriented eye & mouth ellipses for analytical GPU Fragment Shader cutouts
        val rightEyeEll = FaceAlignment.computeFeatureEllipse(
            landmarks, 33, 133, 159, 145, camAspect, expandX = 1.25f, expandY = 1.65f
        )
        val leftEyeEll = FaceAlignment.computeFeatureEllipse(
            landmarks, 362, 263, 386, 374, camAspect, expandX = 1.25f, expandY = 1.65f
        )
        val mouthEll = FaceAlignment.computeFeatureEllipse(
            landmarks, 61, 291, 0, 17, camAspect, expandX = 1.12f, expandY = 1.25f
        )

        val srcMean = floatArrayOf(0.55f, 0.45f, 0.40f)
        val srcStd = floatArrayOf(0.18f, 0.16f, 0.15f)
        val dstMean = floatArrayOf(0.55f, 0.45f, 0.40f)
        val dstStd = floatArrayOf(0.18f, 0.16f, 0.15f)

        var useAiTexture = false
        var affineTo128Uv: FloatArray? = null
        var swapBytesCopy: ByteArray? = null

        if (config.swapEnabled && target != null) {
            Imgproc.cvtColor(orientedRgbaMat, workingRgbMat, Imgproc.COLOR_RGBA2RGB)

            val kps5 = FaceAlignment.extractFiveKeypoints(landmarks, frameW, frameH)
            val m128 = FaceAlignment.estimateSimilarityTransform(kps5, FaceAlignment.ARCFACE_DST_128)

            if (m128 != null && FaceAlignment.isValidMatrix(m128)) {
                val affineMat = FaceAlignment.toAffineMat(m128)
                try {
                    Imgproc.warpAffine(
                        workingRgbMat,
                        aligned128RgbMat,
                        affineMat,
                        Size(InSwapperEngine.INPUT_SIZE.toDouble(), InSwapperEngine.INPUT_SIZE.toDouble()),
                        Imgproc.INTER_LINEAR,
                        Core.BORDER_CONSTANT,
                        Scalar(0.0, 0.0, 0.0)
                    )
                } finally {
                    affineMat.release()
                }

                val canRunAi = inSwapperEngine.isReady && target.inSwapperLatent != null
                if (config.swapMode == SwapMode.AI_INSWAPPER && canRunAi) {
                    activeModeLabel = "AI InSwapper"
                    activeBackendLabel = inSwapperEngine.activeBackendLabel

                    val infStartNs = SystemClock.elapsedRealtimeNanos()
                    val swappedOk = inSwapperEngine.swapAlignedFaceToBytes(
                        targetAligned128Rgb = aligned128RgbMat,
                        sourceLatent = target.inSwapperLatent!!
                    )
                    inferenceMs = (SystemClock.elapsedRealtimeNanos() - infStartNs) / 1_000_000f

                    if (swappedOk) {
                        // Compute fast color statistics directly on 128x128 input vs swapped output (<0.08ms!)
                        FaceAlignment.computeCoreRgbStats(
                            inSwapperEngine.outputRgbBytes,
                            InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE,
                            srcMean, srcStd
                        )
                        FaceAlignment.computeCoreRgbStats(
                            inSwapperEngine.inputRgbBytes,
                            InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE,
                            dstMean, dstStd
                        )

                        val inv128 = 1.0f / InSwapperEngine.INPUT_SIZE.toFloat()
                        affineTo128Uv = floatArrayOf(
                            (m128[0] * frameW * inv128).toFloat(),
                            (m128[1] * frameH * inv128).toFloat(),
                            (m128[2] * inv128).toFloat(),
                            (m128[3] * frameW * inv128).toFloat(),
                            (m128[4] * frameH * inv128).toFloat(),
                            (m128[5] * inv128).toFloat()
                        )
                        swapBytesCopy = inSwapperEngine.outputRgbBytes.clone()
                        swapVersionCounter++
                        useAiTexture = true
                    }
                } else if (target.meshLandmarks != null && target.delaunayTriangles != null) {
                    activeModeLabel = if (config.swapMode == SwapMode.AI_INSWAPPER) {
                        "Lưới 3D GPU (Chờ ONNX)"
                    } else {
                        "Lưới 3D GPU"
                    }
                    activeBackendLabel = "Adreno OpenGL ES 3.0"

                    // Live camera face stats from aligned128 crop for GPU color match
                    aligned128RgbMat.get(0, 0, inSwapperEngine.inputRgbBytes)
                    FaceAlignment.computeCoreRgbStats(
                        inSwapperEngine.inputRgbBytes,
                        InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE,
                        dstMean, dstStd
                    )
                    System.arraycopy(target.portraitMeanRgb, 0, srcMean, 0, 3)
                    System.arraycopy(target.portraitStdRgb, 0, srcStd, 0, 3)
                    useAiTexture = false
                }
            }
        } else {
            activeModeLabel = if (!config.swapEnabled) "Đang tắt đổi mặt" else "Chọn khuôn mặt đích"
        }

        // Update AI telemetry EMA
        val deltaMs = (nowMs - lastAiTickMs).coerceAtLeast(1L)
        val instAiFps = if (lastAiTickMs == 0L) 0f else (1000f / deltaMs).coerceIn(0f, 120f)
        lastAiTickMs = nowMs
        emaAiFps = if (emaAiFps == 0f) instAiFps else emaAiFps * 0.8f + instAiFps * 0.2f
        emaLandmarkMs = emaLandmarkMs * 0.8f + landmarkMs * 0.2f
        emaInferenceMs = emaInferenceMs * 0.8f + inferenceMs * 0.2f

        val gpuFrame = GpuSwapFrameData(
            faceDetected = true,
            useAiSwapTexture = useAiTexture,
            landmarks = landmarks,
            affineTo128Uv = affineTo128Uv,
            swap128Rgb = swapBytesCopy,
            swap128Version = swapVersionCounter,
            srcMeanRgb = srcMean,
            srcStdRgb = srcStd,
            dstMeanRgb = dstMean,
            dstStdRgb = dstStd,
            rightEyeEllipse = rightEyeEll,
            leftEyeEllipse = leftEyeEll,
            mouthEllipse = mouthEll,
            portraitId = target?.profile?.id,
            portraitRgbBytes = target?.portraitRgbBytes,
            portraitWidth = target?.portraitWidth ?: 0,
            portraitHeight = target?.portraitHeight ?: 0,
            portraitLandmarks = target?.meshLandmarks,
            delaunayTriangles = target?.delaunayTriangles,
            timestampMs = nowMs
        )

        AiFrameOutcome(
            gpuFrame = gpuFrame,
            aiFps = emaAiFps,
            landmarkMs = emaLandmarkMs,
            inferenceMs = emaInferenceMs,
            activeModeLabel = activeModeLabel,
            activeBackendLabel = activeBackendLabel
        )
    }

    private fun buildEmptyOutcome(
        modeLabel: String,
        backendLabel: String,
        nowMs: Long,
        landmarkMs: Float = 0f
    ): AiFrameOutcome {
        val empty = FloatArray(6)
        val dummy = floatArrayOf(0.5f, 0.5f, 0.5f)
        return AiFrameOutcome(
            gpuFrame = GpuSwapFrameData(
                faceDetected = false,
                useAiSwapTexture = false,
                landmarks = FloatArray(0),
                affineTo128Uv = null,
                swap128Rgb = null,
                swap128Version = swapVersionCounter,
                srcMeanRgb = dummy,
                srcStdRgb = dummy,
                dstMeanRgb = dummy,
                dstStdRgb = dummy,
                rightEyeEllipse = empty,
                leftEyeEllipse = empty,
                mouthEllipse = empty,
                portraitId = null,
                portraitRgbBytes = null,
                portraitWidth = 0,
                portraitHeight = 0,
                portraitLandmarks = null,
                delaunayTriangles = null,
                timestampMs = nowMs
            ),
            aiFps = emaAiFps,
            landmarkMs = landmarkMs,
            inferenceMs = 0f,
            activeModeLabel = modeLabel,
            activeBackendLabel = backendLabel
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
        rawRgbaMat.release()
        orientedRgbaMat.release()
        workingRgbMat.release()
        aligned128RgbMat.release()
        mediaPipeBitmap?.recycle()
        mediaPipeBitmap = null
    }
}
