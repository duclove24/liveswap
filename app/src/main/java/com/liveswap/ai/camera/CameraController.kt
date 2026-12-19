package com.liveswap.ai.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.liveswap.ai.model.AnalysisResolution
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max
import kotlin.math.min

/**
 * Dual-stream CameraX controller for zero-stutter 60 FPS GPU preview + parallel AI inference:
 * 1. `Preview` UseCase streams directly into OpenGL ES 3.0 `SurfaceTexture` (zero-copy OES GPU).
 * 2. `ImageAnalysis` UseCase streams matching 4:3 FOV frames asynchronously to MediaPipe + QNN AI.
 */
class CameraController(private val context: Context) {

    companion object {
        private const val TAG = "CameraController"
    }

    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "LiveSwap-AIWorker").apply {
            priority = Thread.MAX_PRIORITY
        }
    }

    private var cameraProvider: ProcessCameraProvider? = null
    private val isAnalyzing = AtomicBoolean(false)

    fun startCamera(
        lifecycleOwner: LifecycleOwner,
        surfaceTexture: SurfaceTexture,
        useFrontCamera: Boolean,
        resolution: AnalysisResolution,
        onPreviewGeometry: (portraitW: Int, portraitH: Int, isFrontLens: Boolean) -> Unit,
        onAnalysisFrame: (bitmap: Bitmap, rotationDegrees: Int, isFrontLens: Boolean) -> Unit,
        onError: (String) -> Unit
    ) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                bindDualUseCases(
                    provider = provider,
                    lifecycleOwner = lifecycleOwner,
                    surfaceTexture = surfaceTexture,
                    useFrontCamera = useFrontCamera,
                    resolution = resolution,
                    onPreviewGeometry = onPreviewGeometry,
                    onAnalysisFrame = onAnalysisFrame
                )
            } catch (e: Exception) {
                Log.e(TAG, "Failed to bind dual CameraX streams", e)
                onError("Không thể khởi động camera: ${e.localizedMessage}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun bindDualUseCases(
        provider: ProcessCameraProvider,
        lifecycleOwner: LifecycleOwner,
        surfaceTexture: SurfaceTexture,
        useFrontCamera: Boolean,
        resolution: AnalysisResolution,
        onPreviewGeometry: (Int, Int, Boolean) -> Unit,
        onAnalysisFrame: (Bitmap, Int, Boolean) -> Unit
    ) {
        val preferredSelector = if (useFrontCamera) {
            CameraSelector.DEFAULT_FRONT_CAMERA
        } else {
            CameraSelector.DEFAULT_BACK_CAMERA
        }

        val cameraSelector = when {
            provider.hasCamera(preferredSelector) -> preferredSelector
            provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) -> CameraSelector.DEFAULT_BACK_CAMERA
            else -> CameraSelector.DEFAULT_FRONT_CAMERA
        }
        val actualIsFront = cameraSelector == CameraSelector.DEFAULT_FRONT_CAMERA

        // 1. Crisp 4:3 HD Preview directly into GPU SurfaceTexture (matches ImageAnalysis FOV 1:1!)
        val previewResolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(1280, 960),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                )
            )
            .build()

        val preview = Preview.Builder()
            .setResolutionSelector(previewResolutionSelector)
            .setTargetRotation(Surface.ROTATION_0)
            .build()

        preview.setSurfaceProvider { request ->
            val res = request.resolution
            surfaceTexture.setDefaultBufferSize(res.width, res.height)
            // Portrait orientation dims (sensor is natively landscape)
            val portraitW = min(res.width, res.height)
            val portraitH = max(res.width, res.height)
            onPreviewGeometry(portraitW, portraitH, actualIsFront)

            val surface = Surface(surfaceTexture)
            request.provideSurface(surface, ContextCompat.getMainExecutor(context)) {
                surface.release()
            }
        }

        // 2. Fast async 4:3 ImageAnalysis feeding MediaPipe GPU + QNN AI worker
        val analysisTargetSize = Size(resolution.height, resolution.width)
        val analysisResolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    analysisTargetSize,
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                )
            )
            .build()

        val imageAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(analysisResolutionSelector)
            .setTargetRotation(Surface.ROTATION_0)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
            if (!isAnalyzing.compareAndSet(false, true)) {
                imageProxy.close()
                return@setAnalyzer
            }

            try {
                val rotation = imageProxy.imageInfo.rotationDegrees
                val bitmap = imageProxy.toBitmap()
                try {
                    onAnalysisFrame(bitmap, rotation, actualIsFront)
                } finally {
                    bitmap.recycle()
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Error analyzing camera frame", t)
            } finally {
                imageProxy.close()
                isAnalyzing.set(false)
            }
        }

        provider.unbindAll()
        provider.bindToLifecycle(lifecycleOwner, cameraSelector, preview, imageAnalysis)
        Log.i(TAG, "Dual CameraX streams bound: front=$actualIsFront, analysis=${resolution.label}")
    }

    fun stopCamera() {
        runCatching { cameraProvider?.unbindAll() }
    }

    fun shutdown() {
        stopCamera()
        analysisExecutor.shutdownNow()
    }
}
