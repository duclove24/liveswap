package com.liveswap.ai.camera

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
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

/**
 * Manages CameraX lifecycle and delivers low-latency RGBA_8888 frames directly
 * into the real-time FaceSwapPipeline using `STRATEGY_KEEP_ONLY_LATEST`.
 */
class CameraController(private val context: Context) {

    companion object {
        private const val TAG = "CameraController"
    }

    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "LiveSwap-CameraAnalysis").apply {
            priority = Thread.MAX_PRIORITY
        }
    }

    private var cameraProvider: ProcessCameraProvider? = null
    private val isProcessing = AtomicBoolean(false)

    fun startCamera(
        lifecycleOwner: LifecycleOwner,
        useFrontCamera: Boolean,
        resolution: AnalysisResolution,
        onFrameAvailable: (bitmap: Bitmap, rotationDegrees: Int, isFrontLens: Boolean) -> Unit,
        onError: (String) -> Unit
    ) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                bindAnalysisUseCase(
                    provider = provider,
                    lifecycleOwner = lifecycleOwner,
                    useFrontCamera = useFrontCamera,
                    resolution = resolution,
                    onFrameAvailable = onFrameAvailable
                )
            } catch (e: Exception) {
                Log.e(TAG, "Failed to bind CameraX", e)
                onError("Không thể khởi động camera: ${e.localizedMessage}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun bindAnalysisUseCase(
        provider: ProcessCameraProvider,
        lifecycleOwner: LifecycleOwner,
        useFrontCamera: Boolean,
        resolution: AnalysisResolution,
        onFrameAvailable: (Bitmap, Int, Boolean) -> Unit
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

        // Camera sensors are natively landscape; specify landscape preferred size matching 4:3 portrait
        val targetSensorSize = Size(resolution.height, resolution.width)
        val resolutionSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    targetSensorSize,
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                )
            )
            .build()

        val imageAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(resolutionSelector)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()

        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
            if (!isProcessing.compareAndSet(false, true)) {
                imageProxy.close()
                return@setAnalyzer
            }

            try {
                val rotation = imageProxy.imageInfo.rotationDegrees
                val bitmap = imageProxy.toBitmap()
                try {
                    onFrameAvailable(bitmap, rotation, actualIsFront)
                } finally {
                    bitmap.recycle()
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Error analyzing camera frame", t)
            } finally {
                imageProxy.close()
                isProcessing.set(false)
            }
        }

        provider.unbindAll()
        provider.bindToLifecycle(lifecycleOwner, cameraSelector, imageAnalysis)
        Log.i(TAG, "CameraX bound: front=$actualIsFront, target=${resolution.label}")
    }

    fun stopCamera() {
        runCatching { cameraProvider?.unbindAll() }
    }

    fun shutdown() {
        stopCamera()
        analysisExecutor.shutdownNow()
    }
}
