package com.liveswap.ai.ui

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.liveswap.ai.LiveSwapApp
import com.liveswap.ai.ai.FaceSwapPipeline
import com.liveswap.ai.data.ModelManager
import com.liveswap.ai.data.TargetFaceRepository
import com.liveswap.ai.gpu.GpuSwapFrameData
import com.liveswap.ai.model.ExecutionBackend
import com.liveswap.ai.model.ModelId
import com.liveswap.ai.model.ModelStatus
import com.liveswap.ai.model.SwapConfig
import com.liveswap.ai.model.SwapMode
import com.liveswap.ai.model.TargetFaceProfile
import com.liveswap.ai.model.TelemetryStats
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class LiveSwapUiState(
    val config: SwapConfig = SwapConfig(),
    val targetFaces: List<TargetFaceProfile> = emptyList(),
    val selectedFaceId: String? = null,
    val telemetry: TelemetryStats = TelemetryStats(),
    val isBusyImportingFace: Boolean = false,
    val isInitializingEngine: Boolean = false,
    val showTuningPanel: Boolean = false,
    val showModelSheet: Boolean = false,
    val statusBanner: String? = null,
    val mediaPipeReady: Boolean = false,
    val arcFaceReady: Boolean = false,
    val inSwapperReady: Boolean = false,
    val openCvReady: Boolean = LiveSwapApp.isOpenCvLoaded
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    companion object {
        private const val TAG = "MainViewModel"
    }

    private val modelManager = ModelManager(application)
    private val faceRepository = TargetFaceRepository(application)
    private val pipeline = FaceSwapPipeline(application)

    private val _uiState = MutableStateFlow(LiveSwapUiState())
    val uiState: StateFlow<LiveSwapUiState> = _uiState.asStateFlow()

    val modelStatuses: StateFlow<Map<ModelId, ModelStatus>> = modelManager.statuses

    init {
        initializeEverything()
    }

    private fun initializeEverything() {
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update { it.copy(isInitializingEngine = true) }

            modelManager.refreshAllStatuses()
            initializeInstalledModels(requestedBackend = _uiState.value.config.backend)

            val savedProfiles = faceRepository.getAllProfiles()
            _uiState.update {
                it.copy(
                    targetFaces = savedProfiles,
                    isInitializingEngine = false
                )
            }

            if (savedProfiles.isNotEmpty()) {
                selectTargetFace(savedProfiles.first().id)
            } else if (!pipeline.isMediaPipeReady) {
                _uiState.update {
                    it.copy(
                        showModelSheet = true,
                        statusBanner = "Hãy tải hoặc nhập model AI để chạy tăng tốc GPU/NPU."
                    )
                }
            }
        }
    }

    private fun initializeInstalledModels(requestedBackend: ExecutionBackend) {
        if (modelManager.isModelReady(ModelId.MEDIAPIPE_FACE_LANDMARKER) && !pipeline.isMediaPipeReady) {
            pipeline.initializeMediaPipe(modelManager.getModelFile(ModelId.MEDIAPIPE_FACE_LANDMARKER))
        }
        if (modelManager.isModelReady(ModelId.INSIGHTFACE_ARCFACE) && !pipeline.isArcFaceReady) {
            pipeline.initializeArcFace(modelManager.getModelFile(ModelId.INSIGHTFACE_ARCFACE))
        }
        if (modelManager.isModelReady(ModelId.INSWAPPER_128)) {
            pipeline.initializeInSwapper(
                modelFile = modelManager.getModelFile(ModelId.INSWAPPER_128),
                emapCacheFile = modelManager.emapCacheFile,
                backend = requestedBackend
            )
        }
        syncEngineFlags()
    }

    private fun syncEngineFlags() {
        _uiState.update {
            it.copy(
                mediaPipeReady = pipeline.isMediaPipeReady,
                arcFaceReady = pipeline.isArcFaceReady,
                inSwapperReady = pipeline.isInSwapperReady,
                telemetry = it.telemetry.copy(
                    mediaPipeDelegate = pipeline.mediaPipeTracker.activeDelegateLabel,
                    activeBackendLabel = pipeline.inSwapperEngine.activeBackendLabel,
                    emapReady = pipeline.inSwapperEngine.hasEmap
                )
            )
        }
    }

    /**
     * Runs on CameraX's background AI worker thread (decoupled from the 60 FPS GPU camera preview).
     * Returns [GpuSwapFrameData] ready to hand directly to OpenGL ES 3.0.
     */
    fun processAnalysisFrameForGpu(
        rawBitmap: Bitmap,
        rotationDegrees: Int,
        isFrontLens: Boolean
    ): GpuSwapFrameData {
        val currentConfig = _uiState.value.config
        val shouldMirror = isFrontLens && currentConfig.mirrorFrontCamera

        val outcome = pipeline.analyzeCameraFrameForGpu(
            rawCameraBitmap = rawBitmap,
            rotationDegrees = rotationDegrees,
            mirrorHorizontally = shouldMirror,
            config = currentConfig
        )

        _uiState.update { state ->
            state.copy(
                telemetry = state.telemetry.copy(
                    aiFps = outcome.aiFps,
                    landmarkMs = outcome.landmarkMs,
                    inferenceMs = outcome.inferenceMs,
                    faceDetected = outcome.gpuFrame.faceDetected,
                    activeModeLabel = outcome.activeModeLabel,
                    activeBackendLabel = outcome.activeBackendLabel,
                    mediaPipeDelegate = pipeline.mediaPipeTracker.activeDelegateLabel,
                    emapReady = pipeline.inSwapperEngine.hasEmap
                )
            )
        }

        return outcome.gpuFrame
    }

    fun onGpuRenderMetrics(renderFps: Float, compositeMs: Float) {
        _uiState.update { state ->
            state.copy(
                telemetry = state.telemetry.copy(
                    renderFps = renderFps,
                    gpuCompositeMs = compositeMs
                )
            )
        }
    }

    // ---- Config & Real-Time GPU Shader Controls ----

    fun updateConfig(transform: (SwapConfig) -> SwapConfig) {
        val previous = _uiState.value.config
        val updated = transform(previous)
        _uiState.update { it.copy(config = updated) }

        if (updated.useFrontCamera != previous.useFrontCamera ||
            updated.mirrorFrontCamera != previous.mirrorFrontCamera
        ) {
            pipeline.resetSmoothing()
        }

        if (updated.backend != previous.backend && modelManager.isModelReady(ModelId.INSWAPPER_128)) {
            reloadInSwapperBackend(updated.backend)
        }
    }

    fun setSwapMode(mode: SwapMode) {
        if (mode == SwapMode.AI_INSWAPPER && !pipeline.isInSwapperReady) {
            postBanner("Chưa đủ model ONNX (ArcFace + InSwapper). Mở Quản lý Model để tải bản FP16.")
        }
        updateConfig { it.copy(swapMode = mode) }
    }

    fun toggleSwapEnabled() = updateConfig { it.copy(swapEnabled = !it.swapEnabled) }
    fun flipCamera() = updateConfig { it.copy(useFrontCamera = !it.useFrontCamera) }
    fun toggleSplitComparison() = updateConfig { it.copy(splitComparison = !it.splitComparison) }

    fun resetSlidersToDefault() {
        updateConfig {
            it.copy(
                colorMatchStrength = 0.72f,
                maskFeather = 0.55f,
                brightnessOffset = 0.0f,
                blendOpacity = 1.0f,
                sharpenStrength = 0.30f,
                keepRealEyes = false,
                keepRealMouth = false
            )
        }
        postBanner("Đã khôi phục thanh trượt mặc định")
    }

    fun setShowTuningPanel(show: Boolean) {
        _uiState.update { it.copy(showTuningPanel = show, showModelSheet = if (show) false else it.showModelSheet) }
    }

    fun setShowModelSheet(show: Boolean) {
        _uiState.update { it.copy(showModelSheet = show, showTuningPanel = if (show) false else it.showTuningPanel) }
    }

    fun clearBanner() {
        _uiState.update { it.copy(statusBanner = null) }
    }

    fun reportError(msg: String) {
        postBanner(msg)
    }

    private fun postBanner(msg: String) {
        _uiState.update { it.copy(statusBanner = msg) }
    }

    private fun reloadInSwapperBackend(backend: ExecutionBackend) {
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update { it.copy(isInitializingEngine = true) }
            val result = pipeline.initializeInSwapper(
                modelFile = modelManager.getModelFile(ModelId.INSWAPPER_128),
                emapCacheFile = modelManager.emapCacheFile,
                backend = backend
            )
            syncEngineFlags()
            _uiState.update { it.copy(isInitializingEngine = false) }
            result.onSuccess { active ->
                postBanner("Đã nạp AI InSwapper trên phần cứng: $active")
            }.onFailure { err ->
                postBanner("Lỗi chuyển backend: ${err.localizedMessage}")
            }
        }
    }

    // ---- Target Face Library ----

    fun importTargetFaceFromUri(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            if (!pipeline.isMediaPipeReady) {
                postBanner("Cần tải MediaPipe Face Landmarker (~3.7 MB) trước khi thêm ảnh mẫu.")
                _uiState.update { it.copy(showModelSheet = true) }
                return@launch
            }

            _uiState.update { it.copy(isBusyImportingFace = true) }
            val nextIdx = _uiState.value.targetFaces.size + 1
            val res = faceRepository.importPortrait(
                uri = uri,
                displayName = "Mẫu #$nextIdx",
                pipeline = pipeline
            )

            res.onSuccess { loaded ->
                val profiles = faceRepository.getAllProfiles()
                pipeline.setActiveTargetFace(loaded)
                _uiState.update {
                    it.copy(
                        targetFaces = profiles,
                        selectedFaceId = loaded.profile.id,
                        config = it.config.copy(swapEnabled = true),
                        isBusyImportingFace = false
                    )
                }
                val suffix = if (loaded.inSwapperLatent != null) {
                    "Vector AI QNN GPU/NPU sẵn sàng!"
                } else {
                    "Sẵn sàng chạy Lưới 3D GPU 60 FPS!"
                }
                postBanner("Đã thêm ${loaded.profile.displayName}. $suffix")
            }.onFailure { err ->
                _uiState.update { it.copy(isBusyImportingFace = false) }
                postBanner(err.localizedMessage ?: "Không thể phân tích ảnh chân dung này")
            }
        }
    }

    fun selectTargetFace(profileId: String?) {
        if (profileId == null) {
            pipeline.setActiveTargetFace(null)
            _uiState.update { it.copy(selectedFaceId = null) }
            return
        }

        val profile = _uiState.value.targetFaces.find { it.id == profileId } ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val loaded = faceRepository.loadTargetFace(profile, pipeline)
            if (loaded != null) {
                pipeline.setActiveTargetFace(loaded)
                _uiState.update {
                    it.copy(
                        targetFaces = faceRepository.getAllProfiles(),
                        selectedFaceId = profileId,
                        config = it.config.copy(swapEnabled = true)
                    )
                }
            } else {
                postBanner("Không thể tải khuôn mặt ${profile.displayName}")
            }
        }
    }

    fun deleteTargetFace(profileId: String) {
        viewModelScope.launch(Dispatchers.IO) {
            val remaining = faceRepository.deleteProfile(profileId)
            val wasSelected = _uiState.value.selectedFaceId == profileId
            if (wasSelected) pipeline.setActiveTargetFace(null)
            _uiState.update {
                it.copy(
                    targetFaces = remaining,
                    selectedFaceId = if (wasSelected) null else it.selectedFaceId
                )
            }
            if (wasSelected && remaining.isNotEmpty()) {
                selectTargetFace(remaining.first().id)
            }
        }
    }

    // ---- Model Manager ----

    fun downloadModel(id: ModelId) {
        viewModelScope.launch(Dispatchers.IO) {
            val res = modelManager.downloadModel(id)
            res.onSuccess { file -> onModelInstalled(id, file) }
                .onFailure { err -> postBanner("Tải ${id.title} thất bại: ${err.localizedMessage}") }
        }
    }

    fun importLocalModel(id: ModelId, uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            val res = modelManager.importLocalModel(id, uri)
            res.onSuccess { file -> onModelInstalled(id, file) }
                .onFailure { err -> postBanner("Nhập ${id.title} thất bại: ${err.localizedMessage}") }
        }
    }

    fun cancelModelDownload(id: ModelId) = modelManager.cancelDownload(id)

    fun deleteModel(id: ModelId) {
        viewModelScope.launch(Dispatchers.IO) {
            modelManager.deleteModel(id)
            when (id) {
                ModelId.MEDIAPIPE_FACE_LANDMARKER -> pipeline.mediaPipeTracker.close()
                ModelId.INSIGHTFACE_ARCFACE -> pipeline.arcFaceRecognizer.close()
                ModelId.INSWAPPER_128 -> pipeline.inSwapperEngine.close()
            }
            syncEngineFlags()
        }
    }

    fun updateModelUrl(id: ModelId, url: String) = modelManager.updateCustomUrl(id, url)

    private suspend fun onModelInstalled(id: ModelId, file: File) {
        _uiState.update { it.copy(isInitializingEngine = true) }
        val initResult: Result<Any> = when (id) {
            ModelId.MEDIAPIPE_FACE_LANDMARKER -> pipeline.initializeMediaPipe(file)
            ModelId.INSIGHTFACE_ARCFACE -> pipeline.initializeArcFace(file)
            ModelId.INSWAPPER_128 -> pipeline.initializeInSwapper(
                modelFile = file,
                emapCacheFile = modelManager.emapCacheFile,
                backend = _uiState.value.config.backend
            )
        }

        syncEngineFlags()

        val currentSelectedId = _uiState.value.selectedFaceId
        if (currentSelectedId != null && (id == ModelId.INSIGHTFACE_ARCFACE || id == ModelId.INSWAPPER_128)) {
            val profile = _uiState.value.targetFaces.find { it.id == currentSelectedId }
            if (profile != null) {
                faceRepository.loadTargetFace(profile, pipeline)?.let { loaded ->
                    pipeline.setActiveTargetFace(loaded)
                }
                _uiState.update { it.copy(targetFaces = faceRepository.getAllProfiles()) }
            }
        }

        _uiState.update { it.copy(isInitializingEngine = false) }
        initResult.onSuccess { info ->
            val extra = if (info is String) " ($info)" else ""
            postBanner("${id.title} sẵn sàng$extra!")
        }.onFailure { err ->
            postBanner("Đã lưu file nhưng lỗi khởi tạo ${id.title}: ${err.localizedMessage}")
        }
    }

    // ---- GPU Framebuffer Snapshot Saving ----

    fun saveGpuSnapshotToGallery(bitmap: Bitmap?) {
        if (bitmap == null || bitmap.isRecycled) {
            postBanner("Không thể chụp khung hình GPU hiện tại.")
            return
        }

        viewModelScope.launch(Dispatchers.IO) {
            try {
                val fileName = "LiveSwap_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg"
                saveBitmapToPictures(bitmap, fileName)
                withContext(Dispatchers.Main) {
                    postBanner("Đã lưu ảnh vào Pictures/LiveSwapAI/$fileName")
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed saving GPU snapshot", e)
                postBanner("Lỗi lưu ảnh: ${e.localizedMessage}")
            } finally {
                bitmap.recycle()
            }
        }
    }

    private fun saveBitmapToPictures(bitmap: Bitmap, fileName: String) {
        val resolver = getApplication<Application>().contentResolver
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/LiveSwapAI")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("MediaStore trả về URI rỗng")
            resolver.openOutputStream(uri)?.use { os ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, os)
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            resolver.update(uri, values, null, null)
        } else {
            @Suppress("DEPRECATION")
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
                "LiveSwapAI"
            ).apply { mkdirs() }
            FileOutputStream(File(dir, fileName)).use { fos ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, fos)
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        pipeline.release()
    }
}
