package com.liveswap.ai.data

import android.content.Context
import android.net.Uri
import android.util.Log
import com.liveswap.ai.ai.OnnxEmapExtractor
import com.liveswap.ai.model.ModelId
import com.liveswap.ai.model.ModelInstallState
import com.liveswap.ai.model.ModelStatus
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

/**
 * Manages on-device AI model files inside `context.filesDir/models/`:
 * - `face_landmarker.task` (MediaPipe)
 * - `w600k_r50.onnx` (InsightFace ArcFace)
 * - `inswapper_128.onnx` (InSwapper 128 FP32 or FP16)
 * - `emap.bin` (auto-extracted 512x512 projection matrix cached from `inswapper_128.onnx`)
 *
 * Supports both in-app HTTP streaming downloads (with progress & cancel) and offline local file
 * import via Android Storage Access Framework (SAF).
 */
class ModelManager(private val context: Context) {

    companion object {
        private const val TAG = "ModelManager"
        private const val PREFS_NAME = "liveswap_model_urls"
        private const val EMAP_CACHE_NAME = "emap.bin"
    }

    val modelsDir: File = File(context.filesDir, "models").apply { mkdirs() }
    val emapCacheFile: File = File(modelsDir, EMAP_CACHE_NAME)

    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    private val activeCalls = ConcurrentHashMap<ModelId, Call>()

    private val _statuses = MutableStateFlow(buildInitialStatuses())
    val statuses: StateFlow<Map<ModelId, ModelStatus>> = _statuses.asStateFlow()

    fun getModelFile(id: ModelId): File = File(modelsDir, id.fileName)

    fun isModelReady(id: ModelId): Boolean {
        val f = getModelFile(id)
        return f.exists() && f.length() >= id.minValidBytes
    }

    fun refreshAllStatuses() {
        _statuses.value = buildInitialStatuses()
    }

    fun updateCustomUrl(id: ModelId, newUrl: String) {
        val trimmed = newUrl.trim().ifEmpty { id.defaultUrl }
        prefs.edit().putString(id.name, trimmed).apply()
        updateModelStatus(id) { it.copy(customUrl = trimmed) }
    }

    fun cancelDownload(id: ModelId) {
        activeCalls.remove(id)?.cancel()
        updateModelStatus(id) {
            it.copy(
                state = if (isModelReady(id)) ModelInstallState.READY else ModelInstallState.MISSING,
                progress = 0f,
                statusDetail = "Đã hủy tải xuống"
            )
        }
    }

    fun deleteModel(id: ModelId) {
        cancelDownload(id)
        getModelFile(id).delete()
        if (id == ModelId.INSWAPPER_128) {
            emapCacheFile.delete()
        }
        updateModelStatus(id) {
            it.copy(
                state = ModelInstallState.MISSING,
                fileSizeBytes = 0L,
                progress = 0f,
                statusDetail = "Đã xóa khỏi máy"
            )
        }
    }

    /**
     * Streams a model file from its configured URL into a `.part` temp file, validates that
     * it is a real binary model (not an HTML error page), and atomically moves it into place.
     */
    suspend fun downloadModel(id: ModelId): Result<File> = withContext(Dispatchers.IO) {
        val url = _statuses.value[id]?.customUrl?.trim().orEmpty().ifEmpty { id.defaultUrl }
        val targetFile = getModelFile(id)
        val partFile = File(modelsDir, "${id.fileName}.part")

        updateModelStatus(id) {
            it.copy(
                state = ModelInstallState.DOWNLOADING,
                progress = 0f,
                statusDetail = "Đang kết nối máy chủ..."
            )
        }

        val request = Request.Builder()
            .url(url)
            .header("User-Agent", "LiveSwapAI-Android/1.0")
            .build()

        val call = httpClient.newCall(request)
        activeCalls[id] = call

        try {
            call.execute().use { response ->
                if (!response.isSuccessful) {
                    throw IOException("Máy chủ trả về mã lỗi HTTP ${response.code}")
                }
                val body = response.body ?: throw IOException("Phản hồi rỗng từ máy chủ")
                val contentType = body.contentType()?.toString().orEmpty().lowercase()
                if (contentType.contains("text/html")) {
                    throw IOException("Liên kết trả về trang HTML thay vì file model. Hãy kiểm tra URL tải trực tiếp.")
                }

                val totalBytes = body.contentLength()
                var downloaded = 0L
                var lastProgressUpdate = 0L

                body.byteStream().use { input ->
                    FileOutputStream(partFile).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        var checkedHeader = false
                        while (true) {
                            val read = input.read(buffer)
                            if (read == -1) break
                            if (!checkedHeader && read >= 16) {
                                checkedHeader = true
                                validateBinaryHeader(buffer, read)
                            }
                            output.write(buffer, 0, read)
                            downloaded += read

                            val now = System.currentTimeMillis()
                            if (now - lastProgressUpdate > 150L) {
                                lastProgressUpdate = now
                                val pct = if (totalBytes > 0L) {
                                    (downloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
                                } else {
                                    0f
                                }
                                val detail = if (totalBytes > 0L) {
                                    "${formatMb(downloaded)} / ${formatMb(totalBytes)}"
                                } else {
                                    "Đã tải ${formatMb(downloaded)}"
                                }
                                updateModelStatus(id) {
                                    it.copy(
                                        state = ModelInstallState.DOWNLOADING,
                                        progress = pct,
                                        fileSizeBytes = downloaded,
                                        statusDetail = detail
                                    )
                                }
                            }
                        }
                    }
                }

                if (downloaded < id.minValidBytes) {
                    partFile.delete()
                    throw IOException(
                        "File tải về quá nhỏ (${formatMb(downloaded)}), có thể bị gián đoạn hoặc sai link."
                    )
                }

                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    throw IOException("Không thể lưu file model vào bộ nhớ ứng dụng")
                }

                if (id == ModelId.INSWAPPER_128) {
                    emapCacheFile.delete()
                    updateModelStatus(id) {
                        it.copy(
                            state = ModelInstallState.IMPORTING,
                            progress = 1f,
                            statusDetail = "Đang trích xuất ma trận emap (512×512)..."
                        )
                    }
                    OnnxEmapExtractor.loadOrExtract(targetFile, emapCacheFile)
                }

                updateModelStatus(id) {
                    it.copy(
                        state = ModelInstallState.READY,
                        fileSizeBytes = targetFile.length(),
                        progress = 1f,
                        statusDetail = "Sẵn sàng (${formatMb(targetFile.length())})"
                    )
                }
                Result.success(targetFile)
            }
        } catch (e: Exception) {
            partFile.delete()
            val cancelled = call.isCanceled()
            Log.e(TAG, "Download failed for ${id.fileName}", e)
            updateModelStatus(id) {
                it.copy(
                    state = if (cancelled) {
                        if (isModelReady(id)) ModelInstallState.READY else ModelInstallState.MISSING
                    } else {
                        ModelInstallState.ERROR
                    },
                    progress = 0f,
                    statusDetail = if (cancelled) "Đã hủy tải xuống" else (e.localizedMessage ?: "Lỗi tải xuống")
                )
            }
            Result.failure(e)
        } finally {
            activeCalls.remove(id)
        }
    }

    /**
     * Imports a user-selected local model file from phone storage via SAF [Uri].
     */
    suspend fun importLocalModel(id: ModelId, uri: Uri): Result<File> = withContext(Dispatchers.IO) {
        val targetFile = getModelFile(id)
        val partFile = File(modelsDir, "${id.fileName}.import")

        updateModelStatus(id) {
            it.copy(
                state = ModelInstallState.IMPORTING,
                progress = 0f,
                statusDetail = "Đang sao chép file từ bộ nhớ máy..."
            )
        }

        try {
            val input = context.contentResolver.openInputStream(uri)
                ?: throw IOException("Không thể mở file đã chọn")
            var copied = 0L
            var lastUpdate = 0L

            input.use { src ->
                FileOutputStream(partFile).use { dst ->
                    val buffer = ByteArray(128 * 1024)
                    var checkedHeader = false
                    while (true) {
                        val read = src.read(buffer)
                        if (read == -1) break
                        if (!checkedHeader && read >= 16) {
                            checkedHeader = true
                            validateBinaryHeader(buffer, read)
                        }
                        dst.write(buffer, 0, read)
                        copied += read

                        val now = System.currentTimeMillis()
                        if (now - lastUpdate > 150L) {
                            lastUpdate = now
                            updateModelStatus(id) {
                                it.copy(
                                    state = ModelInstallState.IMPORTING,
                                    fileSizeBytes = copied,
                                    statusDetail = "Đang nhập ${formatMb(copied)}..."
                                )
                            }
                        }
                    }
                }
            }

            if (copied < id.minValidBytes) {
                partFile.delete()
                throw IOException("File chọn có dung lượng quá nhỏ (${formatMb(copied)}), không khớp model ${id.title}.")
            }

            if (targetFile.exists()) targetFile.delete()
            if (!partFile.renameTo(targetFile)) {
                throw IOException("Không thể lưu file vào thư mục model")
            }

            if (id == ModelId.INSWAPPER_128) {
                emapCacheFile.delete()
                updateModelStatus(id) {
                    it.copy(
                        state = ModelInstallState.IMPORTING,
                        statusDetail = "Đang trích xuất ma trận emap (512×512)..."
                    )
                }
                OnnxEmapExtractor.loadOrExtract(targetFile, emapCacheFile)
            }

            updateModelStatus(id) {
                it.copy(
                    state = ModelInstallState.READY,
                    fileSizeBytes = targetFile.length(),
                    progress = 1f,
                    statusDetail = "Đã nhập (${formatMb(targetFile.length())})"
                )
            }
            Result.success(targetFile)
        } catch (e: Exception) {
            partFile.delete()
            Log.e(TAG, "Import failed for ${id.fileName}", e)
            updateModelStatus(id) {
                it.copy(
                    state = ModelInstallState.ERROR,
                    progress = 0f,
                    statusDetail = e.localizedMessage ?: "Lỗi nhập file"
                )
            }
            Result.failure(e)
        }
    }

    private fun validateBinaryHeader(buffer: ByteArray, length: Int) {
        val prefix = String(buffer, 0, minOf(length, 64), Charsets.US_ASCII).trimStart().lowercase()
        if (prefix.startsWith("<!doctype html") || prefix.startsWith("<html") || prefix.startsWith("{\"error")) {
            throw IOException("File nhận được không phải model nhị phân hợp lệ (HTML/JSON error).")
        }
    }

    private fun buildInitialStatuses(): Map<ModelId, ModelStatus> {
        return ModelId.entries.associateWith { id ->
            val f = getModelFile(id)
            val savedUrl = prefs.getString(id.name, id.defaultUrl) ?: id.defaultUrl
            val ready = f.exists() && f.length() >= id.minValidBytes
            ModelStatus(
                id = id,
                state = if (ready) ModelInstallState.READY else ModelInstallState.MISSING,
                fileSizeBytes = if (ready) f.length() else 0L,
                progress = if (ready) 1f else 0f,
                statusDetail = if (ready) "Sẵn sàng (${formatMb(f.length())})" else "Chưa cài đặt",
                customUrl = savedUrl
            )
        }
    }

    private fun updateModelStatus(id: ModelId, transform: (ModelStatus) -> ModelStatus) {
        _statuses.update { map ->
            val current = map[id] ?: ModelStatus(id)
            map + (id to transform(current))
        }
    }

    private fun formatMb(bytes: Long): String {
        return String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
    }
}
