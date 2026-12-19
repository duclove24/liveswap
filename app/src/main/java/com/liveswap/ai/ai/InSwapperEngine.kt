package com.liveswap.ai.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.util.Half
import android.util.Log
import com.liveswap.ai.model.ExecutionBackend
import org.opencv.core.Mat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.util.EnumSet
import kotlin.math.sqrt

/**
 * Hardware-accelerated InSwapper 128 engine built on **ONNX Runtime Qualcomm QNN**.
 *
 * Designed specifically for Snapdragon 8 Gen 3 (OnePlus Ace 5):
 * - **QNN Adreno GPU (`libQnnGpu.so`)**: Runs FP16/FP32 graphs directly on Adreno 750 OpenCL GPU.
 * - **QNN Hexagon NPU (`libQnnHtp.so`)**: Runs FP16 graphs on Hexagon V75 NPU in `burst` mode.
 * - Safe automatic cascade: QNN GPU -> QNN NPU -> NNAPI FP16 -> XNNPACK -> CPU.
 * - Outputs raw 128x128 RGB bytes directly for zero-copy OpenGL ES 3.0 GPU texture upload.
 */
class InSwapperEngine(context: Context) {

    companion object {
        private const val TAG = "InSwapperEngine"
        const val INPUT_SIZE = 128
        const val PIXEL_COUNT = INPUT_SIZE * INPUT_SIZE // 16,384
        const val RGB_BYTE_SIZE = PIXEL_COUNT * 3       // 49,152 bytes
        private const val LATENT_DIM = 512
    }

    private val nativeLibDir: String = context.applicationInfo.nativeLibraryDir
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    @Volatile
    private var session: OrtSession? = null

    @Volatile
    private var emapMatrix: FloatArray? = null

    @Volatile
    var activeBackendLabel: String = "—"
        private set

    private var targetInputName: String = "target"
    private var sourceInputName: String = "source"
    private var targetIsFp16: Boolean = false
    private var sourceIsFp16: Boolean = false

    // Pre-allocated DirectByteBuffers & byte buffers (zero per-frame GC stalls)
    val inputRgbBytes = ByteArray(RGB_BYTE_SIZE)
    val outputRgbBytes = ByteArray(RGB_BYTE_SIZE)

    private val targetFloatBuf: FloatBuffer =
        ByteBuffer.allocateDirect(3 * PIXEL_COUNT * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val targetHalfBuf: ShortBuffer =
        ByteBuffer.allocateDirect(3 * PIXEL_COUNT * 2).order(ByteOrder.nativeOrder()).asShortBuffer()

    private val sourceFloatBuf: FloatBuffer =
        ByteBuffer.allocateDirect(LATENT_DIM * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val sourceHalfBuf: ShortBuffer =
        ByteBuffer.allocateDirect(LATENT_DIM * 2).order(ByteOrder.nativeOrder()).asShortBuffer()

    private val targetShape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
    private val sourceShape = longArrayOf(1L, LATENT_DIM.toLong())

    val isReady: Boolean
        get() = session != null && emapMatrix != null

    val hasEmap: Boolean
        get() = emapMatrix != null

    @Synchronized
    fun initialize(
        modelFile: File,
        emapCacheFile: File,
        requestedBackend: ExecutionBackend
    ): Result<String> {
        close()
        if (!modelFile.exists() || modelFile.length() < 50_000_000L) {
            return Result.failure(IllegalStateException("Không tìm thấy file inswapper_128.onnx hợp lệ"))
        }

        return try {
            emapMatrix = OnnxEmapExtractor.loadOrExtract(modelFile, emapCacheFile)

            val (createdSession, resolvedBackend) = createSessionWithFallback(modelFile, requestedBackend)

            for ((name, nodeInfo) in createdSession.inputInfo) {
                val tensorInfo = nodeInfo.info as? TensorInfo ?: continue
                when (tensorInfo.shape.size) {
                    4 -> {
                        targetInputName = name
                        targetIsFp16 = tensorInfo.type == OnnxJavaType.FLOAT16
                    }
                    2 -> {
                        sourceInputName = name
                        sourceIsFp16 = tensorInfo.type == OnnxJavaType.FLOAT16
                    }
                }
            }

            session = createdSession
            activeBackendLabel = resolvedBackend
            Log.i(
                TAG,
                "InSwapper ready: backend=$resolvedBackend, target=$targetInputName(fp16=$targetIsFp16), source=$sourceInputName(fp16=$sourceIsFp16)"
            )
            Result.success(resolvedBackend)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize InSwapper", t)
            close()
            Result.failure(t)
        }
    }

    private fun resolveQnnLibPath(fileName: String): String {
        val candidate = File(nativeLibDir, fileName)
        return if (candidate.exists()) candidate.absolutePath else fileName
    }

    private fun createSessionWithFallback(
        modelFile: File,
        requested: ExecutionBackend
    ): Pair<OrtSession, String> {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(4, 8)
        val path = modelFile.absolutePath

        val order = when (requested) {
            ExecutionBackend.QNN_GPU -> listOf(
                ExecutionBackend.QNN_GPU,
                ExecutionBackend.QNN_HTP_FP16,
                ExecutionBackend.NNAPI_FP16,
                ExecutionBackend.XNNPACK,
                ExecutionBackend.CPU
            )
            ExecutionBackend.QNN_HTP_FP16 -> listOf(
                ExecutionBackend.QNN_HTP_FP16,
                ExecutionBackend.QNN_GPU,
                ExecutionBackend.NNAPI_FP16,
                ExecutionBackend.XNNPACK,
                ExecutionBackend.CPU
            )
            ExecutionBackend.NNAPI_FP16 -> listOf(
                ExecutionBackend.NNAPI_FP16,
                ExecutionBackend.XNNPACK,
                ExecutionBackend.CPU
            )
            ExecutionBackend.XNNPACK -> listOf(
                ExecutionBackend.XNNPACK,
                ExecutionBackend.CPU
            )
            ExecutionBackend.CPU -> listOf(ExecutionBackend.CPU)
        }

        for (candidate in order) {
            try {
                when (candidate) {
                    ExecutionBackend.QNN_GPU -> {
                        val gpuLib = resolveQnnLibPath("libQnnGpu.so")
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(threads)
                            addQnn(
                                mapOf(
                                    "backend_path" to gpuLib,
                                    "qnn_context_priority" to "high"
                                )
                            )
                        }
                        return env.createSession(path, opts) to "QNN Adreno GPU"
                    }

                    ExecutionBackend.QNN_HTP_FP16 -> {
                        val htpLib = resolveQnnLibPath("libQnnHtp.so")
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(threads)
                            addQnn(
                                mapOf(
                                    "backend_path" to htpLib,
                                    "enable_htp_fp16_precision" to "1",
                                    "htp_performance_mode" to "burst",
                                    "qnn_context_priority" to "high"
                                )
                            )
                        }
                        return env.createSession(path, opts) to "QNN Hexagon NPU"
                    }

                    ExecutionBackend.NNAPI_FP16 -> {
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(threads)
                            addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                        }
                        return env.createSession(path, opts) to "NNAPI FP16"
                    }

                    ExecutionBackend.XNNPACK -> {
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(threads)
                            addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                        }
                        return env.createSession(path, opts) to "XNNPACK (${threads}T)"
                    }

                    ExecutionBackend.CPU -> {
                        val opts = OrtSession.SessionOptions().apply {
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                            setIntraOpNumThreads(threads)
                        }
                        return env.createSession(path, opts) to "CPU (${threads}T)"
                    }
                }
            } catch (e: Throwable) {
                Log.w(TAG, "Backend $candidate unavailable, trying next fallback...", e)
            }
        }

        throw IllegalStateException("Không thể khởi tạo phiên ONNX Runtime trên bất kỳ backend nào")
    }

    /**
     * Projects L2-normalized ArcFace embedding via row-major 512x512 `emap`:
     * `latent = normalize(embedding @ emap)`
     */
    fun projectEmbeddingToLatent(normedArcFaceEmbedding: FloatArray): FloatArray? {
        val emap = emapMatrix ?: return null
        if (normedArcFaceEmbedding.size != LATENT_DIM) return null

        val latent = FloatArray(LATENT_DIM)
        for (row in 0 until LATENT_DIM) {
            val eVal = normedArcFaceEmbedding[row]
            val rowOffset = row * LATENT_DIM
            for (col in 0 until LATENT_DIM) {
                latent[col] += eVal * emap[rowOffset + col]
            }
        }

        var sumSq = 0.0
        for (v in latent) sumSq += v * v
        val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-8f)
        for (i in 0 until LATENT_DIM) latent[i] /= norm
        return latent
    }

    /**
     * Runs face swap inference on [targetAligned128Rgb] and populates [outputRgbBytes]
     * (and keeps [inputRgbBytes] populated for ultra-fast color transfer stats).
     */
    @Synchronized
    fun swapAlignedFaceToBytes(
        targetAligned128Rgb: Mat,
        sourceLatent: FloatArray
    ): Boolean {
        val activeSession = session ?: return false
        if (sourceLatent.size != LATENT_DIM) return false

        targetAligned128Rgb.get(0, 0, inputRgbBytes)

        val targetTensor = buildTargetTensor()
        val sourceTensor = buildSourceTensor(sourceLatent)

        targetTensor.use { tTensor ->
            sourceTensor.use { sTensor ->
                val inputs = mapOf(
                    targetInputName to tTensor,
                    sourceInputName to sTensor
                )
                activeSession.run(inputs).use { results ->
                    val outTensor = results.get(0) as? OnnxTensor ?: return false
                    decodeOutputToRgbBytes(outTensor)
                    return true
                }
            }
        }
    }

    private fun buildTargetTensor(): OnnxTensor {
        val inv255 = 1.0f / 255.0f
        return if (targetIsFp16) {
            for (i in 0 until PIXEL_COUNT) {
                val base = i * 3
                val r = (inputRgbBytes[base].toInt() and 0xFF) * inv255
                val g = (inputRgbBytes[base + 1].toInt() and 0xFF) * inv255
                val b = (inputRgbBytes[base + 2].toInt() and 0xFF) * inv255
                targetHalfBuf.put(i, Half.toHalf(r))
                targetHalfBuf.put(PIXEL_COUNT + i, Half.toHalf(g))
                targetHalfBuf.put(2 * PIXEL_COUNT + i, Half.toHalf(b))
            }
            targetHalfBuf.rewind()
            OnnxTensor.createTensor(env, targetHalfBuf, targetShape, OnnxJavaType.FLOAT16)
        } else {
            for (i in 0 until PIXEL_COUNT) {
                val base = i * 3
                val r = (inputRgbBytes[base].toInt() and 0xFF) * inv255
                val g = (inputRgbBytes[base + 1].toInt() and 0xFF) * inv255
                val b = (inputRgbBytes[base + 2].toInt() and 0xFF) * inv255
                targetFloatBuf.put(i, r)
                targetFloatBuf.put(PIXEL_COUNT + i, g)
                targetFloatBuf.put(2 * PIXEL_COUNT + i, b)
            }
            targetFloatBuf.rewind()
            OnnxTensor.createTensor(env, targetFloatBuf, targetShape)
        }
    }

    private fun buildSourceTensor(sourceLatent: FloatArray): OnnxTensor {
        return if (sourceIsFp16) {
            for (i in 0 until LATENT_DIM) sourceHalfBuf.put(i, Half.toHalf(sourceLatent[i]))
            sourceHalfBuf.rewind()
            OnnxTensor.createTensor(env, sourceHalfBuf, sourceShape, OnnxJavaType.FLOAT16)
        } else {
            sourceFloatBuf.rewind()
            sourceFloatBuf.put(sourceLatent)
            sourceFloatBuf.rewind()
            OnnxTensor.createTensor(env, sourceFloatBuf, sourceShape)
        }
    }

    private fun decodeOutputToRgbBytes(outTensor: OnnxTensor) {
        if (outTensor.info.type == OnnxJavaType.FLOAT16) {
            val sb = outTensor.shortBuffer
            for (i in 0 until PIXEL_COUNT) {
                val r = (Half.toFloat(sb.get(i)).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val g = (Half.toFloat(sb.get(PIXEL_COUNT + i)).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val b = (Half.toFloat(sb.get(2 * PIXEL_COUNT + i)).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val base = i * 3
                outputRgbBytes[base] = r.toByte()
                outputRgbBytes[base + 1] = g.toByte()
                outputRgbBytes[base + 2] = b.toByte()
            }
        } else {
            val fb = outTensor.floatBuffer
            for (i in 0 until PIXEL_COUNT) {
                val r = (fb.get(i).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val g = (fb.get(PIXEL_COUNT + i).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val b = (fb.get(2 * PIXEL_COUNT + i).coerceIn(0f, 1f) * 255f + 0.5f).toInt()
                val base = i * 3
                outputRgbBytes[base] = r.toByte()
                outputRgbBytes[base + 1] = g.toByte()
                outputRgbBytes[base + 2] = b.toByte()
            }
        }
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
        activeBackendLabel = "—"
    }
}
