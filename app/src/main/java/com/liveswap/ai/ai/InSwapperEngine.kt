package com.liveswap.ai.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import ai.onnxruntime.providers.NNAPIFlags
import android.util.Half
import android.util.Log
import com.liveswap.ai.model.ExecutionBackend
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.ShortBuffer
import java.util.EnumSet
import kotlin.math.sqrt

/**
 * High-performance on-device InSwapper 128 inference engine (`inswapper_128.onnx` / FP16).
 *
 * Key optimizations for OnePlus Ace 5 (Snapdragon 8 Gen 3):
 * - Loads model directly from file path (zero 554 MB JVM heap copy).
 * - Automatically extracts & caches the 512x512 `emap` projection matrix via [OnnxEmapExtractor].
 * - Supports NNAPI (FP16 GPU/NPU acceleration) -> XNNPACK -> CPU with automatic safe fallback.
 * - Pre-allocates reusable DirectByteBuffers and RGB byte arrays to avoid per-frame GC stalls.
 */
class InSwapperEngine {

    companion object {
        private const val TAG = "InSwapperEngine"
        const val INPUT_SIZE = 128
        private const val PIXEL_COUNT = INPUT_SIZE * INPUT_SIZE // 16,384
        private const val LATENT_DIM = 512
    }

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

    // Reusable buffers to keep live frame allocations near zero
    private val inputRgbBytes = ByteArray(PIXEL_COUNT * 3)
    private val outputRgbBytes = ByteArray(PIXEL_COUNT * 3)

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
            // 1. Extract or load cached 512x512 emap matrix first
            emapMatrix = OnnxEmapExtractor.loadOrExtract(modelFile, emapCacheFile)

            // 2. Build ONNX Runtime session with hardware acceleration fallback chain
            val (createdSession, resolvedBackend) = createSessionWithFallback(modelFile, requestedBackend)

            // 3. Dynamically inspect input tensor names & data types (supports both FP32 & FP16 variants)
            for ((name, nodeInfo) in createdSession.inputInfo) {
                val tensorInfo = nodeInfo.info as? TensorInfo ?: continue
                val rank = tensorInfo.shape.size
                if (rank == 4) {
                    targetInputName = name
                    targetIsFp16 = tensorInfo.type == OnnxJavaType.FLOAT16
                } else if (rank == 2) {
                    sourceInputName = name
                    sourceIsFp16 = tensorInfo.type == OnnxJavaType.FLOAT16
                }
            }

            session = createdSession
            activeBackendLabel = resolvedBackend
            Log.i(
                TAG,
                "InSwapper initialized: backend=$resolvedBackend, target=$targetInputName(fp16=$targetIsFp16), source=$sourceInputName(fp16=$sourceIsFp16)"
            )
            Result.success(resolvedBackend)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize InSwapper", t)
            close()
            Result.failure(t)
        }
    }

    private fun createSessionWithFallback(
        modelFile: File,
        requested: ExecutionBackend
    ): Pair<OrtSession, String> {
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(4, 8)
        val path = modelFile.absolutePath

        if (requested == ExecutionBackend.NNAPI_FP16) {
            try {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(threads)
                    addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
                }
                return env.createSession(path, opts) to "NNAPI FP16"
            } catch (e: Throwable) {
                Log.w(TAG, "NNAPI FP16 failed for InSwapper, falling back to XNNPACK", e)
            }
        }

        if (requested == ExecutionBackend.NNAPI_FP16 || requested == ExecutionBackend.XNNPACK) {
            try {
                val opts = OrtSession.SessionOptions().apply {
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setIntraOpNumThreads(threads)
                    addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
                return env.createSession(path, opts) to "XNNPACK (${threads}T)"
            } catch (e: Throwable) {
                Log.w(TAG, "XNNPACK failed for InSwapper, falling back to CPU", e)
            }
        }

        val cpuOpts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(threads)
        }
        return env.createSession(path, cpuOpts) to "CPU (${threads}T)"
    }

    /**
     * Projects an L2-normalized 512-dim ArcFace embedding into InSwapper's latent space:
     * `latent = normalize(embedding @ emap)` (row-major 512x512).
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
        for (i in 0 until LATENT_DIM) {
            latent[i] /= norm
        }
        return latent
    }

    /**
     * Runs real-time face swapping on an aligned 128x128 RGB [targetAligned128Rgb] face crop
     * using the precomputed 512-dim [sourceLatent] vector, writing the swapped 128x128 RGB
     * result directly into [outSwapped128Rgb].
     */
    @Synchronized
    fun swapAlignedFace(
        targetAligned128Rgb: Mat,
        sourceLatent: FloatArray,
        outSwapped128Rgb: Mat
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
                    if (outSwapped128Rgb.rows() != INPUT_SIZE ||
                        outSwapped128Rgb.cols() != INPUT_SIZE ||
                        outSwapped128Rgb.type() != CvType.CV_8UC3
                    ) {
                        outSwapped128Rgb.create(INPUT_SIZE, INPUT_SIZE, CvType.CV_8UC3)
                    }
                    outSwapped128Rgb.put(0, 0, outputRgbBytes)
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
            for (i in 0 until LATENT_DIM) {
                sourceHalfBuf.put(i, Half.toHalf(sourceLatent[i]))
            }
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
