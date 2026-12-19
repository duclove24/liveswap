package com.liveswap.ai.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.util.Half
import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Runs InsightFace ArcFace recognition (`w600k_r50.onnx`) on a 112x112 aligned RGB face crop
 * to produce a 512-dimensional L2-normalized identity embedding vector.
 */
class ArcFaceRecognizer {

    companion object {
        private const val TAG = "ArcFaceRecognizer"
        const val INPUT_SIZE = 112
        const val EMBEDDING_DIM = 512
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    @Volatile
    private var session: OrtSession? = null
    private var inputName: String = "input.1"
    private var expectsFp16: Boolean = false

    val isReady: Boolean
        get() = session != null

    @Synchronized
    fun initialize(modelFile: File): Result<Unit> {
        close()
        if (!modelFile.exists() || modelFile.length() < 10_000_000L) {
            return Result.failure(IllegalStateException("Không tìm thấy file w600k_r50.onnx hợp lệ"))
        }

        return try {
            val options = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
                setIntraOpNumThreads(threads)
                runCatching { addXnnpack(mapOf("intra_op_num_threads" to threads.toString())) }
            }

            // Pass file path string directly to avoid copying 174 MB onto the JVM heap
            val created = env.createSession(modelFile.absolutePath, options)
            val firstInput = created.inputInfo.entries.first()
            inputName = firstInput.key
            expectsFp16 = (firstInput.value.info as? TensorInfo)?.type == OnnxJavaType.FLOAT16

            session = created
            Log.i(TAG, "ArcFace initialized: input=$inputName, fp16=$expectsFp16")
            Result.success(Unit)
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize ArcFace", t)
            close()
            Result.failure(t)
        }
    }

    /**
     * Aligns the target face from [portraitRgb] (CV_8UC3, RGB) using its 478 normalized landmarks
     * and extracts its L2-normalized 512-dim ArcFace identity vector.
     */
    @Synchronized
    fun extractEmbedding(
        portraitRgb: Mat,
        normalizedLandmarks: FloatArray
    ): FloatArray? {
        val activeSession = session ?: return null
        val kps5 = FaceAlignment.extractFiveKeypoints(
            normalizedLandmarks = normalizedLandmarks,
            width = portraitRgb.cols(),
            height = portraitRgb.rows()
        )
        val m112 = FaceAlignment.estimateSimilarityTransform(kps5, FaceAlignment.ARCFACE_DST_112)
            ?: return null

        val affineMat = FaceAlignment.toAffineMat(m112)
        val aligned112 = Mat()
        try {
            Imgproc.warpAffine(
                portraitRgb,
                aligned112,
                affineMat,
                Size(INPUT_SIZE.toDouble(), INPUT_SIZE.toDouble()),
                Imgproc.INTER_LINEAR,
                org.opencv.core.Core.BORDER_CONSTANT,
                Scalar(0.0, 0.0, 0.0)
            )
            return runInference(activeSession, aligned112)
        } finally {
            affineMat.release()
            aligned112.release()
        }
    }

    private fun runInference(activeSession: OrtSession, aligned112Rgb: Mat): FloatArray? {
        val pixelCount = INPUT_SIZE * INPUT_SIZE
        val rgbBytes = ByteArray(pixelCount * 3)
        aligned112Rgb.get(0, 0, rgbBytes)

        val shape = longArrayOf(1L, 3L, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        val inputTensor: OnnxTensor = if (expectsFp16) {
            val bb = ByteBuffer.allocateDirect(3 * pixelCount * 2).order(ByteOrder.nativeOrder())
            val sb = bb.asShortBuffer()
            for (i in 0 until pixelCount) {
                val base = i * 3
                val r = ((rgbBytes[base].toInt() and 0xFF) - 127.5f) / 127.5f
                val g = ((rgbBytes[base + 1].toInt() and 0xFF) - 127.5f) / 127.5f
                val b = ((rgbBytes[base + 2].toInt() and 0xFF) - 127.5f) / 127.5f
                sb.put(i, Half.toHalf(r))
                sb.put(pixelCount + i, Half.toHalf(g))
                sb.put(2 * pixelCount + i, Half.toHalf(b))
            }
            sb.rewind()
            OnnxTensor.createTensor(env, sb, shape, OnnxJavaType.FLOAT16)
        } else {
            val bb = ByteBuffer.allocateDirect(3 * pixelCount * 4).order(ByteOrder.nativeOrder())
            val fb = bb.asFloatBuffer()
            for (i in 0 until pixelCount) {
                val base = i * 3
                val r = ((rgbBytes[base].toInt() and 0xFF) - 127.5f) / 127.5f
                val g = ((rgbBytes[base + 1].toInt() and 0xFF) - 127.5f) / 127.5f
                val b = ((rgbBytes[base + 2].toInt() and 0xFF) - 127.5f) / 127.5f
                fb.put(i, r)
                fb.put(pixelCount + i, g)
                fb.put(2 * pixelCount + i, b)
            }
            fb.rewind()
            OnnxTensor.createTensor(env, fb, shape)
        }

        inputTensor.use { tensor ->
            activeSession.run(mapOf(inputName to tensor)).use { results ->
                val outTensor = results.get(0) as? OnnxTensor ?: return null
                val raw = FloatArray(EMBEDDING_DIM)
                if (outTensor.info.type == OnnxJavaType.FLOAT16) {
                    val sb = outTensor.shortBuffer
                    for (i in 0 until EMBEDDING_DIM) {
                        raw[i] = Half.toFloat(sb.get(i))
                    }
                } else {
                    val fb = outTensor.floatBuffer
                    fb.get(raw)
                }
                return l2Normalize(raw)
            }
        }
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) sumSq += v * v
        val norm = sqrt(sumSq).toFloat().coerceAtLeast(1e-8f)
        for (i in vec.indices) vec[i] /= norm
        return vec
    }

    @Synchronized
    fun close() {
        runCatching { session?.close() }
        session = null
    }
}
