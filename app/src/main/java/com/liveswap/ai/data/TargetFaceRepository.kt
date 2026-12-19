package com.liveswap.ai.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import com.liveswap.ai.ai.FaceAlignment
import com.liveswap.ai.ai.FaceSwapPipeline
import com.liveswap.ai.model.LoadedTargetFace
import com.liveswap.ai.model.TargetFaceProfile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import kotlin.math.max
import kotlin.math.min

/**
 * Persistent Target Face Library backed by internal storage (`filesDir/faces/`).
 * Precomputes and caches 478 landmarks, Delaunay triangles, skin-color stats, and 512-dim
 * ArcFace embeddings so switching portraits during live 60 FPS GPU preview is instantaneous.
 */
class TargetFaceRepository(private val context: Context) {

    companion object {
        private const val TAG = "TargetFaceRepository"
        private const val INDEX_FILE = "faces_index.json"
        private const val MAX_PORTRAIT_DIM = 720
        private const val THUMB_SIZE = 200
    }

    private val facesDir: File = File(context.filesDir, "faces").apply { mkdirs() }
    private val indexFile: File = File(facesDir, INDEX_FILE)

    suspend fun getAllProfiles(): List<TargetFaceProfile> = withContext(Dispatchers.IO) {
        readIndex()
    }

    suspend fun importPortrait(
        uri: Uri,
        displayName: String,
        pipeline: FaceSwapPipeline
    ): Result<LoadedTargetFace> = withContext(Dispatchers.IO) {
        try {
            val decoded = decodeOrientedBitmap(uri)
                ?: return@withContext Result.failure(IllegalArgumentException("Không thể đọc ảnh đã chọn"))

            val analysisResult = pipeline.analyzeTargetPortrait(decoded)
            if (analysisResult.isFailure) {
                decoded.recycle()
                return@withContext Result.failure(analysisResult.exceptionOrNull()!!)
            }
            val analyzed = analysisResult.getOrThrow()

            val id = UUID.randomUUID().toString().take(12)
            val portraitFile = File(facesDir, "${id}_portrait.png")
            val thumbFile = File(facesDir, "${id}_thumb.jpg")

            FileOutputStream(portraitFile).use { fos ->
                decoded.compress(Bitmap.CompressFormat.PNG, 100, fos)
            }
            val thumb = cropFaceThumbnail(decoded, analyzed.landmarks)
            FileOutputStream(thumbFile).use { fos ->
                thumb.compress(Bitmap.CompressFormat.JPEG, 92, fos)
            }
            thumb.recycle()
            decoded.recycle()

            writeFloatArray(File(facesDir, "${id}_landmarks.bin"), analyzed.landmarks)
            writeIntArray(File(facesDir, "${id}_triangles.bin"), analyzed.delaunayTriangles)
            writeFloatArray(File(facesDir, "${id}_colorstats.bin"), analyzed.meanRgb + analyzed.stdRgb)
            analyzed.arcFaceEmbedding?.let {
                writeFloatArray(File(facesDir, "${id}_embedding.bin"), it)
            }

            val profile = TargetFaceProfile(
                id = id,
                displayName = displayName.ifBlank { "Mẫu #${readIndex().size + 1}" },
                imagePath = portraitFile.absolutePath,
                thumbnailPath = thumbFile.absolutePath,
                createdAtMs = System.currentTimeMillis(),
                hasArcFaceEmbedding = analyzed.arcFaceEmbedding != null,
                hasMeshLandmarks = true
            )

            val updatedList = listOf(profile) + readIndex()
            writeIndex(updatedList)

            Result.success(
                LoadedTargetFace(
                    profile = profile,
                    arcFaceEmbedding = analyzed.arcFaceEmbedding,
                    inSwapperLatent = analyzed.inSwapperLatent,
                    portraitRgbBytes = analyzed.portraitRgbBytes,
                    portraitWidth = analyzed.width,
                    portraitHeight = analyzed.height,
                    meshLandmarks = analyzed.landmarks,
                    delaunayTriangles = analyzed.delaunayTriangles,
                    portraitMeanRgb = analyzed.meanRgb,
                    portraitStdRgb = analyzed.stdRgb
                )
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Failed importing target portrait", t)
            Result.failure(t)
        }
    }

    suspend fun loadTargetFace(
        profile: TargetFaceProfile,
        pipeline: FaceSwapPipeline
    ): LoadedTargetFace? = withContext(Dispatchers.IO) {
        try {
            val portraitFile = File(profile.imagePath)
            if (!portraitFile.exists()) return@withContext null

            val bitmap = BitmapFactory.decodeFile(portraitFile.absolutePath) ?: return@withContext null
            val w = bitmap.width
            val h = bitmap.height
            val rgba = Mat()
            val rgb = Mat()
            val rgbBytes = ByteArray(w * h * 3)
            try {
                Utils.bitmapToMat(bitmap, rgba)
                Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
                rgb.get(0, 0, rgbBytes)
            } finally {
                rgba.release()
                rgb.release()
                bitmap.recycle()
            }

            val landmarks = readFloatArray(File(facesDir, "${profile.id}_landmarks.bin"))
            val triangles = readIntArray(File(facesDir, "${profile.id}_triangles.bin"))
            val colorStats = readFloatArray(File(facesDir, "${profile.id}_colorstats.bin"))
            var embedding = readFloatArray(File(facesDir, "${profile.id}_embedding.bin"))
            var latent: FloatArray? = null

            val meanRgb = if (colorStats != null && colorStats.size >= 6) {
                floatArrayOf(colorStats[0], colorStats[1], colorStats[2])
            } else {
                floatArrayOf(0.55f, 0.45f, 0.40f)
            }
            val stdRgb = if (colorStats != null && colorStats.size >= 6) {
                floatArrayOf(colorStats[3], colorStats[4], colorStats[5])
            } else {
                floatArrayOf(0.18f, 0.16f, 0.15f)
            }

            if (embedding == null && landmarks != null && pipeline.isArcFaceReady) {
                val (computedEmb, computedLatent) = pipeline.computeEmbeddingForRgbBytes(rgbBytes, w, h, landmarks)
                if (computedEmb != null) {
                    embedding = computedEmb
                    latent = computedLatent
                    writeFloatArray(File(facesDir, "${profile.id}_embedding.bin"), computedEmb)
                    markProfileHasEmbedding(profile.id)
                }
            } else if (embedding != null && pipeline.inSwapperEngine.hasEmap) {
                latent = pipeline.inSwapperEngine.projectEmbeddingToLatent(embedding)
            }

            LoadedTargetFace(
                profile = profile.copy(hasArcFaceEmbedding = embedding != null),
                arcFaceEmbedding = embedding,
                inSwapperLatent = latent,
                portraitRgbBytes = rgbBytes,
                portraitWidth = w,
                portraitHeight = h,
                meshLandmarks = landmarks,
                delaunayTriangles = triangles,
                portraitMeanRgb = meanRgb,
                portraitStdRgb = stdRgb
            )
        } catch (t: Throwable) {
            Log.e(TAG, "Failed loading target face ${profile.id}", t)
            null
        }
    }

    suspend fun deleteProfile(profileId: String): List<TargetFaceProfile> = withContext(Dispatchers.IO) {
        val remaining = readIndex().filterNot { it.id == profileId }
        writeIndex(remaining)

        listOf(
            "${profileId}_portrait.png",
            "${profileId}_thumb.jpg",
            "${profileId}_landmarks.bin",
            "${profileId}_triangles.bin",
            "${profileId}_colorstats.bin",
            "${profileId}_embedding.bin"
        ).forEach { File(facesDir, it).delete() }

        remaining
    }

    private fun markProfileHasEmbedding(profileId: String) {
        val updated = readIndex().map {
            if (it.id == profileId) it.copy(hasArcFaceEmbedding = true) else it
        }
        writeIndex(updated)
    }

    private fun decodeOrientedBitmap(uri: Uri): Bitmap? {
        val exifOrientation = context.contentResolver.openInputStream(uri)?.use { stream ->
            ExifInterface(stream).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } ?: ExifInterface.ORIENTATION_NORMAL

        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
        if (opts.outWidth <= 0 || opts.outHeight <= 0) return null

        var sampleSize = 1
        val maxSide = max(opts.outWidth, opts.outHeight)
        while (maxSide / (sampleSize * 2) >= MAX_PORTRAIT_DIM) sampleSize *= 2

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        } ?: return null

        val matrix = Matrix()
        when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
        }

        val curMax = max(raw.width, raw.height)
        if (curMax > MAX_PORTRAIT_DIM) {
            val scale = MAX_PORTRAIT_DIM.toFloat() / curMax.toFloat()
            matrix.postScale(scale, scale)
        }

        if (matrix.isIdentity) return raw
        val transformed = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        if (transformed !== raw) raw.recycle()
        return transformed
    }

    private fun cropFaceThumbnail(bitmap: Bitmap, landmarks: FloatArray): Bitmap {
        var minX = Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE

        for (idx in FaceAlignment.FACE_OVAL_INDICES) {
            val x = landmarks[idx * 2] * bitmap.width
            val y = landmarks[idx * 2 + 1] * bitmap.height
            if (x < minX) minX = x
            if (y < minY) minY = y
            if (x > maxX) maxX = x
            if (y > maxY) maxY = y
        }

        val cx = (minX + maxX) * 0.5f
        val cy = (minY + maxY) * 0.5f
        val halfSide = max(maxX - minX, maxY - minY) * 0.85f
        val side = (halfSide * 2f).toInt().coerceAtLeast(64)
            .coerceAtMost(min(bitmap.width, bitmap.height))

        val left = (cx - side / 2f).toInt().coerceIn(0, bitmap.width - side)
        val top = (cy - side / 2f).toInt().coerceIn(0, bitmap.height - side)

        val cropped = Bitmap.createBitmap(bitmap, left, top, side, side)
        val scaled = Bitmap.createScaledBitmap(cropped, THUMB_SIZE, THUMB_SIZE, true)
        if (scaled !== cropped) cropped.recycle()
        return scaled
    }

    private fun readIndex(): List<TargetFaceProfile> {
        if (!indexFile.exists()) return emptyList()
        return try {
            val arr = JSONArray(indexFile.readText())
            List(arr.length()) { i ->
                val obj = arr.getJSONObject(i)
                TargetFaceProfile(
                    id = obj.getString("id"),
                    displayName = obj.getString("displayName"),
                    imagePath = obj.getString("imagePath"),
                    thumbnailPath = obj.getString("thumbnailPath"),
                    createdAtMs = obj.optLong("createdAtMs", 0L),
                    hasArcFaceEmbedding = obj.optBoolean("hasArcFaceEmbedding", false),
                    hasMeshLandmarks = obj.optBoolean("hasMeshLandmarks", true)
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed reading faces index", e)
            emptyList()
        }
    }

    private fun writeIndex(profiles: List<TargetFaceProfile>) {
        val arr = JSONArray()
        for (p in profiles) {
            arr.put(
                JSONObject().apply {
                    put("id", p.id)
                    put("displayName", p.displayName)
                    put("imagePath", p.imagePath)
                    put("thumbnailPath", p.thumbnailPath)
                    put("createdAtMs", p.createdAtMs)
                    put("hasArcFaceEmbedding", p.hasArcFaceEmbedding)
                    put("hasMeshLandmarks", p.hasMeshLandmarks)
                }
            )
        }
        indexFile.writeText(arr.toString())
    }

    private fun writeFloatArray(file: File, data: FloatArray) {
        val bb = ByteBuffer.allocate(data.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.asFloatBuffer().put(data)
        FileOutputStream(file).use { it.write(bb.array()) }
    }

    private fun readFloatArray(file: File): FloatArray? {
        if (!file.exists()) return null
        val bytes = file.readBytes()
        if (bytes.size % 4 != 0) return null
        val out = FloatArray(bytes.size / 4)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        return out
    }

    private fun writeIntArray(file: File, data: IntArray) {
        val bb = ByteBuffer.allocate(data.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.asIntBuffer().put(data)
        FileOutputStream(file).use { it.write(bb.array()) }
    }

    private fun readIntArray(file: File): IntArray? {
        if (!file.exists()) return null
        val bytes = file.readBytes()
        if (bytes.size % 4 != 0) return null
        val out = IntArray(bytes.size / 4)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(out)
        return out
    }
}
