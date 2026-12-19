package com.liveswap.ai.ai

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat6
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.imgproc.Subdiv2D
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Exact geometric alignment, Delaunay triangulation, perceptual color stats,
 * and facial feature ellipse extraction for GPU Shader & ONNX QNN Face Swapping.
 */
object FaceAlignment {

    const val LANDMARK_COUNT = 478

    /** Canonical InsightFace 5-point destination template for 112x112 ArcFace crops. */
    val ARCFACE_DST_112: FloatArray = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    /** Canonical InsightFace 5-point destination template for 128x128 InSwapper crops (diff_x = +8.0). */
    val ARCFACE_DST_128: FloatArray = floatArrayOf(
        38.2946f + 8.0f, 51.6963f,
        73.5318f + 8.0f, 51.5014f,
        56.0252f + 8.0f, 71.7366f,
        41.5493f + 8.0f, 92.3655f,
        70.7299f + 8.0f, 92.2041f
    )

    private val IMAGE_LEFT_EYE_SOCKET = intArrayOf(33, 133, 159, 145, 160, 144)
    private val IMAGE_RIGHT_EYE_SOCKET = intArrayOf(362, 263, 386, 374, 385, 380)
    private const val NOSE_TIP_INDEX = 1
    private const val IMAGE_LEFT_MOUTH_INDEX = 61
    private const val IMAGE_RIGHT_MOUTH_INDEX = 291

    /** 36-point sequentially ordered outer face oval contour. */
    val FACE_OVAL_INDICES: IntArray = intArrayOf(
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    )

    private val FACE_OVAL_SET: Set<Int> = FACE_OVAL_INDICES.toSet()

    val RIGHT_EYE_CONTOUR: IntArray = intArrayOf(
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246
    )

    val LEFT_EYE_CONTOUR: IntArray = intArrayOf(
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398
    )

    val MOUTH_OUTER_CONTOUR: IntArray = intArrayOf(
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
        409, 270, 269, 267, 0, 37, 39, 40, 185
    )

    /** Curated 84-point dense anatomical mesh subset for 60 FPS GPU 3D Delaunay Warping. */
    val MESH_SUBSET_INDICES: IntArray = intArrayOf(
        // Outer face oval (36)
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
        // Eyebrows (10)
        70, 63, 105, 66, 107,
        336, 296, 334, 293, 300,
        // Right eye (image-left) key vertices (6)
        33, 160, 158, 133, 153, 144,
        // Left eye (image-right) key vertices (6)
        362, 385, 387, 263, 373, 380,
        // Nose bridge, tip & alar wings (10)
        168, 6, 197, 195, 5, 4, 1, 2, 98, 327,
        // Outer lips & mouth corners (12)
        61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
        // Inner mouth upper/lower center (2)
        13, 14,
        // Cheek & jawline interior anchors (4)
        50, 280, 205, 425
    ).distinct().toIntArray()

    /** True if vertex `k` of [MESH_SUBSET_INDICES] sits on the outer face oval boundary. */
    val MESH_SUBSET_IS_BOUNDARY: BooleanArray = BooleanArray(MESH_SUBSET_INDICES.size) { k ->
        MESH_SUBSET_INDICES[k] in FACE_OVAL_SET
    }

    /**
     * Extracts 5 canonical ArcFace keypoints in pixel space from flat 478*2 normalized landmarks.
     */
    fun extractFiveKeypoints(
        normalizedLandmarks: FloatArray,
        width: Int,
        height: Int
    ): FloatArray {
        val w = width.toFloat()
        val h = height.toFloat()

        var leftEyeX = 0f
        var leftEyeY = 0f
        for (idx in IMAGE_LEFT_EYE_SOCKET) {
            leftEyeX += normalizedLandmarks[idx * 2] * w
            leftEyeY += normalizedLandmarks[idx * 2 + 1] * h
        }
        leftEyeX /= IMAGE_LEFT_EYE_SOCKET.size
        leftEyeY /= IMAGE_LEFT_EYE_SOCKET.size

        var rightEyeX = 0f
        var rightEyeY = 0f
        for (idx in IMAGE_RIGHT_EYE_SOCKET) {
            rightEyeX += normalizedLandmarks[idx * 2] * w
            rightEyeY += normalizedLandmarks[idx * 2 + 1] * h
        }
        rightEyeX /= IMAGE_RIGHT_EYE_SOCKET.size
        rightEyeY /= IMAGE_RIGHT_EYE_SOCKET.size

        val noseX = normalizedLandmarks[NOSE_TIP_INDEX * 2] * w
        val noseY = normalizedLandmarks[NOSE_TIP_INDEX * 2 + 1] * h

        var leftMouthX = normalizedLandmarks[IMAGE_LEFT_MOUTH_INDEX * 2] * w
        var leftMouthY = normalizedLandmarks[IMAGE_LEFT_MOUTH_INDEX * 2 + 1] * h
        var rightMouthX = normalizedLandmarks[IMAGE_RIGHT_MOUTH_INDEX * 2] * w
        var rightMouthY = normalizedLandmarks[IMAGE_RIGHT_MOUTH_INDEX * 2 + 1] * h

        if (leftEyeX > rightEyeX) {
            val tmpEx = leftEyeX; leftEyeX = rightEyeX; rightEyeX = tmpEx
            val tmpEy = leftEyeY; leftEyeY = rightEyeY; rightEyeY = tmpEy
            val tmpMx = leftMouthX; leftMouthX = rightMouthX; rightMouthX = tmpMx
            val tmpMy = leftMouthY; leftMouthY = rightMouthY; rightMouthY = tmpMy
        }

        return floatArrayOf(
            leftEyeX, leftEyeY,
            rightEyeX, rightEyeY,
            noseX, noseY,
            leftMouthX, leftMouthY,
            rightMouthX, rightMouthY
        )
    }

    /**
     * Exact closed-form 2D Umeyama Similarity Transform matching `skimage.transform.SimilarityTransform`.
     * Returns 2x3 row-major matrix [a, -b, tx, b, a, ty] or null if degenerate.
     */
    fun estimateSimilarityTransform(src5: FloatArray, dst5: FloatArray): DoubleArray? {
        val n = 5
        var meanSrcX = 0.0
        var meanSrcY = 0.0
        var meanDstX = 0.0
        var meanDstY = 0.0

        for (i in 0 until n) {
            meanSrcX += src5[i * 2]
            meanSrcY += src5[i * 2 + 1]
            meanDstX += dst5[i * 2]
            meanDstY += dst5[i * 2 + 1]
        }
        meanSrcX /= n
        meanSrcY /= n
        meanDstX /= n
        meanDstY /= n

        var denom = 0.0
        var numA = 0.0
        var numB = 0.0

        for (i in 0 until n) {
            val px = src5[i * 2] - meanSrcX
            val py = src5[i * 2 + 1] - meanSrcY
            val qx = dst5[i * 2] - meanDstX
            val qy = dst5[i * 2 + 1] - meanDstY

            denom += px * px + py * py
            numA += px * qx + py * qy
            numB += px * qy - py * qx
        }

        if (denom < 1e-6) return null

        val a = numA / denom
        val b = numB / denom
        val tx = meanDstX - (a * meanSrcX - b * meanSrcY)
        val ty = meanDstY - (b * meanSrcX + a * meanSrcY)

        return doubleArrayOf(a, -b, tx, b, a, ty)
    }

    /** Creates an OpenCV 2x3 CV_64FC1 affine Mat from a 6-element DoubleArray. */
    fun toAffineMat(m: DoubleArray): Mat {
        val mat = Mat(2, 3, CvType.CV_64FC1)
        mat.put(0, 0, *m)
        return mat
    }

    /**
     * Computes Delaunay triangulation once on a target portrait's normalized landmarks.
     * Returns flat triples [i0, i1, i2, ...] indexing [MESH_SUBSET_INDICES].
     */
    fun computeDelaunayTriangles(
        normalizedLandmarks: FloatArray,
        imgWidth: Int,
        imgHeight: Int
    ): IntArray {
        val subset = MESH_SUBSET_INDICES
        val pts = Array(subset.size) { k ->
            val lmIdx = subset[k]
            Point(
                (normalizedLandmarks[lmIdx * 2] * imgWidth).toDouble().coerceIn(1.0, (imgWidth - 2).toDouble()),
                (normalizedLandmarks[lmIdx * 2 + 1] * imgHeight).toDouble().coerceIn(1.0, (imgHeight - 2).toDouble())
            )
        }

        val bounds = Rect(0, 0, imgWidth, imgHeight)
        val subdiv = Subdiv2D(bounds)
        for (pt in pts) {
            runCatching { subdiv.insert(pt) }
        }

        val triangleList = MatOfFloat6()
        subdiv.getTriangleList(triangleList)
        val raw = triangleList.toArray()
        triangleList.release()

        val indices = ArrayList<Int>(raw.size / 2)
        var i = 0
        while (i + 5 < raw.size) {
            val p0 = Point(raw[i].toDouble(), raw[i + 1].toDouble())
            val p1 = Point(raw[i + 2].toDouble(), raw[i + 3].toDouble())
            val p2 = Point(raw[i + 4].toDouble(), raw[i + 5].toDouble())

            if (bounds.contains(p0) && bounds.contains(p1) && bounds.contains(p2)) {
                val idx0 = findClosestSubsetPoint(pts, p0)
                val idx1 = findClosestSubsetPoint(pts, p1)
                val idx2 = findClosestSubsetPoint(pts, p2)
                if (idx0 >= 0 && idx1 >= 0 && idx2 >= 0 && idx0 != idx1 && idx1 != idx2 && idx0 != idx2) {
                    indices.add(idx0)
                    indices.add(idx1)
                    indices.add(idx2)
                }
            }
            i += 6
        }
        return indices.toIntArray()
    }

    private fun findClosestSubsetPoint(pts: Array<Point>, target: Point): Int {
        var bestIdx = -1
        var bestDist = 4.0
        for (k in pts.indices) {
            val dx = pts[k].x - target.x
            val dy = pts[k].y - target.y
            val d2 = dx * dx + dy * dy
            if (d2 < bestDist) {
                bestDist = d2
                bestIdx = k
            }
        }
        return bestIdx
    }

    /**
     * Ultra-fast perceptual RGB mean & std sampled across the central face core of a 128x128 RGB crop
     * (4x subsampled -> ~1,600 samples -> < 0.05 ms) to feed our GPU Fragment Shader color transfer!
     */
    fun computeCoreRgbStats(
        rgbBytes: ByteArray,
        width: Int,
        height: Int,
        outMean: FloatArray,
        outStd: FloatArray
    ) {
        val x0 = (width * 0.22f).toInt()
        val x1 = (width * 0.78f).toInt()
        val y0 = (height * 0.22f).toInt()
        val y1 = (height * 0.82f).toInt()

        var sumR = 0.0; var sumG = 0.0; var sumB = 0.0
        var sumR2 = 0.0; var sumG2 = 0.0; var sumB2 = 0.0
        var count = 0
        val inv255 = 1.0 / 255.0

        var y = y0
        while (y < y1) {
            val rowOffset = y * width
            var x = x0
            while (x < x1) {
                val base = (rowOffset + x) * 3
                val r = (rgbBytes[base].toInt() and 0xFF) * inv255
                val g = (rgbBytes[base + 1].toInt() and 0xFF) * inv255
                val b = (rgbBytes[base + 2].toInt() and 0xFF) * inv255
                sumR += r; sumG += g; sumB += b
                sumR2 += r * r; sumG2 += g * g; sumB2 += b * b
                count++
                x += 2
            }
            y += 2
        }

        if (count == 0) {
            outMean[0] = 0.5f; outMean[1] = 0.5f; outMean[2] = 0.5f
            outStd[0] = 0.15f; outStd[1] = 0.15f; outStd[2] = 0.15f
            return
        }

        val invN = 1.0 / count
        val mr = sumR * invN
        val mg = sumG * invN
        val mb = sumB * invN
        outMean[0] = mr.toFloat()
        outMean[1] = mg.toFloat()
        outMean[2] = mb.toFloat()

        outStd[0] = sqrt(max(1e-4, sumR2 * invN - mr * mr)).toFloat()
        outStd[1] = sqrt(max(1e-4, sumG2 * invN - mg * mg)).toFloat()
        outStd[2] = sqrt(max(1e-4, sumB2 * invN - mb * mb)).toFloat()
    }

    /**
     * Computes oriented ellipse parameters for an eye or mouth in aspect-corrected normalized
     * image coordinates for smooth analytical GPU Fragment Shader punch-outs.
     * Returns floatArrayOf(cx, cy, rx, ry, cosAngle, sinAngle).
     */
    fun computeFeatureEllipse(
        landmarks: FloatArray,
        leftCornerIdx: Int,
        rightCornerIdx: Int,
        topIdx: Int,
        bottomIdx: Int,
        aspectRatio: Float,
        expandX: Float,
        expandY: Float
    ): FloatArray {
        val lx = landmarks[leftCornerIdx * 2]
        val ly = landmarks[leftCornerIdx * 2 + 1]
        val rxPt = landmarks[rightCornerIdx * 2]
        val ryPt = landmarks[rightCornerIdx * 2 + 1]
        val tx = landmarks[topIdx * 2]
        val ty = landmarks[topIdx * 2 + 1]
        val bx = landmarks[bottomIdx * 2]
        val by = landmarks[bottomIdx * 2 + 1]

        val cx = (lx + rxPt + tx + bx) * 0.25f
        val cy = (ly + ryPt + ty + by) * 0.25f

        val dx = (rxPt - lx) * aspectRatio
        val dy = ryPt - ly
        val angle = atan2(dy.toDouble(), dx.toDouble()).toFloat()

        val halfW = (hypot(dx.toDouble(), dy.toDouble()).toFloat() * 0.5f * expandX).coerceAtLeast(0.015f)
        val halfH = (hypot(((bx - tx) * aspectRatio).toDouble(), (by - ty).toDouble()).toFloat() * 0.5f * expandY)
            .coerceAtLeast(halfW * 0.42f)

        return floatArrayOf(cx, cy, halfW, halfH, cos(angle), sin(angle))
    }

    /** Helper to verify non-degenerate matrix. */
    fun isValidMatrix(m: DoubleArray?): Boolean {
        if (m == null || m.size < 6) return false
        val det = m[0] * m[4] - m[1] * m[3]
        return abs(det) > 1e-9
    }
}
