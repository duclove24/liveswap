package com.liveswap.ai.ai

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import kotlin.math.abs

/**
 * Exact geometric alignment and facial landmark topology utilities matching
 * InsightFace's `face_align.py` (ArcFace 112x112 and InSwapper 128x128)
 * and Google MediaPipe's 478-point Face Landmarker mesh.
 */
object FaceAlignment {

    const val LANDMARK_COUNT = 478

    /**
     * Canonical InsightFace 5-point destination template for 112x112 ArcFace crops.
     * Order: [Image-Left Eye, Image-Right Eye, Nose Tip, Image-Left Mouth, Image-Right Mouth]
     */
    val ARCFACE_DST_112: FloatArray = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f
    )

    /**
     * Canonical InsightFace 5-point destination template for 128x128 InSwapper crops.
     * Matches `face_align.estimate_norm(lmk, image_size=128)`: ratio = 1.0, diff_x = +8.0.
     */
    val ARCFACE_DST_128: FloatArray = floatArrayOf(
        38.2946f + 8.0f, 51.6963f,
        73.5318f + 8.0f, 51.5014f,
        56.0252f + 8.0f, 71.7366f,
        41.5493f + 8.0f, 92.3655f,
        70.7299f + 8.0f, 92.2041f
    )

    // Stable eye-socket landmark groups (preferred over moving iris points for rigid skull alignment)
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

    /** 16-point ordered contour for subject's right eye (image-left). */
    val RIGHT_EYE_CONTOUR: IntArray = intArrayOf(
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246
    )

    /** 16-point ordered contour for subject's left eye (image-right). */
    val LEFT_EYE_CONTOUR: IntArray = intArrayOf(
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398
    )

    /** 20-point closed outer lip contour (cyclic, non-self-intersecting). */
    val MOUTH_OUTER_CONTOUR: IntArray = intArrayOf(
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
        409, 270, 269, 267, 0, 37, 39, 40, 185
    )

    /** 20-point closed inner mouth contour (cyclic, non-self-intersecting). */
    val MOUTH_INNER_CONTOUR: IntArray = intArrayOf(
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
        415, 310, 311, 312, 13, 82, 81, 80, 191
    )

    /**
     * Curated 84-point dense anatomical mesh subset for ultra-fast, expression-accurate
     * OpenCV Delaunay 3D Mesh Warping (covers oval, eyebrows, eyes, nose, lips, cheeks, chin).
     */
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
        // Nose bridge, tip & alar wings (8)
        168, 6, 197, 195, 5, 4, 1, 2,
        98, 327,
        // Outer lips & mouth corners (12)
        61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
        // Inner mouth upper/lower center (2)
        13, 14,
        // Cheek & jawline interior anchors (4)
        50, 280, 205, 425
    ).distinct().toIntArray()

    /**
     * Extracts 5 canonical ArcFace keypoints in pixel space from flat 478*2 normalized landmarks.
     * Output array has length 10: [x0, y0, x1, y1, x2, y2, x3, y3, x4, y4].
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

        // Guard invariant: in upright face space, index 0 (image-left eye) must be to the left of index 1.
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
     * Exact closed-form 2D Umeyama Similarity Transform (rotation + uniform scale + translation)
     * minimizing sum(|| M * src_i - dst_i ||^2), matching `skimage.transform.SimilarityTransform`.
     *
     * Returns 2x3 row-major matrix [a, -b, tx, b, a, ty] or null if keypoints are degenerate.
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

        return doubleArrayOf(
            a, -b, tx,
            b, a, ty
        )
    }

    /**
     * Exact analytical inverse of a 2x3 similarity transform matrix [a, -b, tx, b, a, ty].
     */
    fun invertSimilarityTransform(m: DoubleArray): DoubleArray? {
        val a = m[0]
        val negB = m[1]
        val tx = m[2]
        val b = m[3]
        val d = m[4]
        val ty = m[5]

        val det = a * d - negB * b
        if (abs(det) < 1e-9) return null

        val invDet = 1.0 / det
        val ia = d * invDet
        val ib = -negB * invDet
        val ic = -b * invDet
        val id = a * invDet
        val itx = -(ia * tx + ib * ty)
        val ity = -(ic * tx + id * ty)

        return doubleArrayOf(
            ia, ib, itx,
            ic, id, ity
        )
    }

    /** Creates an OpenCV 2x3 CV_64FC1 affine Mat from a 6-element DoubleArray. */
    fun toAffineMat(m: DoubleArray): Mat {
        val mat = Mat(2, 3, CvType.CV_64FC1)
        mat.put(0, 0, *m)
        return mat
    }

    /** Builds pixel-space OpenCV Points for a given landmark contour index list. */
    fun extractContourPoints(
        normalizedLandmarks: FloatArray,
        indices: IntArray,
        width: Int,
        height: Int,
        offsetX: Int = 0,
        offsetY: Int = 0
    ): Array<Point> {
        val w = width.toDouble()
        val h = height.toDouble()
        return Array(indices.size) { i ->
            val idx = indices[i]
            Point(
                normalizedLandmarks[idx * 2] * w - offsetX,
                normalizedLandmarks[idx * 2 + 1] * h - offsetY
            )
        }
    }
}
