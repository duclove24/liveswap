package com.liveswap.ai.ai

import com.liveswap.ai.model.LoadedTargetFace
import com.liveswap.ai.model.SwapConfig
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat6
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.imgproc.Subdiv2D
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Real-time 3D Expression Mesh Warper built on MediaPipe 478 landmarks + OpenCV Delaunay triangles.
 *
 * Warps the target portrait's entire face dynamically to match live head pose, brow raises,
 * blinking, and mouth movements. Also enables instant 45-60 FPS live face swapping even before
 * downloading the large ONNX neural weights (`w600k_r50.onnx` & `inswapper_128.onnx`).
 */
class Mesh3DWarpEngine {

    companion object {
        /**
         * Computes Delaunay triangulation once on a target portrait's normalized landmarks.
         * Returns a flat IntArray of triples [i0, i1, i2, ...] indexing [FaceAlignment.MESH_SUBSET_INDICES].
         */
        fun computeDelaunayTriangles(
            normalizedLandmarks: FloatArray,
            imgWidth: Int,
            imgHeight: Int
        ): IntArray {
            val subset = FaceAlignment.MESH_SUBSET_INDICES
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
            var bestDist = 4.0 // max 2px tolerance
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
    }

    private var cachedPortraitId: String? = null
    private var cachedPortraitMat: Mat? = null

    /**
     * Warps [targetFace] onto [frameRgb] matching the live facial landmarks and composites
     * using [blender] with all real-time color/feather/eye/mouth sliders.
     */
    fun warpAndBlend(
        frameRgb: Mat,
        liveLandmarks: FloatArray,
        targetFace: LoadedTargetFace,
        blender: OpenCvBlender,
        config: SwapConfig
    ): Boolean {
        val srcLandmarks = targetFace.meshLandmarks ?: return false
        val triangles = targetFace.delaunayTriangles ?: return false
        val srcMat = getOrLoadPortraitMat(targetFace) ?: return false

        val frameW = frameRgb.cols()
        val frameH = frameRgb.rows()
        val srcW = srcMat.cols()
        val srcH = srcMat.rows()

        val roi = blender.computeFaceRoi(liveLandmarks, frameW, frameH) ?: return false
        val subset = FaceAlignment.MESH_SUBSET_INDICES

        val srcPts = Array(subset.size) { k ->
            val lm = subset[k]
            Point(
                (srcLandmarks[lm * 2] * srcW).toDouble(),
                (srcLandmarks[lm * 2 + 1] * srcH).toDouble()
            )
        }
        val dstPts = Array(subset.size) { k ->
            val lm = subset[k]
            Point(
                (liveLandmarks[lm * 2] * frameW - roi.x).toDouble(),
                (liveLandmarks[lm * 2 + 1] * frameH - roi.y).toDouble()
            )
        }

        val warpedRoi = frameRgb.submat(roi).clone()
        val validMask = Mat.zeros(roi.height, roi.width, CvType.CV_8UC1)

        try {
            var t = 0
            while (t + 2 < triangles.size) {
                val i0 = triangles[t]
                val i1 = triangles[t + 1]
                val i2 = triangles[t + 2]
                warpSingleTriangle(
                    srcMat = srcMat,
                    dstRoi = warpedRoi,
                    validMask = validMask,
                    s0 = srcPts[i0], s1 = srcPts[i1], s2 = srcPts[i2],
                    d0 = dstPts[i0], d1 = dstPts[i1], d2 = dstPts[i2]
                )
                t += 3
            }

            blender.blendPreWarpedRoi(
                frameRgb = frameRgb,
                roi = roi,
                warpedFaceRoi = warpedRoi,
                validCoverageMask = validMask,
                landmarks = liveLandmarks,
                config = config
            )
            return true
        } finally {
            warpedRoi.release()
            validMask.release()
        }
    }

    private fun warpSingleTriangle(
        srcMat: Mat,
        dstRoi: Mat,
        validMask: Mat,
        s0: Point, s1: Point, s2: Point,
        d0: Point, d1: Point, d2: Point
    ) {
        val sr = boundingRectClamped(s0, s1, s2, srcMat.cols(), srcMat.rows()) ?: return
        val dr = boundingRectClamped(d0, d1, d2, dstRoi.cols(), dstRoi.rows()) ?: return

        // Skip degenerate slivers
        val area = abs((d1.x - d0.x) * (d2.y - d0.y) - (d2.x - d0.x) * (d1.y - d0.y))
        if (area < 1.0) return

        val srcTriLocal = MatOfPoint2f(
            Point(s0.x - sr.x, s0.y - sr.y),
            Point(s1.x - sr.x, s1.y - sr.y),
            Point(s2.x - sr.x, s2.y - sr.y)
        )
        val dstTriLocal = MatOfPoint2f(
            Point(d0.x - dr.x, d0.y - dr.y),
            Point(d1.x - dr.x, d1.y - dr.y),
            Point(d2.x - dr.x, d2.y - dr.y)
        )
        val dstTriInt = MatOfPoint(
            Point(d0.x - dr.x, d0.y - dr.y),
            Point(d1.x - dr.x, d1.y - dr.y),
            Point(d2.x - dr.x, d2.y - dr.y)
        )

        val srcCrop = srcMat.submat(sr)
        val dstCrop = dstRoi.submat(dr)
        val maskCrop = validMask.submat(dr)
        val warpMat = Imgproc.getAffineTransform(srcTriLocal, dstTriLocal)
        val warpedPatch = Mat()
        val triMask = Mat.zeros(dr.height, dr.width, CvType.CV_8UC1)

        try {
            Imgproc.warpAffine(
                srcCrop,
                warpedPatch,
                warpMat,
                Size(dr.width.toDouble(), dr.height.toDouble()),
                Imgproc.INTER_LINEAR,
                Core.BORDER_REFLECT_101
            )
            Imgproc.fillConvexPoly(triMask, dstTriInt, Scalar(255.0), Imgproc.LINE_AA, 0)
            warpedPatch.copyTo(dstCrop, triMask)
            Core.bitwise_or(maskCrop, triMask, maskCrop)
        } finally {
            srcTriLocal.release()
            dstTriLocal.release()
            dstTriInt.release()
            srcCrop.release()
            dstCrop.release()
            maskCrop.release()
            warpMat.release()
            warpedPatch.release()
            triMask.release()
        }
    }

    private fun boundingRectClamped(p0: Point, p1: Point, p2: Point, maxW: Int, maxH: Int): Rect? {
        val x0 = min(p0.x, min(p1.x, p2.x)).toInt().coerceIn(0, maxW - 1)
        val y0 = min(p0.y, min(p1.y, p2.y)).toInt().coerceIn(0, maxH - 1)
        val x1 = (max(p0.x, max(p1.x, p2.x)).toInt() + 1).coerceIn(0, maxW)
        val y1 = (max(p0.y, max(p1.y, p2.y)).toInt() + 1).coerceIn(0, maxH)
        val w = x1 - x0
        val h = y1 - y0
        if (w < 2 || h < 2) return null
        return Rect(x0, y0, w, h)
    }

    private fun getOrLoadPortraitMat(targetFace: LoadedTargetFace): Mat? {
        val bytes = targetFace.portraitRgbBytes ?: return null
        if (cachedPortraitId == targetFace.profile.id && cachedPortraitMat != null) {
            return cachedPortraitMat
        }
        cachedPortraitMat?.release()
        val mat = Mat(targetFace.portraitHeight, targetFace.portraitWidth, CvType.CV_8UC3)
        mat.put(0, 0, bytes)
        cachedPortraitMat = mat
        cachedPortraitId = targetFace.profile.id
        return mat
    }

    fun release() {
        cachedPortraitMat?.release()
        cachedPortraitMat = null
        cachedPortraitId = null
    }
}
