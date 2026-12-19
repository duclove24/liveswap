package com.liveswap.ai.ai

import com.liveswap.ai.model.SwapConfig
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Ultra-fast ROI-scoped OpenCV face compositing & enhancement engine.
 *
 * Performs all heavy operations strictly inside the tight bounding box of the detected face
 * (~180x220 px instead of the entire camera frame) for < 4 ms latency:
 * 1. Inverse-warps the 128x128 neural face (or accepts a pre-warped 3D mesh face ROI).
 * 2. Builds a precise anatomical MediaPipe FACE_OVAL mask intersected with valid warped pixels.
 * 3. Optional real eye & real mouth restoration masks (soft feathered punch-outs).
 * 4. CIE Lab skin-tone distribution matching (`colorMatchStrength`).
 * 5. Exposure brightness offset (`brightnessOffset`) & Unsharp Mask sharpening (`sharpenStrength`).
 * 6. Smooth Gaussian feathered alpha blending (`maskFeather`, `blendOpacity`) + optional 50/50 split compare.
 */
class OpenCvBlender {

    private val white128Mask = Mat(
        InSwapperEngine.INPUT_SIZE,
        InSwapperEngine.INPUT_SIZE,
        CvType.CV_8UC1,
        Scalar(255.0)
    )

    /**
     * Composites a 128x128 swapped face from [InSwapperEngine] onto [frameRgb] in-place.
     */
    fun blendInSwapperResult(
        frameRgb: Mat,
        swapped128Rgb: Mat,
        invAffineToFrame: DoubleArray,
        landmarks: FloatArray,
        config: SwapConfig
    ) {
        val frameW = frameRgb.cols()
        val frameH = frameRgb.rows()
        val roi = computeFaceRoi(landmarks, frameW, frameH) ?: return

        // Shift inverse affine translation into ROI local coordinates:
        // x_roi = x_frame - roi.x, y_roi = y_frame - roi.y
        val roiInvAffine = doubleArrayOf(
            invAffineToFrame[0], invAffineToFrame[1], invAffineToFrame[2] - roi.x,
            invAffineToFrame[3], invAffineToFrame[4], invAffineToFrame[5] - roi.y
        )

        val affineMat = FaceAlignment.toAffineMat(roiInvAffine)
        val warpedFaceRoi = Mat()
        val warpedValidMask = Mat()
        val roiSize = Size(roi.width.toDouble(), roi.height.toDouble())

        try {
            Imgproc.warpAffine(
                swapped128Rgb,
                warpedFaceRoi,
                affineMat,
                roiSize,
                Imgproc.INTER_CUBIC,
                Core.BORDER_REPLICATE
            )

            // Warp an inset white mask to guarantee no black seam at the 128x128 border
            val insetWhite = white128Mask.clone()
            Imgproc.rectangle(
                insetWhite,
                Point(0.0, 0.0),
                Point((InSwapperEngine.INPUT_SIZE - 1).toDouble(), (InSwapperEngine.INPUT_SIZE - 1).toDouble()),
                Scalar(0.0),
                2
            )
            Imgproc.warpAffine(
                insetWhite,
                warpedValidMask,
                affineMat,
                roiSize,
                Imgproc.INTER_LINEAR,
                Core.BORDER_CONSTANT,
                Scalar(0.0)
            )
            insetWhite.release()

            blendPreWarpedRoi(
                frameRgb = frameRgb,
                roi = roi,
                warpedFaceRoi = warpedFaceRoi,
                validCoverageMask = warpedValidMask,
                landmarks = landmarks,
                config = config
            )
        } finally {
            affineMat.release()
            warpedFaceRoi.release()
            warpedValidMask.release()
        }
    }

    /**
     * Composites a pre-warped ROI face (from either [InSwapperEngine] or [Mesh3DWarpEngine])
     * onto [frameRgb] inside [roi] with CIE Lab color transfer, sharpening, brightness,
     * anatomical oval feathering, and optional real eye/mouth preservation.
     */
    fun blendPreWarpedRoi(
        frameRgb: Mat,
        roi: Rect,
        warpedFaceRoi: Mat,
        validCoverageMask: Mat?,
        landmarks: FloatArray,
        config: SwapConfig
    ) {
        val frameW = frameRgb.cols()
        val frameH = frameRgb.rows()
        val originalRoi = frameRgb.submat(roi)
        val processedSwap = warpedFaceRoi.clone()
        val faceMask = Mat.zeros(roi.height, roi.width, CvType.CV_8UC1)
        val coreColorMask = Mat()

        try {
            // 1. Draw anatomical FACE_OVAL mask in ROI coordinates
            val ovalPts = FaceAlignment.extractContourPoints(
                normalizedLandmarks = landmarks,
                indices = FaceAlignment.FACE_OVAL_INDICES,
                width = frameW,
                height = frameH,
                offsetX = roi.x,
                offsetY = roi.y
            )
            val ovalPoly = MatOfPoint(*ovalPts)
            Imgproc.fillPoly(faceMask, listOf(ovalPoly), Scalar(255.0))
            ovalPoly.release()

            // Intersect with valid warped pixel coverage so borders never pull undefined pixels
            if (validCoverageMask != null) {
                Core.bitwise_and(faceMask, validCoverageMask, faceMask)
            }

            // 2. Erode slightly for an uncontaminated core skin region for CIE Lab color transfer
            val faceSize = min(roi.width, roi.height)
            val coreErodePx = max(3, (faceSize * 0.07f).toInt())
            val coreKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE,
                Size(coreErodePx.toDouble(), coreErodePx.toDouble())
            )
            Imgproc.erode(faceMask, coreColorMask, coreKernel)
            coreKernel.release()

            // 3. Optional Unsharp Mask sharpening (crispens 128x128 neural upscaling)
            if (config.sharpenStrength > 0.01f) {
                applyUnsharpMask(processedSwap, config.sharpenStrength)
            }

            // 4. CIE Lab skin tone transfer to match live lighting & skin color
            if (config.colorMatchStrength > 0.01f) {
                applyLabColorTransfer(
                    sourceRgb = processedSwap,
                    targetRgb = originalRoi,
                    mask = coreColorMask,
                    strength = config.colorMatchStrength
                )
            }

            // 5. Brightness / exposure offset slider
            if (kotlin.math.abs(config.brightnessOffset) > 0.005f) {
                val beta = (config.brightnessOffset * 110.0)
                processedSwap.convertTo(processedSwap, -1, 1.0, beta)
            }

            // 6. Erode + Gaussian feather outer edge for seamless transition into skin/hair
            val featherRatio = config.maskFeather.coerceIn(0.05f, 1.0f)
            val edgeErodePx = max(1, (faceSize * 0.035f * featherRatio).toInt())
            val erodeKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE,
                Size((edgeErodePx * 2 + 1).toDouble(), (edgeErodePx * 2 + 1).toDouble())
            )
            Imgproc.erode(faceMask, faceMask, erodeKernel)
            erodeKernel.release()

            val blurRadius = max(3, ((faceSize * 0.14f * featherRatio).toInt() or 1))
            Imgproc.GaussianBlur(
                faceMask,
                faceMask,
                Size(blurRadius.toDouble(), blurRadius.toDouble()),
                0.0
            )

            // 7. Optional Keep Real Eyes / Keep Real Mouth soft punch-outs
            if (config.keepRealEyes) {
                punchOutRegion(
                    mask = faceMask,
                    landmarks = landmarks,
                    indices = FaceAlignment.RIGHT_EYE_CONTOUR,
                    frameW = frameW,
                    frameH = frameH,
                    roi = roi,
                    dilatePx = max(3, (faceSize * 0.035f).toInt()),
                    blurPx = max(5, ((faceSize * 0.06f).toInt() or 1))
                )
                punchOutRegion(
                    mask = faceMask,
                    landmarks = landmarks,
                    indices = FaceAlignment.LEFT_EYE_CONTOUR,
                    frameW = frameW,
                    frameH = frameH,
                    roi = roi,
                    dilatePx = max(3, (faceSize * 0.035f).toInt()),
                    blurPx = max(5, ((faceSize * 0.06f).toInt() or 1))
                )
            }

            if (config.keepRealMouth) {
                punchOutRegion(
                    mask = faceMask,
                    landmarks = landmarks,
                    indices = FaceAlignment.MOUTH_OUTER_CONTOUR,
                    frameW = frameW,
                    frameH = frameH,
                    roi = roi,
                    dilatePx = max(2, (faceSize * 0.025f).toInt()),
                    blurPx = max(5, ((faceSize * 0.055f).toInt() or 1))
                )
            }

            // 8. Optional 50/50 split-screen comparison (right half shows swapped, left half original)
            if (config.splitComparison) {
                val splitFrameX = frameW / 2
                val splitRoiX = (splitFrameX - roi.x).coerceIn(0, roi.width)
                if (splitRoiX > 0) {
                    val leftPart = faceMask.submat(0, roi.height, 0, splitRoiX)
                    leftPart.setTo(Scalar(0.0))
                    leftPart.release()
                }
            }

            // 9. Fast per-pixel alpha compositing in Java byte arrays (avoids 3-channel float Mat overhead)
            compositeAlphaRgb(
                dstOriginalRoi = originalRoi,
                srcSwappedRoi = processedSwap,
                maskU8 = faceMask,
                opacity = config.blendOpacity.coerceIn(0f, 1f)
            )
        } finally {
            originalRoi.release()
            processedSwap.release()
            faceMask.release()
            coreColorMask.release()
        }
    }

    /**
     * Draws a crisp cyan split-screen divider when [SwapConfig.splitComparison] is enabled.
     */
    fun drawSplitDivider(frameRgb: Mat) {
        val midX = frameRgb.cols() / 2
        Imgproc.line(
            frameRgb,
            Point(midX.toDouble(), 0.0),
            Point(midX.toDouble(), frameRgb.rows().toDouble()),
            Scalar(0.0, 229.0, 255.0),
            2
        )
    }

    /**
     * Draws lightweight cyan MediaPipe contour overlay for alignment debugging.
     */
    fun drawLandmarksDebug(frameRgb: Mat, landmarks: FloatArray) {
        val w = frameRgb.cols()
        val h = frameRgb.rows()

        drawClosedContour(frameRgb, landmarks, FaceAlignment.FACE_OVAL_INDICES, w, h, Scalar(0.0, 229.0, 255.0))
        drawClosedContour(frameRgb, landmarks, FaceAlignment.RIGHT_EYE_CONTOUR, w, h, Scalar(255.0, 179.0, 0.0))
        drawClosedContour(frameRgb, landmarks, FaceAlignment.LEFT_EYE_CONTOUR, w, h, Scalar(255.0, 179.0, 0.0))
        drawClosedContour(frameRgb, landmarks, FaceAlignment.MOUTH_OUTER_CONTOUR, w, h, Scalar(255.0, 100.0, 140.0))

        val kps5 = FaceAlignment.extractFiveKeypoints(landmarks, w, h)
        for (i in 0 until 5) {
            Imgproc.circle(
                frameRgb,
                Point(kps5[i * 2].toDouble(), kps5[i * 2 + 1].toDouble()),
                4,
                Scalar(0.0, 255.0, 136.0),
                -1
            )
        }
    }

    private fun drawClosedContour(
        frameRgb: Mat,
        landmarks: FloatArray,
        indices: IntArray,
        w: Int,
        h: Int,
        color: Scalar
    ) {
        val pts = FaceAlignment.extractContourPoints(landmarks, indices, w, h)
        val poly = MatOfPoint(*pts)
        Imgproc.polylines(frameRgb, listOf(poly), true, color, 1, Imgproc.LINE_AA)
        poly.release()
    }

    /**
     * Computes a padded bounding Rect around the face oval landmarks clamped to frame bounds.
     */
    fun computeFaceRoi(landmarks: FloatArray, frameW: Int, frameH: Int): Rect? {
        var minX = Float.MAX_VALUE
        var minY = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE
        var maxY = -Float.MAX_VALUE

        for (idx in FaceAlignment.FACE_OVAL_INDICES) {
            val x = landmarks[idx * 2] * frameW
            val y = landmarks[idx * 2 + 1] * frameH
            if (x < minX) minX = x
            if (y < minY) minY = y
            if (x > maxX) maxX = x
            if (y > maxY) maxY = y
        }

        val faceW = maxX - minX
        val faceH = maxY - minY
        if (faceW < 24f || faceH < 24f) return null

        val padX = faceW * 0.22f
        val padY = faceH * 0.22f

        val x0 = floor(minX - padX).toInt().coerceIn(0, frameW - 2)
        val y0 = floor(minY - padY).toInt().coerceIn(0, frameH - 2)
        val x1 = ceil(maxX + padX).toInt().coerceIn(x0 + 2, frameW)
        val y1 = ceil(maxY + padY).toInt().coerceIn(y0 + 2, frameH)

        return Rect(x0, y0, x1 - x0, y1 - y0)
    }

    private fun punchOutRegion(
        mask: Mat,
        landmarks: FloatArray,
        indices: IntArray,
        frameW: Int,
        frameH: Int,
        roi: Rect,
        dilatePx: Int,
        blurPx: Int
    ) {
        val holeMask = Mat.zeros(roi.height, roi.width, CvType.CV_8UC1)
        val pts = FaceAlignment.extractContourPoints(landmarks, indices, frameW, frameH, roi.x, roi.y)
        val poly = MatOfPoint(*pts)
        try {
            Imgproc.fillPoly(holeMask, listOf(poly), Scalar(255.0))
            val dKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE,
                Size((dilatePx * 2 + 1).toDouble(), (dilatePx * 2 + 1).toDouble())
            )
            Imgproc.dilate(holeMask, holeMask, dKernel)
            dKernel.release()

            Imgproc.GaussianBlur(
                holeMask,
                holeMask,
                Size(blurPx.toDouble(), blurPx.toDouble()),
                0.0
            )

            // Invert holeMask and multiply with faceMask: mask = mask * (1 - hole/255)
            val invHole = Mat()
            Core.bitwise_not(holeMask, invHole)
            Core.multiply(mask, invHole, mask, 1.0 / 255.0)
            invHole.release()
        } finally {
            poly.release()
            holeMask.release()
        }
    }

    /**
     * Transfers CIE Lab mean and dampened standard deviation from [targetRgb] onto [sourceRgb]
     * inside [mask] so skin tone, warmth, and lighting blend seamlessly.
     */
    private fun applyLabColorTransfer(
        sourceRgb: Mat,
        targetRgb: Mat,
        mask: Mat,
        strength: Float
    ) {
        val srcLab = Mat()
        val tgtLab = Mat()
        val srcMean = MatOfDouble()
        val srcStd = MatOfDouble()
        val tgtMean = MatOfDouble()
        val tgtStd = MatOfDouble()

        try {
            Imgproc.cvtColor(sourceRgb, srcLab, Imgproc.COLOR_RGB2Lab)
            Imgproc.cvtColor(targetRgb, tgtLab, Imgproc.COLOR_RGB2Lab)

            Core.meanStdDev(srcLab, srcMean, srcStd, mask)
            Core.meanStdDev(tgtLab, tgtMean, tgtStd, mask)

            val sM = srcMean.toArray()
            val sS = srcStd.toArray()
            val tM = tgtMean.toArray()
            val tS = tgtStd.toArray()
            if (sM.size < 3 || tM.size < 3) return

            // Dampen std scaling ratio to [0.75, 1.35] to avoid harsh contrast blowouts
            val scaleL = (tS[0] / sS[0].coerceAtLeast(1.0)).coerceIn(0.75, 1.35).toFloat()
            val scaleA = (tS[1] / sS[1].coerceAtLeast(1.0)).coerceIn(0.75, 1.35).toFloat()
            val scaleB = (tS[2] / sS[2].coerceAtLeast(1.0)).coerceIn(0.75, 1.35).toFloat()

            val sm0 = sM[0].toFloat(); val sm1 = sM[1].toFloat(); val sm2 = sM[2].toFloat()
            val tm0 = tM[0].toFloat(); val tm1 = tM[1].toFloat(); val tm2 = tM[2].toFloat()

            val totalBytes = srcLab.rows() * srcLab.cols() * 3
            val labBytes = ByteArray(totalBytes)
            srcLab.get(0, 0, labBytes)

            val w = strength.coerceIn(0f, 1f)
            val invW = 1f - w

            var idx = 0
            while (idx < totalBytes) {
                val l = (labBytes[idx].toInt() and 0xFF).toFloat()
                val a = (labBytes[idx + 1].toInt() and 0xFF).toFloat()
                val b = (labBytes[idx + 2].toInt() and 0xFF).toFloat()

                val newL = ((l - sm0) * scaleL + tm0).coerceIn(0f, 255f)
                val newA = ((a - sm1) * scaleA + tm1).coerceIn(0f, 255f)
                val newB = ((b - sm2) * scaleB + tm2).coerceIn(0f, 255f)

                labBytes[idx] = (l * invW + newL * w).toInt().coerceIn(0, 255).toByte()
                labBytes[idx + 1] = (a * invW + newA * w).toInt().coerceIn(0, 255).toByte()
                labBytes[idx + 2] = (b * invW + newB * w).toInt().coerceIn(0, 255).toByte()
                idx += 3
            }

            srcLab.put(0, 0, labBytes)
            Imgproc.cvtColor(srcLab, sourceRgb, Imgproc.COLOR_Lab2RGB)
        } finally {
            srcLab.release()
            tgtLab.release()
            srcMean.release()
            srcStd.release()
            tgtMean.release()
            tgtStd.release()
        }
    }

    private fun applyUnsharpMask(rgbMat: Mat, strength: Float) {
        val blurred = Mat()
        try {
            Imgproc.GaussianBlur(rgbMat, blurred, Size(0.0, 0.0), 1.4)
            val amount = strength.coerceIn(0f, 1f) * 0.75
            Core.addWeighted(rgbMat, 1.0 + amount, blurred, -amount, 0.0, rgbMat)
        } finally {
            blurred.release()
        }
    }

    private fun compositeAlphaRgb(
        dstOriginalRoi: Mat,
        srcSwappedRoi: Mat,
        maskU8: Mat,
        opacity: Float
    ) {
        val pixels = dstOriginalRoi.rows() * dstOriginalRoi.cols()
        val dstBytes = ByteArray(pixels * 3)
        val srcBytes = ByteArray(pixels * 3)
        val alphaBytes = ByteArray(pixels)

        dstOriginalRoi.get(0, 0, dstBytes)
        srcSwappedRoi.get(0, 0, srcBytes)
        maskU8.get(0, 0, alphaBytes)

        val opacityScaled = (opacity * 256f).toInt().coerceIn(0, 256)

        for (i in 0 until pixels) {
            val rawA = alphaBytes[i].toInt() and 0xFF
            if (rawA == 0) continue

            // Fixed-point [0..256] blend for blazing speed
            val a = ((rawA * opacityScaled) shr 8).coerceIn(0, 256)
            val invA = 256 - a
            val base = i * 3

            val dr = dstBytes[base].toInt() and 0xFF
            val dg = dstBytes[base + 1].toInt() and 0xFF
            val db = dstBytes[base + 2].toInt() and 0xFF

            val sr = srcBytes[base].toInt() and 0xFF
            val sg = srcBytes[base + 1].toInt() and 0xFF
            val sb = srcBytes[base + 2].toInt() and 0xFF

            dstBytes[base] = ((dr * invA + sr * a) shr 8).toByte()
            dstBytes[base + 1] = ((dg * invA + sg * a) shr 8).toByte()
            dstBytes[base + 2] = ((db * invA + sb * a) shr 8).toByte()
        }

        dstOriginalRoi.put(0, 0, dstBytes)
    }

    fun release() {
        white128Mask.release()
    }
}
