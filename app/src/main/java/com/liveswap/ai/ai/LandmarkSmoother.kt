package com.liveswap.ai.ai

import kotlin.math.PI
import kotlin.math.abs

/**
 * Allocation-free One-Euro adaptive temporal filter for all 478x2 MediaPipe facial landmarks.
 * Eliminates high-frequency frame-to-frame micro-jitter when the user holds still,
 * while maintaining near-zero latency during rapid head turns, talking, and blinking.
 */
class LandmarkSmoother(
    private val minCutoff: Float = 1.6f,
    private val beta: Float = 0.12f,
    private val dCutoff: Float = 1.0f
) {
    private val count = FaceAlignment.LANDMARK_COUNT * 2
    private var xPrev = FloatArray(count)
    private var dxPrev = FloatArray(count)
    private var output = FloatArray(count)
    private var initialized = false
    private var lastTimestampMs = 0L

    fun reset() {
        initialized = false
        lastTimestampMs = 0L
    }

    /**
     * Smooths [raw] landmarks in-place into an internal buffer and returns a copy/reference
     * valid until the next call.
     */
    fun filter(raw: FloatArray, timestampMs: Long): FloatArray {
        if (raw.size != count) return raw

        val dtSec = ((timestampMs - lastTimestampMs).coerceAtLeast(1L)) / 1000f
        // Reset filter if face tracking paused for > 300ms
        if (!initialized || dtSec > 0.30f) {
            System.arraycopy(raw, 0, xPrev, 0, count)
            dxPrev.fill(0f)
            System.arraycopy(raw, 0, output, 0, count)
            initialized = true
            lastTimestampMs = timestampMs
            return output
        }

        val alphaD = smoothingFactor(dtSec, dCutoff)

        for (i in 0 until count) {
            val x = raw[i]
            val prevX = xPrev[i]
            val dx = (x - prevX) / dtSec
            val edx = lerp(dxPrev[i], dx, alphaD)
            val cutoff = minCutoff + beta * abs(edx)
            val alpha = smoothingFactor(dtSec, cutoff)
            val filtered = lerp(prevX, x, alpha)

            xPrev[i] = filtered
            dxPrev[i] = edx
            output[i] = filtered
        }

        lastTimestampMs = timestampMs
        return output
    }

    private fun smoothingFactor(dt: Float, cutoff: Float): Float {
        val r = 2.0f * PI.toFloat() * cutoff * dt
        return r / (r + 1.0f)
    }

    private fun lerp(prev: Float, curr: Float, alpha: Float): Float {
        return prev + alpha * (curr - prev)
    }
}
