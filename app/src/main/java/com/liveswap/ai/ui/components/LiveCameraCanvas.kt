package com.liveswap.ai.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.sp
import com.liveswap.ai.ui.LiveFrameState
import com.liveswap.ai.ui.theme.StudioColors
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Full-bleed aspect-fill real-time camera preview surface rendering the composited
 * output Bitmap directly on the GPU via Jetpack Compose Canvas.
 */
@Composable
fun LiveCameraCanvas(
    frameState: LiveFrameState,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .fillMaxSize()
            .background(Color.Black),
        contentAlignment = Alignment.Center
    ) {
        val bmp = frameState.bitmap
        // Read frameVersion inside draw scope so Compose redraws on every camera tick
        val version = frameState.frameVersion

        if (bmp != null && !bmp.isRecycled) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                @Suppress("UNUSED_VARIABLE")
                val tick = version

                val imgW = bmp.width.toFloat()
                val imgH = bmp.height.toFloat()
                val canvasW = size.width
                val canvasH = size.height

                // Center-crop (aspect fill) calculation
                val scale = max(canvasW / imgW, canvasH / imgH)
                val dstW = (imgW * scale).roundToInt()
                val dstH = (imgH * scale).roundToInt()
                val offsetX = ((canvasW - dstW) / 2f).roundToInt()
                val offsetY = ((canvasH - dstH) / 2f).roundToInt()

                drawImage(
                    image = bmp.asImageBitmap(),
                    srcOffset = IntOffset.Zero,
                    srcSize = IntSize(bmp.width, bmp.height),
                    dstOffset = IntOffset(offsetX, offsetY),
                    dstSize = IntSize(dstW, dstH),
                    filterQuality = FilterQuality.Medium
                )
            }
        } else {
            Text(
                text = "Đang mở camera...",
                color = StudioColors.TextSecondary,
                fontSize = 14.sp
            )
        }
    }
}
