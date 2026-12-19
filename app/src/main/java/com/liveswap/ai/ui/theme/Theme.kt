package com.liveswap.ai.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object StudioColors {
    val Background = Color(0xFF070A10)
    val Surface = Color(0xFF101622)
    val SurfaceGlass = Color(0xCC0D131F)
    val SurfaceElevated = Color(0xFF1A2233)
    val CyanAccent = Color(0xFF00E5FF)
    val AmberAccent = Color(0xFFFFB300)
    val EmeraldReady = Color(0xFF00E676)
    val RoseAlert = Color(0xFFFF5252)
    val TextPrimary = Color(0xFFF3F6FC)
    val TextSecondary = Color(0xFF9AA7BD)
    val BorderSubtle = Color(0x33FFFFFF)
}

private val LiveSwapDarkColorScheme = darkColorScheme(
    primary = StudioColors.CyanAccent,
    onPrimary = Color(0xFF031419),
    secondary = StudioColors.AmberAccent,
    onSecondary = Color(0xFF1C1300),
    background = StudioColors.Background,
    onBackground = StudioColors.TextPrimary,
    surface = StudioColors.Surface,
    onSurface = StudioColors.TextPrimary,
    surfaceVariant = StudioColors.SurfaceElevated,
    onSurfaceVariant = StudioColors.TextSecondary,
    error = StudioColors.RoseAlert
)

@Composable
fun LiveSwapTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = LiveSwapDarkColorScheme,
        content = content
    )
}
