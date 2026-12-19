package com.liveswap.ai.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.liveswap.ai.model.AnalysisResolution
import com.liveswap.ai.model.ExecutionBackend
import com.liveswap.ai.model.SwapConfig
import com.liveswap.ai.model.SwapMode
import com.liveswap.ai.ui.theme.StudioColors
import kotlin.math.roundToInt

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TuningControlPanel(
    config: SwapConfig,
    inSwapperReady: Boolean,
    activeBackendLabel: String,
    onUpdateConfig: ((SwapConfig) -> SwapConfig) -> Unit,
    onSelectMode: (SwapMode) -> Unit,
    onResetDefaults: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(max = 450.dp)
            .clip(RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp))
            .background(StudioColors.SurfaceGlass)
            .border(
                width = 1.dp,
                color = StudioColors.BorderSubtle,
                shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)
            )
            .padding(horizontal = 18.dp, vertical = 14.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "Tinh chỉnh GPU & AI thời gian thực",
                color = StudioColors.TextPrimary,
                fontWeight = FontWeight.Bold,
                fontSize = 15.5.sp
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onResetDefaults, modifier = Modifier.size(36.dp)) {
                    Icon(
                        imageVector = Icons.Rounded.Refresh,
                        contentDescription = "Khôi phục mặc định",
                        tint = StudioColors.TextSecondary,
                        modifier = Modifier.size(20.dp)
                    )
                }
                IconButton(onClick = onDismiss, modifier = Modifier.size(36.dp)) {
                    Icon(
                        imageVector = Icons.Rounded.Close,
                        contentDescription = "Đóng",
                        tint = StudioColors.TextPrimary,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SectionTitle("Chế độ thay mặt (OpenGL ES 3.0 GPU)")
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                SwapMode.entries.forEach { mode ->
                    val selected = config.swapMode == mode
                    val badge = if (mode == SwapMode.AI_INSWAPPER && !inSwapperReady) " (Cần ONNX)" else ""
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(12.dp))
                            .background(
                                if (selected) StudioColors.CyanAccent.copy(alpha = 0.22f)
                                else StudioColors.SurfaceElevated
                            )
                            .border(
                                width = 1.dp,
                                color = if (selected) StudioColors.CyanAccent else StudioColors.BorderSubtle,
                                shape = RoundedCornerShape(12.dp)
                            )
                            .clickable { onSelectMode(mode) }
                            .padding(horizontal = 10.dp, vertical = 10.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "${mode.shortLabel}$badge",
                            color = if (selected) StudioColors.CyanAccent else StudioColors.TextPrimary,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1
                        )
                    }
                }
            }

            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                StudioToggleChip(
                    label = "Giữ mắt thật",
                    selected = config.keepRealEyes,
                    onClick = { onUpdateConfig { it.copy(keepRealEyes = !it.keepRealEyes) } }
                )
                StudioToggleChip(
                    label = "Giữ miệng thật",
                    selected = config.keepRealMouth,
                    onClick = { onUpdateConfig { it.copy(keepRealMouth = !it.keepRealMouth) } }
                )
                StudioToggleChip(
                    label = "Chống rung (One-Euro)",
                    selected = config.temporalSmoothing,
                    onClick = { onUpdateConfig { it.copy(temporalSmoothing = !it.temporalSmoothing) } }
                )
                StudioToggleChip(
                    label = "Lật gương cam trước",
                    selected = config.mirrorFrontCamera,
                    onClick = { onUpdateConfig { it.copy(mirrorFrontCamera = !it.mirrorFrontCamera) } }
                )
                StudioToggleChip(
                    label = "Lưới điểm GPU",
                    selected = config.showLandmarksOverlay,
                    onClick = { onUpdateConfig { it.copy(showLandmarksOverlay = !it.showLandmarksOverlay) } }
                )
            }

            HorizontalDivider(color = StudioColors.BorderSubtle)

            SectionTitle("Shader hòa trộn thời gian thực (< 1 ms GPU)")

            TuningSliderRow(
                label = "Khớp màu da & ánh sáng",
                valueText = "${(config.colorMatchStrength * 100).roundToInt()}%",
                value = config.colorMatchStrength,
                valueRange = 0f..1f,
                onValueChange = { v -> onUpdateConfig { it.copy(colorMatchStrength = v) } }
            )
            TuningSliderRow(
                label = "Độ mượt viền (Feather)",
                valueText = "${(config.maskFeather * 100).roundToInt()}%",
                value = config.maskFeather,
                valueRange = 0.05f..1f,
                onValueChange = { v -> onUpdateConfig { it.copy(maskFeather = v) } }
            )
            TuningSliderRow(
                label = "Độ sáng khuôn mặt",
                valueText = "${if (config.brightnessOffset >= 0f) "+" else ""}${(config.brightnessOffset * 100).roundToInt()}%",
                value = config.brightnessOffset,
                valueRange = -0.35f..0.35f,
                onValueChange = { v -> onUpdateConfig { it.copy(brightnessOffset = v) } }
            )
            TuningSliderRow(
                label = "Độ hòa trộn (Blend)",
                valueText = "${(config.blendOpacity * 100).roundToInt()}%",
                value = config.blendOpacity,
                valueRange = 0f..1f,
                onValueChange = { v -> onUpdateConfig { it.copy(blendOpacity = v) } }
            )
            TuningSliderRow(
                label = "Độ sắc nét (GPU Unsharp)",
                valueText = "${(config.sharpenStrength * 100).roundToInt()}%",
                value = config.sharpenStrength,
                valueRange = 0f..1f,
                onValueChange = { v -> onUpdateConfig { it.copy(sharpenStrength = v) } }
            )

            HorizontalDivider(color = StudioColors.BorderSubtle)

            SectionTitle("Phần cứng tăng tốc AI (Đang chạy: $activeBackendLabel)")

            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                ExecutionBackend.entries.forEach { backend ->
                    val selected = config.backend == backend
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .background(
                                if (selected) StudioColors.AmberAccent.copy(alpha = 0.22f)
                                else StudioColors.SurfaceElevated
                            )
                            .border(
                                1.dp,
                                if (selected) StudioColors.AmberAccent else StudioColors.BorderSubtle,
                                RoundedCornerShape(10.dp)
                            )
                            .clickable { onUpdateConfig { it.copy(backend = backend) } }
                            .padding(vertical = 8.dp, horizontal = 12.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Text(
                                text = backend.label,
                                color = if (selected) StudioColors.AmberAccent else StudioColors.TextPrimary,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.Bold
                            )
                            Text(
                                text = backend.subtitleVi,
                                color = StudioColors.TextSecondary,
                                fontSize = 9.5.sp
                            )
                        }
                    }
                }
            }

            SectionTitle("Độ phân giải luồng theo dõi AI (Preview luôn chạy HD 60 FPS)")
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                AnalysisResolution.entries.forEach { res ->
                    val selected = config.resolution == res
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(10.dp))
                            .background(
                                if (selected) StudioColors.CyanAccent.copy(alpha = 0.18f)
                                else StudioColors.SurfaceElevated
                            )
                            .border(
                                1.dp,
                                if (selected) StudioColors.CyanAccent else StudioColors.BorderSubtle,
                                RoundedCornerShape(10.dp)
                            )
                            .clickable { onUpdateConfig { it.copy(resolution = res) } }
                            .padding(vertical = 8.dp, horizontal = 6.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = res.label,
                            color = if (selected) StudioColors.CyanAccent else StudioColors.TextPrimary,
                            fontSize = 10.5.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1
                        )
                    }
                }
            }

            Spacer(Modifier.height(6.dp))
        }
    }
}

@Composable
private fun SectionTitle(title: String) {
    Text(
        text = title,
        color = StudioColors.TextSecondary,
        fontSize = 12.sp,
        fontWeight = FontWeight.SemiBold
    )
}

@Composable
private fun StudioToggleChip(
    label: String,
    selected: Boolean,
    onClick: () -> Unit
) {
    FilterChip(
        selected = selected,
        onClick = onClick,
        label = { Text(label, fontSize = 12.sp) },
        colors = FilterChipDefaults.filterChipColors(
            containerColor = StudioColors.SurfaceElevated,
            labelColor = StudioColors.TextPrimary,
            selectedContainerColor = StudioColors.CyanAccent.copy(alpha = 0.22f),
            selectedLabelColor = StudioColors.CyanAccent
        ),
        border = FilterChipDefaults.filterChipBorder(
            enabled = true,
            selected = selected,
            borderColor = StudioColors.BorderSubtle,
            selectedBorderColor = StudioColors.CyanAccent
        )
    )
}

@Composable
private fun TuningSliderRow(
    label: String,
    valueText: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    onValueChange: (Float) -> Unit
) {
    Column(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(text = label, color = StudioColors.TextPrimary, fontSize = 13.sp)
            Text(
                text = valueText,
                color = StudioColors.CyanAccent,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            colors = SliderDefaults.colors(
                thumbColor = StudioColors.CyanAccent,
                activeTrackColor = StudioColors.CyanAccent,
                inactiveTrackColor = Color.White.copy(alpha = 0.16f)
            ),
            modifier = Modifier.height(30.dp)
        )
    }
}
