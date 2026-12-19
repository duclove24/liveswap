package com.liveswap.ai.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.liveswap.ai.camera.CameraController
import com.liveswap.ai.model.ModelId
import com.liveswap.ai.model.SwapMode
import com.liveswap.ai.ui.components.LiveCameraCanvas
import com.liveswap.ai.ui.components.ModelManagerSheet
import com.liveswap.ai.ui.components.TargetFaceStrip
import com.liveswap.ai.ui.components.TuningControlPanel
import com.liveswap.ai.ui.theme.StudioColors
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

@Composable
fun LiveSwapScreen(
    viewModel: MainViewModel,
    hasCameraPermission: Boolean,
    onRequestCameraPermission: () -> Unit,
    onPickPortraitImage: () -> Unit,
    onPickLocalModelFile: (ModelId) -> Unit
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val liveFrame by viewModel.liveFrame.collectAsStateWithLifecycle()
    val modelStatuses by viewModel.modelStatuses.collectAsStateWithLifecycle()

    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraController = remember { CameraController(context) }

    var showDetailedLatency by remember { mutableStateOf(false) }

    // Bind / re-bind CameraX whenever permission, lens facing, or capture resolution changes
    LaunchedEffect(hasCameraPermission, uiState.config.useFrontCamera, uiState.config.resolution) {
        if (hasCameraPermission) {
            cameraController.startCamera(
                lifecycleOwner = lifecycleOwner,
                useFrontCamera = uiState.config.useFrontCamera,
                resolution = uiState.config.resolution,
                onFrameAvailable = { bmp, rot, isFront ->
                    viewModel.onCameraFrame(bmp, rot, isFront)
                },
                onError = { msg -> viewModel.reportError(msg) }
            )
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            cameraController.shutdown()
        }
    }

    // Auto-dismiss transient status banners after 4 seconds
    LaunchedEffect(uiState.statusBanner) {
        if (uiState.statusBanner != null) {
            delay(4000L)
            viewModel.clearBanner()
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(StudioColors.Background)
    ) {
        if (!hasCameraPermission) {
            CameraPermissionPrompt(onRequestCameraPermission = onRequestCameraPermission)
        } else {
            // 1. Live full-bleed real-time camera face-swap canvas
            LiveCameraCanvas(frameState = liveFrame)

            // Subtle top & bottom scrim gradients for crisp HUD legibility
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(130.dp)
                    .align(Alignment.TopCenter)
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Black.copy(alpha = 0.65f), Color.Transparent)
                        )
                    )
            )
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(250.dp)
                    .align(Alignment.BottomCenter)
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.82f))
                        )
                    )
            )

            // 2. Top Studio Bar: Telemetry HUD (left) + Model Manager / Split Compare / Flip Camera (right)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp)
                    .align(Alignment.TopCenter),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top
            ) {
                // Telemetry Pill (tap to toggle detailed ms breakdown)
                Column(
                    modifier = Modifier
                        .clip(RoundedCornerShape(14.dp))
                        .background(StudioColors.SurfaceGlass)
                        .border(1.dp, StudioColors.BorderSubtle, RoundedCornerShape(14.dp))
                        .clickable { showDetailedLatency = !showDetailedLatency }
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val dotColor = when {
                            uiState.telemetry.faceDetected -> StudioColors.EmeraldReady
                            uiState.mediaPipeReady -> StudioColors.AmberAccent
                            else -> StudioColors.RoseAlert
                        }
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(dotColor)
                        )
                        Spacer(Modifier.width(7.dp))
                        Text(
                            text = "${uiState.telemetry.fps.roundToInt()} FPS",
                            color = StudioColors.CyanAccent,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.ExtraBold
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = uiState.telemetry.activeModeLabel,
                            color = StudioColors.TextPrimary,
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Medium
                        )
                    }

                    if (showDetailedLatency) {
                        Spacer(Modifier.height(4.dp))
                        val t = uiState.telemetry
                        Text(
                            text = "MP ${t.landmarkMs.roundToInt()}ms · AI ${t.inferenceMs.roundToInt()}ms · CV ${t.blendMs.roundToInt()}ms · ${t.activeBackendLabel}",
                            color = StudioColors.TextSecondary,
                            fontSize = 10.5.sp
                        )
                    }
                }

                // Top-Right Action Icons
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val allAiReady = uiState.mediaPipeReady && uiState.arcFaceReady && uiState.inSwapperReady
                    Box {
                        TopGlassIconButton(
                            onClick = { viewModel.setShowModelSheet(true) },
                            active = !allAiReady
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Memory,
                                contentDescription = "Quản lý Model AI",
                                tint = if (allAiReady) StudioColors.EmeraldReady else StudioColors.AmberAccent,
                                modifier = Modifier.size(21.dp)
                            )
                        }
                    }

                    TopGlassIconButton(
                        onClick = { viewModel.toggleSplitComparison() },
                        active = uiState.config.splitComparison
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Compare,
                            contentDescription = "So sánh Trước / Sau",
                            tint = if (uiState.config.splitComparison) StudioColors.CyanAccent else Color.White,
                            modifier = Modifier.size(21.dp)
                        )
                    }

                    TopGlassIconButton(
                        onClick = { viewModel.flipCamera() },
                        active = false
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Cameraswitch,
                            contentDescription = "Đổi camera trước/sau",
                            tint = Color.White,
                            modifier = Modifier.size(21.dp)
                        )
                    }
                }
            }

            // Transient toast / status banner
            AnimatedVisibility(
                visible = uiState.statusBanner != null,
                enter = fadeIn(),
                exit = fadeOut(),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 68.dp, start = 20.dp, end = 20.dp)
            ) {
                uiState.statusBanner?.let { msg ->
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(14.dp))
                            .background(StudioColors.Surface.copy(alpha = 0.92f))
                            .border(1.dp, StudioColors.CyanAccent.copy(alpha = 0.5f), RoundedCornerShape(14.dp))
                            .clickable { viewModel.clearBanner() }
                            .padding(horizontal = 14.dp, vertical = 10.dp)
                    ) {
                        Text(
                            text = msg,
                            color = StudioColors.TextPrimary,
                            fontSize = 12.5.sp,
                            textAlign = TextAlign.Center
                        )
                    }
                }
            }

            // Engine loading indicator
            if (uiState.isInitializingEngine) {
                Box(
                    modifier = Modifier
                        .align(Alignment.Center)
                        .clip(RoundedCornerShape(16.dp))
                        .background(StudioColors.SurfaceGlass)
                        .padding(horizontal = 20.dp, vertical = 14.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(20.dp),
                            strokeWidth = 2.5.dp,
                            color = StudioColors.CyanAccent
                        )
                        Spacer(Modifier.width(12.dp))
                        Text(
                            text = "Đang nạp ONNX / MediaPipe...",
                            color = StudioColors.TextPrimary,
                            fontSize = 13.sp
                        )
                    }
                }
            }

            // 3. Bottom Area: either Tuning Control Panel OR Target Face Carousel + Capture Controls
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
            ) {
                AnimatedVisibility(
                    visible = !uiState.showTuningPanel,
                    enter = fadeIn() + slideInVertically { it / 2 },
                    exit = fadeOut() + slideOutVertically { it / 2 }
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 16.dp),
                        verticalArrangement = Arrangement.spacedBy(16.dp)
                    ) {
                        // Instant Target Face Switcher Strip
                        TargetFaceStrip(
                            profiles = uiState.targetFaces,
                            selectedFaceId = uiState.selectedFaceId,
                            swapEnabled = uiState.config.swapEnabled,
                            isImporting = uiState.isBusyImportingFace,
                            onAddFaceClick = onPickPortraitImage,
                            onToggleOriginal = { viewModel.toggleSwapEnabled() },
                            onSelectFace = { viewModel.selectTargetFace(it) },
                            onDeleteFace = { viewModel.deleteTargetFace(it) }
                        )

                        // Bottom Studio Action Bar
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 24.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            // Tuning Sliders Button
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier.clickable { viewModel.setShowTuningPanel(true) }
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(48.dp)
                                        .clip(CircleShape)
                                        .background(StudioColors.SurfaceGlass)
                                        .border(1.dp, StudioColors.BorderSubtle, CircleShape),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Tune,
                                        contentDescription = "Tinh chỉnh",
                                        tint = Color.White,
                                        modifier = Modifier.size(22.dp)
                                    )
                                }
                                Spacer(Modifier.height(4.dp))
                                Text("Tinh chỉnh", color = StudioColors.TextPrimary, fontSize = 11.sp)
                            }

                            // Capture Photo Shutter Button
                            Box(
                                modifier = Modifier
                                    .size(74.dp)
                                    .clip(CircleShape)
                                    .border(3.5.dp, Color.White, CircleShape)
                                    .padding(6.dp)
                                    .clip(CircleShape)
                                    .background(StudioColors.CyanAccent)
                                    .clickable { viewModel.captureSnapshotToGallery() },
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.CameraAlt,
                                    contentDescription = "Chụp ảnh kết quả",
                                    tint = Color(0xFF031419),
                                    modifier = Modifier.size(28.dp)
                                )
                            }

                            // Quick Switch AI InSwapper <-> 3D Mesh Warp
                            val nextMode = if (uiState.config.swapMode == SwapMode.AI_INSWAPPER) {
                                SwapMode.MESH_3D_WARP
                            } else {
                                SwapMode.AI_INSWAPPER
                            }
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                modifier = Modifier.clickable { viewModel.setSwapMode(nextMode) }
                            ) {
                                Box(
                                    modifier = Modifier
                                        .size(48.dp)
                                        .clip(CircleShape)
                                        .background(
                                            if (uiState.config.swapMode == SwapMode.AI_INSWAPPER) {
                                                StudioColors.CyanAccent.copy(alpha = 0.2f)
                                            } else {
                                                StudioColors.AmberAccent.copy(alpha = 0.2f)
                                            }
                                        )
                                        .border(
                                            1.dp,
                                            if (uiState.config.swapMode == SwapMode.AI_INSWAPPER) {
                                                StudioColors.CyanAccent
                                            } else {
                                                StudioColors.AmberAccent
                                            },
                                            CircleShape
                                        ),
                                    contentAlignment = Alignment.Center
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.AutoAwesome,
                                        contentDescription = "Đổi chế độ AI / Lưới 3D",
                                        tint = if (uiState.config.swapMode == SwapMode.AI_INSWAPPER) {
                                            StudioColors.CyanAccent
                                        } else {
                                            StudioColors.AmberAccent
                                        },
                                        modifier = Modifier.size(22.dp)
                                    )
                                }
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = uiState.config.swapMode.shortLabel,
                                    color = StudioColors.TextPrimary,
                                    fontSize = 11.sp
                                )
                            }
                        }
                    }
                }

                // Translucent Live Tuning Drawer
                AnimatedVisibility(
                    visible = uiState.showTuningPanel,
                    enter = slideInVertically { it } + fadeIn(),
                    exit = slideOutVertically { it } + fadeOut()
                ) {
                    TuningControlPanel(
                        config = uiState.config,
                        inSwapperReady = uiState.inSwapperReady,
                        onUpdateConfig = { viewModel.updateConfig(it) },
                        onSelectMode = { viewModel.setSwapMode(it) },
                        onResetDefaults = { viewModel.resetSlidersToDefault() },
                        onDismiss = { viewModel.setShowTuningPanel(false) }
                    )
                }
            }
        }

        // 4. Model Manager Bottom Sheet
        if (uiState.showModelSheet) {
            ModelManagerSheet(
                statuses = modelStatuses,
                emapReady = uiState.telemetry.emapReady || uiState.inSwapperReady,
                openCvReady = uiState.openCvReady,
                onDownload = { viewModel.downloadModel(it) },
                onCancelDownload = { viewModel.cancelModelDownload(it) },
                onImportLocal = onPickLocalModelFile,
                onDelete = { viewModel.deleteModel(it) },
                onUpdateUrl = { id, url -> viewModel.updateModelUrl(id, url) },
                onDismiss = { viewModel.setShowModelSheet(false) }
            )
        }
    }
}

@Composable
private fun TopGlassIconButton(
    onClick: () -> Unit,
    active: Boolean,
    content: @Composable () -> Unit
) {
    IconButton(
        onClick = onClick,
        modifier = Modifier
            .size(42.dp)
            .clip(CircleShape)
            .background(StudioColors.SurfaceGlass)
            .border(
                width = 1.dp,
                color = if (active) StudioColors.CyanAccent else StudioColors.BorderSubtle,
                shape = CircleShape
            )
    ) {
        content()
    }
}

@Composable
private fun CameraPermissionPrompt(onRequestCameraPermission: () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Text(
            text = "LiveSwap AI",
            color = StudioColors.CyanAccent,
            fontSize = 26.sp,
            fontWeight = FontWeight.ExtraBold
        )
        Spacer(Modifier.height(12.dp))
        Text(
            text = "Ứng dụng cần quyền truy cập Camera để theo dõi khuôn mặt và thay khuôn mặt thời gian thực trực tiếp trên thiết bị (100% offline).",
            color = StudioColors.TextSecondary,
            fontSize = 14.sp,
            textAlign = TextAlign.Center,
            lineHeight = 20.sp
        )
        Spacer(Modifier.height(24.dp))
        Button(
            onClick = onRequestCameraPermission,
            colors = ButtonDefaults.buttonColors(
                containerColor = StudioColors.CyanAccent,
                contentColor = Color(0xFF031419)
            )
        ) {
            Text("Cấp quyền Camera", fontWeight = FontWeight.Bold)
        }
    }
}
