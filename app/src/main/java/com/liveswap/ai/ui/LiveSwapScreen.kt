package com.liveswap.ai.ui

import android.graphics.SurfaceTexture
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
import com.liveswap.ai.gpu.GpuFaceSwapRenderer
import com.liveswap.ai.model.ModelId
import com.liveswap.ai.model.SwapMode
import com.liveswap.ai.ui.components.LiveCameraGlView
import com.liveswap.ai.ui.components.ModelManagerSheet
import com.liveswap.ai.ui.components.TargetFaceStrip
import com.liveswap.ai.ui.components.TuningControlPanel
import com.liveswap.ai.ui.theme.StudioColors
import kotlinx.coroutines.delay
import java.util.Locale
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
    val modelStatuses by viewModel.modelStatuses.collectAsStateWithLifecycle()

    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraController = remember { CameraController(context) }

    var glRenderer by remember { mutableStateOf<GpuFaceSwapRenderer?>(null) }
    var glSurfaceTexture by remember { mutableStateOf<SurfaceTexture?>(null) }
    var showDetailedLatency by remember { mutableStateOf(true) }

    // Push config updates immediately into OpenGL ES 3.0 GPU uniforms (<0.5ms live response)
    LaunchedEffect(uiState.config, glRenderer) {
        glRenderer?.updateConfig(uiState.config)
    }

    // Bind dual CameraX streams once BOTH camera permission AND GPU SurfaceTexture are ready
    LaunchedEffect(
        hasCameraPermission,
        glSurfaceTexture,
        uiState.config.useFrontCamera,
        uiState.config.resolution
    ) {
        val st = glSurfaceTexture
        if (hasCameraPermission && st != null) {
            cameraController.startCamera(
                lifecycleOwner = lifecycleOwner,
                surfaceTexture = st,
                useFrontCamera = uiState.config.useFrontCamera,
                resolution = uiState.config.resolution,
                onPreviewGeometry = { portraitW, portraitH, isFront ->
                    glRenderer?.updateCameraGeometry(portraitW, portraitH, isFront)
                },
                onAnalysisFrame = { bmp, rot, isFront ->
                    val gpuData = viewModel.processAnalysisFrameForGpu(bmp, rot, isFront)
                    glRenderer?.submitSwapFrame(gpuData)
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
            // 1. Full-bleed 60 FPS OpenGL ES 3.0 GPU Camera + Face Swap Surface
            LiveCameraGlView(
                onRendererReady = { renderer ->
                    glRenderer = renderer
                    renderer.updateConfig(uiState.config)
                },
                onSurfaceTextureReady = { st ->
                    glSurfaceTexture = st
                },
                onGpuMetrics = { fps, compMs ->
                    viewModel.onGpuRenderMetrics(fps, compMs)
                }
            )

            // Subtle top & bottom gradient scrims
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(135.dp)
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
                    .height(255.dp)
                    .align(Alignment.BottomCenter)
                    .background(
                        Brush.verticalGradient(
                            colors = listOf(Color.Transparent, Color.Black.copy(alpha = 0.84f))
                        )
                    )
            )

            // 2. Top Studio Bar: Live GPU + QNN Telemetry HUD & Quick Controls
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .statusBarsPadding()
                    .padding(horizontal = 14.dp, vertical = 10.dp)
                    .align(Alignment.TopCenter),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.Top
            ) {
                Column(
                    modifier = Modifier
                        .clip(RoundedCornerShape(14.dp))
                        .background(StudioColors.SurfaceGlass)
                        .border(1.dp, StudioColors.BorderSubtle, RoundedCornerShape(14.dp))
                        .clickable { showDetailedLatency = !showDetailedLatency }
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    val t = uiState.telemetry
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        val dotColor = when {
                            t.faceDetected -> StudioColors.EmeraldReady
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
                            text = "${t.renderFps.roundToInt()} FPS",
                            color = StudioColors.CyanAccent,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.ExtraBold
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = t.activeModeLabel,
                            color = StudioColors.TextPrimary,
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Medium
                        )
                    }

                    if (showDetailedLatency) {
                        Spacer(Modifier.height(3.dp))
                        val glMsStr = String.format(Locale.US, "%.1f", t.gpuCompositeMs)
                        Text(
                            text = "AI ${t.aiFps.roundToInt()}fps (${t.inferenceMs.roundToInt()}ms) · MP ${t.landmarkMs.roundToInt()}ms · GL ${glMsStr}ms",
                            color = StudioColors.TextSecondary,
                            fontSize = 10.sp
                        )
                        Text(
                            text = "GPU/NPU: ${t.activeBackendLabel}",
                            color = StudioColors.AmberAccent,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    val allAiReady = uiState.mediaPipeReady && uiState.arcFaceReady && uiState.inSwapperReady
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

            // Status Banner
            AnimatedVisibility(
                visible = uiState.statusBanner != null,
                enter = fadeIn(),
                exit = fadeOut(),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 86.dp, start = 20.dp, end = 20.dp)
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
                            text = "Đang nạp QNN GPU/NPU & MediaPipe...",
                            color = StudioColors.TextPrimary,
                            fontSize = 13.sp
                        )
                    }
                }
            }

            // 3. Bottom Area: Target Face Carousel + Capture Controls OR Translucent Tuning Drawer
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

                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 24.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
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

                            // Capture exact GPU framebuffer snapshot
                            Box(
                                modifier = Modifier
                                    .size(74.dp)
                                    .clip(CircleShape)
                                    .border(3.5.dp, Color.White, CircleShape)
                                    .padding(6.dp)
                                    .clip(CircleShape)
                                    .background(StudioColors.CyanAccent)
                                    .clickable {
                                        glRenderer?.requestSnapshot { bmp ->
                                            viewModel.saveGpuSnapshotToGallery(bmp)
                                        }
                                    },
                                contentAlignment = Alignment.Center
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.CameraAlt,
                                    contentDescription = "Chụp ảnh",
                                    tint = Color(0xFF031419),
                                    modifier = Modifier.size(28.dp)
                                )
                            }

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
                                        contentDescription = "Đổi chế độ AI / Lưới 3D GPU",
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

                AnimatedVisibility(
                    visible = uiState.showTuningPanel,
                    enter = slideInVertically { it } + fadeIn(),
                    exit = slideOutVertically { it } + fadeOut()
                ) {
                    TuningControlPanel(
                        config = uiState.config,
                        inSwapperReady = uiState.inSwapperReady,
                        activeBackendLabel = uiState.telemetry.activeBackendLabel,
                        onUpdateConfig = { viewModel.updateConfig(it) },
                        onSelectMode = { viewModel.setSwapMode(it) },
                        onResetDefaults = { viewModel.resetSlidersToDefault() },
                        onDismiss = { viewModel.setShowTuningPanel(false) }
                    )
                }
            }
        }

        if (uiState.showModelSheet) {
            ModelManagerSheet(
                statuses = modelStatuses,
                emapReady = uiState.telemetry.emapReady || uiState.inSwapperReady,
                openCvReady = uiState.openCvReady,
                activeBackendLabel = uiState.telemetry.activeBackendLabel,
                mediaPipeDelegate = uiState.telemetry.mediaPipeDelegate,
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
            text = "LiveSwap AI (GPU)",
            color = StudioColors.CyanAccent,
            fontSize = 26.sp,
            fontWeight = FontWeight.ExtraBold
        )
        Spacer(Modifier.height(12.dp))
        Text(
            text = "Ứng dụng cần quyền Camera để chạy thay khuôn mặt thời gian thực bằng GPU Adreno & Hexagon NPU trực tiếp trên thiết bị (100% offline).",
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
