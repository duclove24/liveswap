package com.liveswap.ai.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.CloudDownload
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.liveswap.ai.model.ModelId
import com.liveswap.ai.model.ModelInstallState
import com.liveswap.ai.model.ModelStatus
import com.liveswap.ai.ui.theme.StudioColors

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelManagerSheet(
    statuses: Map<ModelId, ModelStatus>,
    emapReady: Boolean,
    openCvReady: Boolean,
    activeBackendLabel: String,
    mediaPipeDelegate: String,
    onDownload: (ModelId) -> Unit,
    onCancelDownload: (ModelId) -> Unit,
    onImportLocal: (ModelId) -> Unit,
    onDelete: (ModelId) -> Unit,
    onUpdateUrl: (ModelId, String) -> Unit,
    onDismiss: () -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = StudioColors.Surface,
        contentColor = StudioColors.TextPrimary
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 18.dp)
                .padding(bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column {
                    Text(
                        text = "Quản lý Model AI (GPU / QNN)",
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Bold,
                        color = StudioColors.TextPrimary
                    )
                    Text(
                        text = "100% chạy trực tiếp trên Adreno GPU & Hexagon NPU",
                        fontSize = 12.sp,
                        color = StudioColors.TextSecondary
                    )
                }
                IconButton(onClick = onDismiss) {
                    Icon(Icons.Rounded.Close, contentDescription = "Đóng", tint = StudioColors.TextPrimary)
                }
            }

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(StudioColors.SurfaceElevated)
                    .padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = "MediaPipe: $mediaPipeDelegate · OpenCV: ${if (openCvReady) "OK" else "Lỗi"}",
                        color = StudioColors.EmeraldReady,
                        fontSize = 11.5.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = "emap: ${if (emapReady) "Sẵn sàng" else "Tự trích"}",
                        color = if (emapReady) StudioColors.EmeraldReady else StudioColors.TextSecondary,
                        fontSize = 11.5.sp
                    )
                }
                Text(
                    text = "ONNX Accelerator: $activeBackendLabel",
                    color = StudioColors.CyanAccent,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }

            ModelId.entries.forEach { modelId ->
                val status = statuses[modelId] ?: ModelStatus(modelId)
                ModelItemCard(
                    status = status,
                    onDownload = { onDownload(modelId) },
                    onCancel = { onCancelDownload(modelId) },
                    onImportLocal = { onImportLocal(modelId) },
                    onDelete = { onDelete(modelId) },
                    onUpdateUrl = { onUpdateUrl(modelId, it) }
                )
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(12.dp))
                    .background(StudioColors.AmberAccent.copy(alpha = 0.12f))
                    .border(1.dp, StudioColors.AmberAccent.copy(alpha = 0.45f), RoundedCornerShape(12.dp))
                    .padding(12.dp),
                verticalAlignment = Alignment.Top
            ) {
                Icon(
                    imageVector = Icons.Rounded.Info,
                    contentDescription = null,
                    tint = StudioColors.AmberAccent,
                    modifier = Modifier
                        .padding(top = 2.dp)
                        .size(18.dp)
                )
                Spacer(Modifier.width(10.dp))
                Text(
                    text = "Lưu ý giấy phép: Trọng số InsightFace (w600k_r50) và InSwapper 128 có giới hạn sử dụng phi thương mại (nghiên cứu / thử nghiệm cá nhân). Miễn phí tải xuống không đồng nghĩa được sử dụng thương mại. Nên dùng bản FP16 (~277 MB) để đạt tốc độ cao nhất trên GPU Adreno / NPU Hexagon.",
                    color = StudioColors.TextPrimary,
                    fontSize = 11.5.sp,
                    lineHeight = 16.sp
                )
            }
        }
    }
}

@Composable
private fun ModelItemCard(
    status: ModelStatus,
    onDownload: () -> Unit,
    onCancel: () -> Unit,
    onImportLocal: () -> Unit,
    onDelete: () -> Unit,
    onUpdateUrl: (String) -> Unit
) {
    var editingUrl by remember { mutableStateOf(false) }
    var draftUrl by remember(status.customUrl) { mutableStateOf(status.customUrl) }

    val borderColor = when (status.state) {
        ModelInstallState.READY -> StudioColors.EmeraldReady.copy(alpha = 0.45f)
        ModelInstallState.ERROR -> StudioColors.RoseAlert.copy(alpha = 0.6f)
        ModelInstallState.DOWNLOADING, ModelInstallState.IMPORTING -> StudioColors.CyanAccent.copy(alpha = 0.6f)
        ModelInstallState.MISSING -> StudioColors.BorderSubtle
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .background(StudioColors.SurfaceElevated)
            .border(1.dp, borderColor, RoundedCornerShape(14.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = status.id.title,
                    color = StudioColors.TextPrimary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "${status.id.fileName} · ${status.id.approxSizeLabel}",
                    color = StudioColors.CyanAccent,
                    fontSize = 11.5.sp
                )
            }

            when (status.state) {
                ModelInstallState.READY -> Icon(
                    Icons.Rounded.CheckCircle,
                    contentDescription = "Sẵn sàng",
                    tint = StudioColors.EmeraldReady,
                    modifier = Modifier.size(22.dp)
                )
                ModelInstallState.ERROR -> Icon(
                    Icons.Rounded.Warning,
                    contentDescription = "Lỗi",
                    tint = StudioColors.RoseAlert,
                    modifier = Modifier.size(22.dp)
                )
                else -> {}
            }
        }

        Text(
            text = status.id.roleVi,
            color = StudioColors.TextSecondary,
            fontSize = 12.sp,
            lineHeight = 16.sp
        )

        Text(
            text = "Giấy phép: ${status.id.licenseNoteVi}",
            color = StudioColors.TextSecondary.copy(alpha = 0.8f),
            fontSize = 11.sp
        )

        if (status.state == ModelInstallState.DOWNLOADING || status.state == ModelInstallState.IMPORTING) {
            if (status.progress > 0f && status.state == ModelInstallState.DOWNLOADING) {
                LinearProgressIndicator(
                    progress = { status.progress },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = StudioColors.CyanAccent,
                    trackColor = Color.White.copy(alpha = 0.12f)
                )
            } else {
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(6.dp)
                        .clip(RoundedCornerShape(4.dp)),
                    color = StudioColors.CyanAccent,
                    trackColor = Color.White.copy(alpha = 0.12f)
                )
            }
        }

        if (status.statusDetail.isNotEmpty()) {
            Text(
                text = status.statusDetail,
                color = when (status.state) {
                    ModelInstallState.READY -> StudioColors.EmeraldReady
                    ModelInstallState.ERROR -> StudioColors.RoseAlert
                    else -> StudioColors.CyanAccent
                },
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium
            )
        }

        if (editingUrl) {
            OutlinedTextField(
                value = draftUrl,
                onValueChange = { draftUrl = it },
                label = { Text("URL tải trực tiếp (.onnx / .task)", fontSize = 11.sp) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End
            ) {
                TextButton(onClick = {
                    draftUrl = status.id.defaultUrl
                    onUpdateUrl(status.id.defaultUrl)
                    editingUrl = false
                }) {
                    Text("Mặc định", color = StudioColors.TextSecondary, fontSize = 12.sp)
                }
                TextButton(onClick = {
                    onUpdateUrl(draftUrl)
                    editingUrl = false
                }) {
                    Text("Lưu URL", color = StudioColors.CyanAccent, fontSize = 12.sp)
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            val isBusy = status.state == ModelInstallState.DOWNLOADING ||
                status.state == ModelInstallState.IMPORTING

            if (isBusy) {
                OutlinedButton(
                    onClick = onCancel,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("Hủy", color = StudioColors.RoseAlert, fontSize = 12.sp)
                }
            } else {
                Button(
                    onClick = onDownload,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (status.state == ModelInstallState.READY) {
                            StudioColors.Surface
                        } else {
                            StudioColors.CyanAccent
                        },
                        contentColor = if (status.state == ModelInstallState.READY) {
                            StudioColors.TextPrimary
                        } else {
                            Color(0xFF031419)
                        }
                    ),
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Rounded.CloudDownload, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = if (status.state == ModelInstallState.READY) "Tải lại" else "Tải về",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                }

                OutlinedButton(
                    onClick = onImportLocal,
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Rounded.FolderOpen, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Nhập file", fontSize = 12.sp)
                }

                IconButton(onClick = { editingUrl = !editingUrl }, modifier = Modifier.size(36.dp)) {
                    Icon(
                        Icons.Rounded.Link,
                        contentDescription = "Sửa URL",
                        tint = StudioColors.TextSecondary,
                        modifier = Modifier.size(18.dp)
                    )
                }

                if (status.state == ModelInstallState.READY) {
                    IconButton(onClick = onDelete, modifier = Modifier.size(36.dp)) {
                        Icon(
                            Icons.Rounded.DeleteOutline,
                            contentDescription = "Xóa model",
                            tint = StudioColors.RoseAlert,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
            }
        }
    }
}
