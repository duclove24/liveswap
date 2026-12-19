package com.liveswap.ai.ui.components

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AddPhotoAlternate
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import com.liveswap.ai.model.TargetFaceProfile
import com.liveswap.ai.ui.theme.StudioColors
import java.io.File

/**
 * Floating horizontal Target Face Library carousel for 0ms instant face switching
 * directly on top of the live camera feed.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun TargetFaceStrip(
    profiles: List<TargetFaceProfile>,
    selectedFaceId: String?,
    swapEnabled: Boolean,
    isImporting: Boolean,
    onAddFaceClick: () -> Unit,
    onToggleOriginal: () -> Unit,
    onSelectFace: (String) -> Unit,
    onDeleteFace: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    var pendingDeleteProfile by remember { mutableStateOf<TargetFaceProfile?>(null) }

    LazyRow(
        modifier = modifier.fillMaxWidth(),
        contentPadding = PaddingValues(horizontal = 16.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        // 1. Add New Target Portrait button
        item(key = "add_face") {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.width(62.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(58.dp)
                        .clip(CircleShape)
                        .background(StudioColors.CyanAccent.copy(alpha = 0.16f))
                        .border(1.5.dp, StudioColors.CyanAccent, CircleShape)
                        .clickable(enabled = !isImporting, onClick = onAddFaceClick),
                    contentAlignment = Alignment.Center
                ) {
                    if (isImporting) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(24.dp),
                            strokeWidth = 2.5.dp,
                            color = StudioColors.CyanAccent
                        )
                    } else {
                        Icon(
                            imageVector = Icons.Rounded.AddPhotoAlternate,
                            contentDescription = "Thêm khuôn mặt đích",
                            tint = StudioColors.CyanAccent,
                            modifier = Modifier.size(26.dp)
                        )
                    }
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "Thêm mặt",
                    color = StudioColors.TextPrimary,
                    fontSize = 11.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        // 2. Original Camera / Bypass button
        item(key = "original_cam") {
            val isOriginalActive = !swapEnabled || selectedFaceId == null
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.width(60.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(56.dp)
                        .clip(CircleShape)
                        .background(StudioColors.SurfaceGlass)
                        .border(
                            width = if (isOriginalActive) 2.5.dp else 1.dp,
                            color = if (isOriginalActive) Color.White else StudioColors.BorderSubtle,
                            shape = CircleShape
                        )
                        .clickable(onClick = onToggleOriginal),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Rounded.VisibilityOff,
                        contentDescription = "Mặt thật",
                        tint = if (isOriginalActive) Color.White else StudioColors.TextSecondary,
                        modifier = Modifier.size(24.dp)
                    )
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = "Mặt gốc",
                    color = if (isOriginalActive) Color.White else StudioColors.TextSecondary,
                    fontSize = 11.sp,
                    maxLines = 1
                )
            }
        }

        // 3. Saved Target Faces in Library (tap to switch instantly, long-press to delete)
        items(profiles, key = { it.id }) { profile ->
            val isSelected = swapEnabled && selectedFaceId == profile.id
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.width(62.dp)
            ) {
                Box(
                    modifier = Modifier.size(58.dp),
                    contentAlignment = Alignment.Center
                ) {
                    AsyncImage(
                        model = File(profile.thumbnailPath),
                        contentDescription = profile.displayName,
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .size(if (isSelected) 58.dp else 54.dp)
                            .clip(CircleShape)
                            .border(
                                width = if (isSelected) 2.8.dp else 1.2.dp,
                                color = if (isSelected) StudioColors.CyanAccent else StudioColors.BorderSubtle,
                                shape = CircleShape
                            )
                            .combinedClickable(
                                onClick = { onSelectFace(profile.id) },
                                onLongClick = { pendingDeleteProfile = profile }
                            )
                    )

                    // Small AI badge indicating cached 512-dim ArcFace identity vector is ready
                    if (profile.hasArcFaceEmbedding) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.BottomEnd)
                                .clip(RoundedCornerShape(6.dp))
                                .background(StudioColors.CyanAccent)
                                .padding(horizontal = 4.dp, vertical = 1.dp)
                        ) {
                            Text(
                                text = "AI",
                                color = Color(0xFF031419),
                                fontSize = 8.sp,
                                fontWeight = FontWeight.ExtraBold
                            )
                        }
                    }
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = profile.displayName,
                    color = if (isSelected) StudioColors.CyanAccent else StudioColors.TextPrimary,
                    fontSize = 11.sp,
                    fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Normal,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }

    pendingDeleteProfile?.let { target ->
        AlertDialog(
            onDismissRequest = { pendingDeleteProfile = null },
            containerColor = StudioColors.Surface,
            title = { Text("Xóa khuôn mặt đích?", color = StudioColors.TextPrimary) },
            text = {
                Text(
                    "Xóa \"${target.displayName}\" khỏi thư viện khuôn mặt đã lưu?",
                    color = StudioColors.TextSecondary
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        onDeleteFace(target.id)
                        pendingDeleteProfile = null
                    }
                ) {
                    Text("Xóa", color = StudioColors.RoseAlert)
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingDeleteProfile = null }) {
                    Text("Hủy", color = StudioColors.TextSecondary)
                }
            }
        )
    }
}
