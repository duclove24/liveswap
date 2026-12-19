package com.liveswap.ai.model

/**
 * Represents a saved portrait in the Target Face Library.
 * All heavy computations (512-dim ArcFace embedding, emap-projected latent vector,
 * 478 normalized MediaPipe landmarks, and Delaunay triangle indices) are precomputed
 * once on import and cached to disk for instant (0ms) switching while camera is live.
 */
data class TargetFaceProfile(
    val id: String,
    val displayName: String,
    val imagePath: String,
    val thumbnailPath: String,
    val createdAtMs: Long,
    val hasArcFaceEmbedding: Boolean,
    val hasMeshLandmarks: Boolean
)

/**
 * Loaded in-memory target face data actively bound to the live swap pipeline.
 */
class LoadedTargetFace(
    val profile: TargetFaceProfile,
    val arcFaceEmbedding: FloatArray?,   // L2-normalized 512-dim ArcFace vector
    var inSwapperLatent: FloatArray?,    // L2-normalized 512-dim (embedding @ emap) vector
    val portraitRgbBytes: ByteArray?,    // Cached portrait RGB image bytes (for 3D Mesh Warp)
    val portraitWidth: Int,
    val portraitHeight: Int,
    val meshLandmarks: FloatArray?,      // 478 * 2 normalized (x, y) landmarks in portrait space
    val delaunayTriangles: IntArray?     // Flat triples [i0, i1, i2, ...] indexing MESH_SUBSET_INDICES
)
