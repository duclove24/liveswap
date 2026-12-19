package com.liveswap.ai.model

/**
 * Saved portrait in the persistent Target Face Library.
 * Embeddings, 478 landmarks, and Delaunay triangle indices are precomputed once on import
 * for 0ms instant switching while camera is running at 60 FPS.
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
 * Loaded in-memory target face actively bound to the live GPU swap pipeline.
 */
class LoadedTargetFace(
    val profile: TargetFaceProfile,
    val arcFaceEmbedding: FloatArray?,   // L2-normalized 512-dim ArcFace identity vector
    var inSwapperLatent: FloatArray?,    // L2-normalized 512-dim (embedding @ emap) latent vector
    val portraitRgbBytes: ByteArray?,    // Cached RGB bytes uploaded once to OpenGL ES texture
    val portraitWidth: Int,
    val portraitHeight: Int,
    val meshLandmarks: FloatArray?,      // 478 * 2 normalized (x, y) landmarks
    val delaunayTriangles: IntArray?,    // Flat triples [i0, i1, i2, ...] indexing MESH_SUBSET_INDICES
    val portraitMeanRgb: FloatArray = floatArrayOf(0.55f, 0.45f, 0.40f),
    val portraitStdRgb: FloatArray = floatArrayOf(0.18f, 0.16f, 0.15f)
)
