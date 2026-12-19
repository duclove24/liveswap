package com.liveswap.ai.gpu

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.os.SystemClock
import android.util.Log
import com.liveswap.ai.ai.FaceAlignment
import com.liveswap.ai.ai.InSwapperEngine
import com.liveswap.ai.model.SwapConfig
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Full-GPU OpenGL ES 3.0 real-time Face Swap renderer targeting Adreno 750 (OnePlus Ace 5).
 *
 * Eliminates all CPU pixel loops and full-frame Bitmap copies:
 * - Pass 1: Zero-copy CameraX OES `SurfaceTexture` rendered at native 60 FPS.
 * - Pass 2: Single-draw-call GPU Face Swap Shader (supports BOTH 2-ring feathered AI InSwapper
 *   128x128 AND 140-triangle 3D Delaunay Mesh Warp) performing:
 *     * 5-tap GPU Unsharp Mask sharpening
 *     * Perceptual skin-tone & lighting transfer (`colorMatchStrength`)
 *     * Exposure brightness (`brightnessOffset`)
 *     * Smooth feathered Face Oval blending (`maskFeather`, `blendOpacity`)
 *     * Analytical rotated-ellipse SDF cutouts for real eyes & real mouth
 *     * 50/50 split-screen comparison divider
 * - Pass 3: Optional GPU MediaPipe contour debug overlay.
 */
class GpuFaceSwapRenderer(
    private val onSurfaceTextureReady: (SurfaceTexture) -> Unit,
    private val onRequestRender: () -> Unit,
    private val onGpuMetrics: (renderFps: Float, compositeMs: Float) -> Unit
) : GLSurfaceView.Renderer {

    companion object {
        private const val TAG = "GpuFaceSwapRenderer"

        // Max vertices: 3D mesh (~180 tris * 3 = 540 verts), AI 2-ring oval (108 tris * 3 = 324 verts)
        private const val MAX_MESH_VERTICES = 1024
        private const val FLOATS_PER_VERTEX = 7 // ndcX, ndcY, faceU, faceV, normCamX, normCamY, edgeAlpha
        private const val STRIDE_BYTES = FLOATS_PER_VERTEX * 4

        private val CAMERA_VERT_SHADER = """
            #version 300 es
            layout(location = 0) in vec2 aNormPos;
            uniform vec2 uScale;
            uniform mat4 uStMatrix;
            uniform int uExtraFlipX;
            out vec2 vCamUv;
            out vec2 vScreenNorm;
            void main() {
                float ndcX = (aNormPos.x * 2.0 - 1.0) * uScale.x;
                float ndcY = (1.0 - aNormPos.y * 2.0) * uScale.y;
                gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);
                float u = (uExtraFlipX == 1) ? (1.0 - aNormPos.x) : aNormPos.x;
                float v = 1.0 - aNormPos.y;
                vCamUv = (uStMatrix * vec4(u, v, 0.0, 1.0)).xy;
                vScreenNorm = aNormPos;
            }
        """.trimIndent()

        private val CAMERA_FRAG_SHADER = """
            #version 300 es
            #extension GL_OES_EGL_image_external_essl3 : require
            precision mediump float;
            uniform samplerExternalOES uCameraTex;
            uniform int uSplitCompare;
            in vec2 vCamUv;
            in vec2 vScreenNorm;
            out vec4 fragColor;
            void main() {
                vec3 col = texture(uCameraTex, vCamUv).rgb;
                if (uSplitCompare == 1 && abs(vScreenNorm.x - 0.5) < 0.0022) {
                    col = vec3(0.0, 0.90, 1.0);
                }
                fragColor = vec4(col, 1.0);
            }
        """.trimIndent()

        private val FACE_SWAP_VERT_SHADER = """
            #version 300 es
            layout(location = 0) in vec2 aNdcPos;
            layout(location = 1) in vec2 aFaceUv;
            layout(location = 2) in vec2 aNormCam;
            layout(location = 3) in float aEdgeAlpha;

            uniform mat4 uStMatrix;
            uniform int uExtraFlipX;

            out vec2 vFaceUv;
            out vec2 vCamUv;
            out vec2 vNormCam;
            out float vEdgeAlpha;

            void main() {
                gl_Position = vec4(aNdcPos, 0.0, 1.0);
                vFaceUv = aFaceUv;
                vNormCam = aNormCam;
                vEdgeAlpha = aEdgeAlpha;
                float u = (uExtraFlipX == 1) ? (1.0 - aNormCam.x) : aNormCam.x;
                float v = 1.0 - aNormCam.y;
                vCamUv = (uStMatrix * vec4(u, v, 0.0, 1.0)).xy;
            }
        """.trimIndent()

        private val FACE_SWAP_FRAG_SHADER = """
            #version 300 es
            #extension GL_OES_EGL_image_external_essl3 : require
            precision highp float;

            uniform samplerExternalOES uCameraTex;
            uniform sampler2D uFaceTex;
            uniform vec2 uFaceTexelSize;

            uniform vec3 uSrcMean;
            uniform vec3 uSrcStd;
            uniform vec3 uDstMean;
            uniform vec3 uDstStd;

            uniform float uColorMatch;
            uniform float uBrightness;
            uniform float uBlendOpacity;
            uniform float uSharpen;
            uniform float uCamAspect;

            uniform int uKeepEyes;
            uniform int uKeepMouth;
            uniform int uSplitCompare;

            // Feature ellipses: xy = center, zw = semi-axes (aspect-corrected), rot = (cosA, sinA)
            uniform vec4 uRightEye;
            uniform vec2 uRightEyeRot;
            uniform vec4 uLeftEye;
            uniform vec2 uLeftEyeRot;
            uniform vec4 uMouth;
            uniform vec2 uMouthRot;

            in vec2 vFaceUv;
            in vec2 vCamUv;
            in vec2 vNormCam;
            in float vEdgeAlpha;

            out vec4 fragColor;

            // Smooth analytical rotated ellipse cutout factor (0 inside feature -> 1 outside)
            float featureCutout(vec2 pt, vec4 ell, vec2 rot) {
                vec2 d = vec2((pt.x - ell.x) * uCamAspect, pt.y - ell.y);
                vec2 r = vec2(
                    d.x * rot.x + d.y * rot.y,
                    -d.x * rot.y + d.y * rot.x
                );
                vec2 q = r / max(ell.zw, vec2(0.004));
                float dist = length(q);
                return smoothstep(0.68, 1.25, dist);
            }

            void main() {
                vec3 camCol = texture(uCameraTex, vCamUv).rgb;

                if (uSplitCompare == 1) {
                    if (abs(vNormCam.x - 0.5) < 0.0022) {
                        fragColor = vec4(0.0, 0.90, 1.0, 1.0);
                        return;
                    }
                    if (vNormCam.x < 0.5) {
                        fragColor = vec4(camCol, 1.0);
                        return;
                    }
                }

                // Clamp UVs slightly inside texture border to avoid edge bleeding
                vec2 uv = clamp(vFaceUv, vec2(0.008), vec2(0.992));
                vec3 swapCol = texture(uFaceTex, uv).rgb;

                // 5-tap GPU Unsharp Mask sharpening (crispens 128x128 neural skin/eyes)
                if (uSharpen > 0.01) {
                    vec2 ts = uFaceTexelSize;
                    vec3 blur = (
                        texture(uFaceTex, uv + vec2(ts.x, 0.0)).rgb +
                        texture(uFaceTex, uv - vec2(ts.x, 0.0)).rgb +
                        texture(uFaceTex, uv + vec2(0.0, ts.y)).rgb +
                        texture(uFaceTex, uv - vec2(0.0, ts.y)).rgb
                    ) * 0.25;
                    swapCol = clamp(swapCol + (swapCol - blur) * (uSharpen * 0.85), 0.0, 1.0);
                }

                // Perceptual RGB/luminance skin-tone & lighting match on GPU
                if (uColorMatch > 0.01) {
                    vec3 scale = clamp(uDstStd / max(uSrcStd, vec3(0.02)), vec3(0.72), vec3(1.38));
                    vec3 matched = clamp((swapCol - uSrcMean) * scale + uDstMean, 0.0, 1.0);
                    swapCol = mix(swapCol, matched, uColorMatch);
                }

                // Exposure / brightness adjustment
                swapCol = clamp(swapCol + vec3(uBrightness * 0.45), 0.0, 1.0);

                // Smooth non-linear feather falloff at outer face oval
                float alpha = smoothstep(0.0, 1.0, clamp(vEdgeAlpha, 0.0, 1.0));

                // Softly restore real eyes / mouth from live camera feed
                if (uKeepEyes == 1) {
                    alpha *= featureCutout(vNormCam, uRightEye, uRightEyeRot);
                    alpha *= featureCutout(vNormCam, uLeftEye, uLeftEyeRot);
                }
                if (uKeepMouth == 1) {
                    alpha *= featureCutout(vNormCam, uMouth, uMouthRot);
                }

                alpha *= uBlendOpacity;
                vec3 finalCol = mix(camCol, swapCol, alpha);
                fragColor = vec4(finalCol, 1.0);
            }
        """.trimIndent()

        private val DEBUG_VERT_SHADER = """
            #version 300 es
            layout(location = 0) in vec2 aNdcPos;
            void main() {
                gl_Position = vec4(aNdcPos, 0.0, 1.0);
                gl_PointSize = 6.0;
            }
        """.trimIndent()

        private val DEBUG_FRAG_SHADER = """
            #version 300 es
            precision mediump float;
            uniform vec4 uColor;
            out vec4 fragColor;
            void main() {
                fragColor = uColor;
            }
        """.trimIndent()
    }

    // GL handles
    private var oesTexId = 0
    private var aiSwapTexId = 0
    private var portraitTexId = 0
    private var cameraProgram = 0
    private var faceProgram = 0
    private var debugProgram = 0

    private var surfaceTexture: SurfaceTexture? = null
    private val stMatrix = FloatArray(16)
    private var hasNewCameraFrame = false

    @Volatile
    private var viewWidth = 1

    @Volatile
    private var viewHeight = 1

    @Volatile
    private var cameraPortraitWidth = 480

    @Volatile
    private var cameraPortraitHeight = 640

    @Volatile
    private var isFrontLensActive = true

    @Volatile
    private var currentConfig = SwapConfig()

    private val latestSwapFrame = AtomicReference<GpuSwapFrameData?>(null)
    private var uploadedAiVersion = -1L
    private var uploadedPortraitId: String? = null
    private var uploadedPortraitW = 1
    private var uploadedPortraitH = 1

    // Pending GPU snapshot callback
    private val pendingSnapshotCallback = AtomicReference<((Bitmap?) -> Unit)?>(null)

    // Pre-allocated native DirectBuffers (zero allocations on render loop!)
    private val cameraQuadBuffer: FloatBuffer = ByteBuffer.allocateDirect(4 * 2 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            // Triangle strip in normalized upright image space [0..1]x[0..1]
            put(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))
            rewind()
        }

    private val meshVertexArray = FloatArray(MAX_MESH_VERTICES * FLOATS_PER_VERTEX)
    private val meshVertexBuffer: FloatBuffer = ByteBuffer.allocateDirect(MAX_MESH_VERTICES * STRIDE_BYTES)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val debugLineArray = FloatArray(64 * 2)
    private val debugLineBuffer: FloatBuffer = ByteBuffer.allocateDirect(64 * 2 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val aiUploadByteBuf: ByteBuffer = ByteBuffer.allocateDirect(InSwapperEngine.RGB_BYTE_SIZE)
        .order(ByteOrder.nativeOrder())

    // FPS & GPU composite telemetry
    private var lastDrawMs = 0L
    private var emaRenderFps = 0f
    private var emaCompositeMs = 0f
    private var lastMetricsReportMs = 0L

    fun updateConfig(config: SwapConfig) {
        currentConfig = config
        onRequestRender()
    }

    fun updateCameraGeometry(portraitW: Int, portraitH: Int, isFrontLens: Boolean) {
        cameraPortraitWidth = portraitW.coerceAtLeast(1)
        cameraPortraitHeight = portraitH.coerceAtLeast(1)
        isFrontLensActive = isFrontLens
        onRequestRender()
    }

    fun submitSwapFrame(frameData: GpuSwapFrameData?) {
        latestSwapFrame.set(frameData)
        onRequestRender()
    }

    fun requestSnapshot(callback: (Bitmap?) -> Unit) {
        pendingSnapshotCallback.set(callback)
        onRequestRender()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_CULL_FACE)
        GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)

        cameraProgram = buildProgram(CAMERA_VERT_SHADER, CAMERA_FRAG_SHADER)
        faceProgram = buildProgram(FACE_SWAP_VERT_SHADER, FACE_SWAP_FRAG_SHADER)
        debugProgram = buildProgram(DEBUG_VERT_SHADER, DEBUG_FRAG_SHADER)

        oesTexId = createExternalOesTexture()
        aiSwapTexId = createRgb2DTexture()
        portraitTexId = createRgb2DTexture()

        // Initialize 128x128 AI texture storage once
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, aiSwapTexId)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGB,
            InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE,
            0, GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, null
        )
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, 0)

        uploadedAiVersion = -1L
        uploadedPortraitId = null

        val st = SurfaceTexture(oesTexId).apply {
            setOnFrameAvailableListener {
                synchronized(this@GpuFaceSwapRenderer) {
                    hasNewCameraFrame = true
                }
                onRequestRender()
            }
        }
        surfaceTexture = st
        onSurfaceTextureReady(st)
        Log.i(TAG, "OpenGL ES 3.0 GPU FaceSwap Renderer created successfully")
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewWidth = width.coerceAtLeast(1)
        viewHeight = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewWidth, viewHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        val drawStartNs = SystemClock.elapsedRealtimeNanos()
        val st = surfaceTexture ?: return

        synchronized(this) {
            if (hasNewCameraFrame) {
                st.updateTexImage()
                st.getTransformMatrix(stMatrix)
                hasNewCameraFrame = false
            }
        }

        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

        val cfg = currentConfig
        val camAspect = cameraPortraitWidth.toFloat() / cameraPortraitHeight.toFloat()
        val viewAspect = viewWidth.toFloat() / viewHeight.toFloat()

        // Aspect-fill (center crop) scales applied identically to BOTH camera quad AND face mesh
        val scaleX = if (camAspect > viewAspect) camAspect / viewAspect else 1f
        val scaleY = if (camAspect > viewAspect) 1f else viewAspect / camAspect

        // Universal determinant check: det2x2(stMatrix) > 0 iff HAL already mirrored front camera
        val stAlreadyMirrored = (stMatrix[0] * stMatrix[5] - stMatrix[1] * stMatrix[4]) > 0f
        val desiredMirror = isFrontLensActive && cfg.mirrorFrontCamera
        val extraFlipX = if (desiredMirror != stAlreadyMirrored) 1 else 0

        // ---- PASS 1: 60 FPS Zero-Copy OES Camera Background ----
        drawCameraBackground(scaleX, scaleY, extraFlipX, cfg.splitComparison)

        // ---- PASS 2: Single-Draw-Call GPU Face Swap Shader ----
        val compositeStartNs = SystemClock.elapsedRealtimeNanos()
        val frame = latestSwapFrame.get()
        val nowMs = SystemClock.uptimeMillis()

        // Hide stale face overlay if no face has been detected for > 350ms
        if (frame != null && frame.faceDetected && (nowMs - frame.timestampMs) < 350L) {
            if (cfg.swapEnabled) {
                drawFaceSwapOverlay(frame, cfg, scaleX, scaleY, camAspect, extraFlipX)
            }
            if (cfg.showLandmarksOverlay) {
                drawDebugContours(frame.landmarks, scaleX, scaleY)
            }
        }
        val compositeMs = (SystemClock.elapsedRealtimeNanos() - compositeStartNs) / 1_000_000f

        // ---- Optional GPU Framebuffer Snapshot ----
        val snapCallback = pendingSnapshotCallback.getAndSet(null)
        if (snapCallback != null) {
            snapCallback(captureFramebufferBitmap())
        }

        // ---- Smooth GPU Telemetry ----
        val deltaMs = (nowMs - lastDrawMs).coerceAtLeast(1L)
        val instFps = if (lastDrawMs == 0L) 60f else (1000f / deltaMs).coerceIn(0f, 120f)
        lastDrawMs = nowMs
        emaRenderFps = if (emaRenderFps == 0f) instFps else emaRenderFps * 0.85f + instFps * 0.15f
        emaCompositeMs = emaCompositeMs * 0.8f + compositeMs * 0.2f

        if (nowMs - lastMetricsReportMs >= 200L) {
            lastMetricsReportMs = nowMs
            onGpuMetrics(emaRenderFps, emaCompositeMs)
        }
    }

    private fun drawCameraBackground(
        scaleX: Float,
        scaleY: Float,
        extraFlipX: Int,
        splitCompare: Boolean
    ) {
        GLES30.glUseProgram(cameraProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)

        GLES30.glUniform1i(GLES30.glGetUniformLocation(cameraProgram, "uCameraTex"), 0)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(cameraProgram, "uScale"), scaleX, scaleY)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(cameraProgram, "uStMatrix"), 1, false, stMatrix, 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(cameraProgram, "uExtraFlipX"), extraFlipX)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(cameraProgram, "uSplitCompare"), if (splitCompare) 1 else 0)

        GLES30.glEnableVertexAttribArray(0)
        cameraQuadBuffer.rewind()
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, cameraQuadBuffer)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(0)
    }

    private fun drawFaceSwapOverlay(
        frame: GpuSwapFrameData,
        cfg: SwapConfig,
        scaleX: Float,
        scaleY: Float,
        camAspect: Float,
        extraFlipX: Int
    ) {
        val activeTexId: Int
        val texW: Int
        val texH: Int
        val vertexCount: Int

        if (frame.useAiSwapTexture && frame.swap128Rgb != null && frame.affineTo128Uv != null) {
            // Upload 49 KB 128x128 swapped face only when a new AI inference completed
            if (frame.swap128Version != uploadedAiVersion) {
                aiUploadByteBuf.rewind()
                aiUploadByteBuf.put(frame.swap128Rgb, 0, InSwapperEngine.RGB_BYTE_SIZE)
                aiUploadByteBuf.rewind()
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, aiSwapTexId)
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
                GLES30.glTexSubImage2D(
                    GLES30.GL_TEXTURE_2D, 0, 0, 0,
                    InSwapperEngine.INPUT_SIZE, InSwapperEngine.INPUT_SIZE,
                    GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, aiUploadByteBuf
                )
                uploadedAiVersion = frame.swap128Version
            }

            activeTexId = aiSwapTexId
            texW = InSwapperEngine.INPUT_SIZE
            texH = InSwapperEngine.INPUT_SIZE
            vertexCount = buildTwoRingOvalMesh(
                landmarks = frame.landmarks,
                affineTo128Uv = frame.affineTo128Uv,
                feather = cfg.maskFeather,
                scaleX = scaleX,
                scaleY = scaleY
            )
        } else if (frame.portraitRgbBytes != null && frame.portraitLandmarks != null && frame.delaunayTriangles != null) {
            // Upload target portrait ONCE when switching target face (0ms on subsequent frames!)
            if (frame.portraitId != uploadedPortraitId) {
                val pBuf = ByteBuffer.allocateDirect(frame.portraitRgbBytes.size)
                    .order(ByteOrder.nativeOrder())
                pBuf.put(frame.portraitRgbBytes)
                pBuf.rewind()
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, portraitTexId)
                GLES30.glPixelStorei(GLES30.GL_UNPACK_ALIGNMENT, 1)
                GLES30.glTexImage2D(
                    GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGB,
                    frame.portraitWidth, frame.portraitHeight,
                    0, GLES30.GL_RGB, GLES30.GL_UNSIGNED_BYTE, pBuf
                )
                uploadedPortraitId = frame.portraitId
                uploadedPortraitW = frame.portraitWidth
                uploadedPortraitH = frame.portraitHeight
            }

            activeTexId = portraitTexId
            texW = uploadedPortraitW
            texH = uploadedPortraitH
            vertexCount = buildDelaunay3DMesh(
                liveLandmarks = frame.landmarks,
                portraitLandmarks = frame.portraitLandmarks,
                triangles = frame.delaunayTriangles,
                feather = cfg.maskFeather,
                scaleX = scaleX,
                scaleY = scaleY
            )
        } else {
            return
        }

        if (vertexCount <= 0) return

        GLES30.glUseProgram(faceProgram)

        // Bind Camera OES texture (unit 0) + Swapped/Portrait Face texture (unit 1)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uCameraTex"), 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, activeTexId)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uFaceTex"), 1)

        GLES30.glUniform2f(GLES30.glGetUniformLocation(faceProgram, "uFaceTexelSize"), 1f / texW, 1f / texH)
        GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(faceProgram, "uStMatrix"), 1, false, stMatrix, 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uExtraFlipX"), extraFlipX)

        GLES30.glUniform3fv(GLES30.glGetUniformLocation(faceProgram, "uSrcMean"), 1, frame.srcMeanRgb, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(faceProgram, "uSrcStd"), 1, frame.srcStdRgb, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(faceProgram, "uDstMean"), 1, frame.dstMeanRgb, 0)
        GLES30.glUniform3fv(GLES30.glGetUniformLocation(faceProgram, "uDstStd"), 1, frame.dstStdRgb, 0)

        GLES30.glUniform1f(GLES30.glGetUniformLocation(faceProgram, "uColorMatch"), cfg.colorMatchStrength)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(faceProgram, "uBrightness"), cfg.brightnessOffset)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(faceProgram, "uBlendOpacity"), cfg.blendOpacity)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(faceProgram, "uSharpen"), cfg.sharpenStrength)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(faceProgram, "uCamAspect"), camAspect)

        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uKeepEyes"), if (cfg.keepRealEyes) 1 else 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uKeepMouth"), if (cfg.keepRealMouth) 1 else 0)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(faceProgram, "uSplitCompare"), if (cfg.splitComparison) 1 else 0)

        val re = frame.rightEyeEllipse
        val le = frame.leftEyeEllipse
        val mo = frame.mouthEllipse
        GLES30.glUniform4f(GLES30.glGetUniformLocation(faceProgram, "uRightEye"), re[0], re[1], re[2], re[3])
        GLES30.glUniform2f(GLES30.glGetUniformLocation(faceProgram, "uRightEyeRot"), re[4], re[5])
        GLES30.glUniform4f(GLES30.glGetUniformLocation(faceProgram, "uLeftEye"), le[0], le[1], le[2], le[3])
        GLES30.glUniform2f(GLES30.glGetUniformLocation(faceProgram, "uLeftEyeRot"), le[4], le[5])
        GLES30.glUniform4f(GLES30.glGetUniformLocation(faceProgram, "uMouth"), mo[0], mo[1], mo[2], mo[3])
        GLES30.glUniform2f(GLES30.glGetUniformLocation(faceProgram, "uMouthRot"), mo[4], mo[5])

        // Upload vertex buffer and draw all triangles in ONE single GPU call!
        meshVertexBuffer.rewind()
        meshVertexBuffer.put(meshVertexArray, 0, vertexCount * FLOATS_PER_VERTEX)

        meshVertexBuffer.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, STRIDE_BYTES, meshVertexBuffer)

        meshVertexBuffer.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, STRIDE_BYTES, meshVertexBuffer)

        meshVertexBuffer.position(4)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, STRIDE_BYTES, meshVertexBuffer)

        meshVertexBuffer.position(6)
        GLES30.glEnableVertexAttribArray(3)
        GLES30.glVertexAttribPointer(3, 1, GLES30.GL_FLOAT, false, STRIDE_BYTES, meshVertexBuffer)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, vertexCount)

        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
        GLES30.glDisableVertexAttribArray(3)
    }

    /**
     * Builds a smooth 2-ring anatomical face oval mesh (center + inner opaque ring + outer 0-alpha ring)
     * directly from MediaPipe's 36 FACE_OVAL landmarks (108 triangles = 324 vertices).
     */
    private fun buildTwoRingOvalMesh(
        landmarks: FloatArray,
        affineTo128Uv: FloatArray,
        feather: Float,
        scaleX: Float,
        scaleY: Float
    ): Int {
        val oval = FaceAlignment.FACE_OVAL_INDICES
        val n = oval.size
        var cx = 0f
        var cy = 0f
        for (idx in oval) {
            cx += landmarks[idx * 2]
            cy += landmarks[idx * 2 + 1]
        }
        cx /= n
        cy /= n

        val shrink = (0.06f + feather.coerceIn(0.05f, 1f) * 0.28f)
        val innerKeep = 1f - shrink
        // Slightly inset outer oval (3%) to hug skin cleanly without overlapping hair/ears
        val outerScale = 0.97f

        var outIdx = 0

        fun emitVertex(nx: Float, ny: Float, edgeAlpha: Float) {
            val ndcX = (nx * 2f - 1f) * scaleX
            val ndcY = (1f - ny * 2f) * scaleY
            val u = affineTo128Uv[0] * nx + affineTo128Uv[1] * ny + affineTo128Uv[2]
            val v = affineTo128Uv[3] * nx + affineTo128Uv[4] * ny + affineTo128Uv[5]
            meshVertexArray[outIdx++] = ndcX
            meshVertexArray[outIdx++] = ndcY
            meshVertexArray[outIdx++] = u
            meshVertexArray[outIdx++] = v
            meshVertexArray[outIdx++] = nx
            meshVertexArray[outIdx++] = ny
            meshVertexArray[outIdx++] = edgeAlpha
        }

        for (i in 0 until n) {
            val iNext = (i + 1) % n
            val idx0 = oval[i]
            val idx1 = oval[iNext]

            val ox0 = cx + (landmarks[idx0 * 2] - cx) * outerScale
            val oy0 = cy + (landmarks[idx0 * 2 + 1] - cy) * outerScale
            val ox1 = cx + (landmarks[idx1 * 2] - cx) * outerScale
            val oy1 = cy + (landmarks[idx1 * 2 + 1] - cy) * outerScale

            val ix0 = cx + (ox0 - cx) * innerKeep
            val iy0 = cy + (oy0 - cy) * innerKeep
            val ix1 = cx + (ox1 - cx) * innerKeep
            val iy1 = cy + (oy1 - cy) * innerKeep

            // 1. Center -> Inner ring (full interior alpha = 1.0)
            emitVertex(cx, cy, 1f)
            emitVertex(ix0, iy0, 1f)
            emitVertex(ix1, iy1, 1f)

            // 2. Inner ring -> Outer oval quad split into 2 feathered triangles (1.0 -> 0.0)
            emitVertex(ix0, iy0, 1f)
            emitVertex(ox0, oy0, 0f)
            emitVertex(ox1, oy1, 0f)

            emitVertex(ix0, iy0, 1f)
            emitVertex(ox1, oy1, 0f)
            emitVertex(ix1, iy1, 1f)
        }

        return outIdx / FLOATS_PER_VERTEX
    }

    /**
     * Builds the ~140-triangle 3D expression warp mesh directly on GPU from precomputed Delaunay
     * indices, mapping target portrait texture smoothly onto the live 478-point face shape!
     */
    private fun buildDelaunay3DMesh(
        liveLandmarks: FloatArray,
        portraitLandmarks: FloatArray,
        triangles: IntArray,
        feather: Float,
        scaleX: Float,
        scaleY: Float
    ): Int {
        val subset = FaceAlignment.MESH_SUBSET_INDICES
        val isBoundary = FaceAlignment.MESH_SUBSET_IS_BOUNDARY
        var outIdx = 0
        val maxVerts = MAX_MESH_VERTICES - 3
        val interiorAlpha = (1.35f - feather * 0.35f).coerceIn(0.85f, 1.35f)

        var t = 0
        while (t + 2 < triangles.size && (outIdx / FLOATS_PER_VERTEX) < maxVerts) {
            for (k in 0..2) {
                val subsetIdx = triangles[t + k]
                val lmIdx = subset[subsetIdx]
                val nx = liveLandmarks[lmIdx * 2]
                val ny = liveLandmarks[lmIdx * 2 + 1]
                val ndcX = (nx * 2f - 1f) * scaleX
                val ndcY = (1f - ny * 2f) * scaleY
                val srcU = portraitLandmarks[lmIdx * 2]
                val srcV = portraitLandmarks[lmIdx * 2 + 1]
                val alpha = if (isBoundary[subsetIdx]) 0f else interiorAlpha

                meshVertexArray[outIdx++] = ndcX
                meshVertexArray[outIdx++] = ndcY
                meshVertexArray[outIdx++] = srcU
                meshVertexArray[outIdx++] = srcV
                meshVertexArray[outIdx++] = nx
                meshVertexArray[outIdx++] = ny
                meshVertexArray[outIdx++] = alpha
            }
            t += 3
        }
        return outIdx / FLOATS_PER_VERTEX
    }

    private fun drawDebugContours(landmarks: FloatArray, scaleX: Float, scaleY: Float) {
        GLES30.glUseProgram(debugProgram)
        val colorLoc = GLES30.glGetUniformLocation(debugProgram, "uColor")
        GLES30.glLineWidth(2.5f)

        drawDebugLoop(landmarks, FaceAlignment.FACE_OVAL_INDICES, scaleX, scaleY, colorLoc, 0f, 0.9f, 1f)
        drawDebugLoop(landmarks, FaceAlignment.RIGHT_EYE_CONTOUR, scaleX, scaleY, colorLoc, 1f, 0.7f, 0f)
        drawDebugLoop(landmarks, FaceAlignment.LEFT_EYE_CONTOUR, scaleX, scaleY, colorLoc, 1f, 0.7f, 0f)
        drawDebugLoop(landmarks, FaceAlignment.MOUTH_OUTER_CONTOUR, scaleX, scaleY, colorLoc, 1f, 0.38f, 0.55f)
    }

    private fun drawDebugLoop(
        landmarks: FloatArray,
        indices: IntArray,
        scaleX: Float,
        scaleY: Float,
        colorLoc: Int,
        r: Float, g: Float, b: Float
    ) {
        val count = indices.size.coerceAtMost(64)
        for (i in 0 until count) {
            val idx = indices[i]
            debugLineArray[i * 2] = (landmarks[idx * 2] * 2f - 1f) * scaleX
            debugLineArray[i * 2 + 1] = (1f - landmarks[idx * 2 + 1] * 2f) * scaleY
        }
        debugLineBuffer.rewind()
        debugLineBuffer.put(debugLineArray, 0, count * 2)
        debugLineBuffer.rewind()

        GLES30.glUniform4f(colorLoc, r, g, b, 0.9f)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, debugLineBuffer)
        GLES30.glDrawArrays(GLES30.GL_LINE_LOOP, 0, count)
        GLES30.glDisableVertexAttribArray(0)
    }

    /** Captures exact GPU-rendered frame via `glReadPixels` (flips OpenGL bottom-up rows to top-down Bitmap). */
    private fun captureFramebufferBitmap(): Bitmap? {
        val w = viewWidth
        val h = viewHeight
        if (w <= 1 || h <= 1) return null
        return try {
            val buf = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.LITTLE_ENDIAN)
            GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, buf)
            val raw = ByteArray(w * h * 4)
            buf.rewind()
            buf.get(raw)

            val flipped = ByteArray(w * h * 4)
            val rowBytes = w * 4
            for (y in 0 until h) {
                System.arraycopy(raw, (h - 1 - y) * rowBytes, flipped, y * rowBytes, rowBytes)
            }
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bmp.copyPixelsFromBuffer(ByteBuffer.wrap(flipped))
            bmp
        } catch (t: Throwable) {
            Log.e(TAG, "GPU snapshot capture failed", t)
            null
        }
    }

    fun release() {
        runCatching { surfaceTexture?.release() }
        surfaceTexture = null
    }

    private fun createExternalOesTexture(): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, ids[0])
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        return ids[0]
    }

    private fun createRgb2DTexture(): Int {
        val ids = IntArray(1)
        GLES30.glGenTextures(1, ids, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, ids[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        return ids[0]
    }

    private fun buildProgram(vertSrc: String, fragSrc: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertSrc)
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragSrc)
        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vs)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)

        val linkStatus = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, linkStatus, 0)
        if (linkStatus[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(prog)
            GLES30.glDeleteProgram(prog)
            throw RuntimeException("OpenGL Program link failed: $log")
        }
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        return prog
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, source)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            GLES30.glDeleteShader(shader)
            throw RuntimeException("OpenGL Shader compile failed: $log")
        }
        return shader
    }
}
