package com.liveswap.ai.ui.components

import android.graphics.SurfaceTexture
import android.opengl.GLSurfaceView
import android.os.Handler
import android.os.Looper
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.liveswap.ai.gpu.GpuFaceSwapRenderer

/**
 * Full-bleed hardware OpenGL ES 3.0 GLSurfaceView hosting [GpuFaceSwapRenderer]
 * for zero-copy 60 FPS camera preview and < 1 ms GPU shader face-swap compositing.
 */
@Composable
fun LiveCameraGlView(
    onRendererReady: (GpuFaceSwapRenderer) -> Unit,
    onSurfaceTextureReady: (SurfaceTexture) -> Unit,
    onGpuMetrics: (renderFps: Float, compositeMs: Float) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    val glHolder = remember {
        var viewRef: GLSurfaceView? = null
        val renderer = GpuFaceSwapRenderer(
            onSurfaceTextureReady = { st ->
                mainHandler.post { onSurfaceTextureReady(st) }
            },
            onRequestRender = {
                viewRef?.requestRender()
            },
            onGpuMetrics = { fps, compMs ->
                mainHandler.post { onGpuMetrics(fps, compMs) }
            }
        )
        val glView = GLSurfaceView(context).apply {
            setEGLContextClientVersion(3)
            preserveEGLContextOnPause = true
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        }
        viewRef = glView
        onRendererReady(renderer)
        Pair(glView, renderer)
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glHolder.first.onResume()
                Lifecycle.Event.ON_PAUSE -> glHolder.first.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            glHolder.first.onPause()
            glHolder.second.release()
        }
    }

    AndroidView(
        factory = { glHolder.first },
        modifier = modifier.fillMaxSize()
    )
}
