package com.liveswap.ai

import android.app.Application
import android.util.Log
import org.opencv.android.OpenCVLoader

class LiveSwapApp : Application() {

    companion object {
        private const val TAG = "LiveSwapApp"

        @Volatile
        var isOpenCvLoaded: Boolean = false
            private set
    }

    override fun onCreate() {
        super.onCreate()
        isOpenCvLoaded = OpenCVLoader.initLocal()
        if (isOpenCvLoaded) {
            Log.i(TAG, "OpenCV native runtime initialized via OpenCVLoader.initLocal()")
        } else {
            Log.e(TAG, "Failed to initialize OpenCV native runtime!")
        }
    }
}
