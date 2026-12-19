plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.liveswap.ai"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.liveswap.ai"
        minSdk = 28
        targetSdk = 35
        versionCode = 2
        versionName = "2.0.0-gpu"

        // Target 64-bit Snapdragon ARM64 (OnePlus Ace 5 / Snapdragon 8 Gen 3)
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
        jniLibs {
            // REQUIRED for Qualcomm QNN (libQnnGpu.so / libQnnHtp.so) dlopen() on Android
            useLegacyPackaging = true
            pickFirsts += listOf(
                "lib/arm64-v8a/libQnnHtp.so",
                "lib/arm64-v8a/libQnnGpu.so",
                "lib/arm64-v8a/libQnnSystem.so",
                "lib/arm64-v8a/libQnnCpu.so"
            )
        }
    }

    androidResources {
        noCompress += listOf("task", "tflite", "onnx", "bin")
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.exifinterface)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.ui)
    implementation(libs.androidx.ui.graphics)
    implementation(libs.androidx.ui.tooling.preview)
    implementation(libs.androidx.material3)
    implementation(libs.androidx.material.icons.extended)

    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)

    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.okhttp)
    implementation(libs.coil.compose)

    // Full GPU/NPU on-device AI stack: MediaPipe GPU + ONNX Runtime Qualcomm QNN + OpenCV
    implementation(libs.mediapipe.tasks.vision)
    implementation(libs.onnxruntime.android.qnn)
    implementation(libs.opencv.android)
}
