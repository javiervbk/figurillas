plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "mx.ipn.escom.benchfig"
    compileSdk = 34

    defaultConfig {
        applicationId = "mx.ipn.escom.benchfig"
        minSdk = 26          // NNAPI needs 27 and the thermal status 29; both are checked at run time
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

dependencies {
    // Same version of ONNX Runtime as the desktop reference (e6_prepare_tablet.py), so that the
    // device/desktop ratio does not absorb differences between versions.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.24.3")
}
