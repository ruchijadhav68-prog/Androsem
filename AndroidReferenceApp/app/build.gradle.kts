plugins { id("com.android.application"); id("org.jetbrains.kotlin.android") }

android { namespace = "org.androsem.reference"; compileSdk = 35
    defaultConfig { applicationId = "org.androsem.reference"; minSdk = 26; targetSdk = 35; versionCode = 1; versionName = "1.0" }
}

dependencies { implementation("androidx.core:core-ktx:1.13.1"); implementation("androidx.appcompat:appcompat:1.7.0"); implementation("com.google.android.material:material:1.12.0") }
