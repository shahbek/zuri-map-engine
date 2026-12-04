# Zuri Map Engine

Shared 3D map engine monorepo serving both **iOS (Swift Package Manager)** and **Android (Gradle / JitPack)**.

## Structure
- `Package.swift` + `ios/Sources/ZuriMapEngine/` — Swift Package (`ZuriMapEngine`)
- `settings.gradle.kts` + `android/` — Android Kotlin library (`app.zuri.map`)

## iOS (Swift Package)
Add `https://github.com/shahbek/zuri-map-engine.git` (product `ZuriMapEngine`).

## Android (Gradle via JitPack)
Add `maven("https://jitpack.io")` and `implementation("com.github.shahbek:zuri-map-engine:<tag>")`.
