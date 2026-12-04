# Zuri Map Engine

Shared 3D stylized city map engine monorepo serving both **iOS (Swift Package Manager)** and **Android (Gradle / JitPack)**, paired with Zuri's hosted Dar es Salaam map-data packs.

## Repository Structure

- `Package.swift` + `ios/Sources/ZuriMapEngine/` — Swift Package (`ZuriMapEngine`, iOS 18+, Swift 6, 52 modules covering Metal city/globe/tile renderers, lighting moods, shadows, ray tracing, water & post shaders, recipe ground/tiles, road snapping, and `ZuriMapDataClient`)
- `settings.gradle.kts` + `android/src/main/kotlin/app/zuri/map/` — Android Kotlin library (`app.zuri.map`, including `ZuriMapDataClient`)

## iOS Integration (Swift Package Manager)

Add `https://github.com/shahbek/zuri-map-engine.git` (product `ZuriMapEngine`).

Wire app-specific hooks once at launch:

```swift
import ZuriMapEngine

ZuriMapEngineHooks.landmarkOutlinesProvider = {
    // Return bespoke landmark footprints to exclude from procedural recipe buildings.
    []
}

ZuriRenderSettings.onMutedLightingChanged = { muted in
    // Optional callback when the user toggles muted lighting.
}
```

Download or sync shared Dar es Salaam map-data packs with SHA-256 verification:

```swift
let packs = try await ZuriMapDataClient.shared.listPacks()
let cityDir = try await ZuriMapDataClient.shared.syncPack(region: ZuriMapDataClient.PackRegion.darCity)
let globeDir = try await ZuriMapDataClient.shared.syncPack(region: ZuriMapDataClient.PackRegion.darGlobe)
let terrainDir = try await ZuriMapDataClient.shared.syncPack(region: ZuriMapDataClient.PackRegion.darTerrain)
```

## Android Integration (Gradle via JitPack)

```kotlin
repositories {
    maven("https://jitpack.io")
}

dependencies {
    implementation("com.github.shahbek:zuri-map-engine:main-SNAPSHOT")
}
```

Sync shared packs on Android:

```kotlin
import app.zuri.map.ZuriMapDataClient

val client = ZuriMapDataClient()
val packs = client.listPacks()
val cityDir = client.syncPack(ZuriMapDataClient.PACK_DAR_CITY, context.filesDir)
```

## Shared Hosted Map-Data Packs

Live endpoint: `https://passenger-app-full-build-specification-p-backend.rork.app`

- Discovery: `GET /map-data/packs`
- Pack catalog: `GET /scenery/catalog?region=<region>`
- Immutable content-addressed files: `GET /scenery/file?region=<region>&d=<dir>&f=<file>&s=<sha256>`

Published Dar es Salaam pack regions:
- `dar-city` — city overview geometry (`dar_city.zcd2`) and height map (`dar_heights.zhm`)
- `dar-globe` — globe textures, coast/glow fields, and metadata
- `dar-terrain` — elevation model (`dar_dem.zr16`)
- `dar-skill-tiles` — skill tile library and manifest
- `dar-landmarks` — bespoke landmark shells + Dar landmarks/bridges/places/skyline metadata
- `dar-recipes` — procedural recipe tiles (`z16_*.zrt`)
