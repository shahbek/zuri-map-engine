// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ZuriMapEngine",
    platforms: [
        .iOS(.v18)
    ],
    products: [
        .library(
            name: "ZuriMapEngine",
            targets: ["ZuriMapEngine"]
        )
    ],
    targets: [
        .target(
            name: "ZuriMapEngine",
            path: "ios/Sources/ZuriMapEngine"
        )
    ]
)
