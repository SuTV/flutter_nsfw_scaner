// swift-tools-version: 5.9
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "nsfw_detect",
    platforms: [
        .iOS("16.0")
    ],
    products: [
        .library(name: "nsfw-detect", targets: ["nsfw_detect"])
    ],
    dependencies: [
        .package(name: "FlutterFramework", path: "../FlutterFramework")
    ],
    targets: [
        .target(
            name: "nsfw_detect",
            dependencies: [
                .product(name: "FlutterFramework", package: "FlutterFramework")
            ],
            resources: [],
            linkerSettings: [
                .linkedLibrary("sqlite3"),
                .linkedFramework("Photos"),
                .linkedFramework("Vision"),
                .linkedFramework("CoreML"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreVideo")
            ]
        )
    ]
)
