// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MLLMKit",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(
            name: "MLLMKit",
            targets: ["MLLMKit"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "MLLMFFI",
            path: "MLLMFFI.xcframework"
        ),
        .target(
            name: "MLLMKit",
            dependencies: ["MLLMFFI"],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Foundation"),
                .linkedLibrary("iconv"),
            ]
        ),
        .executableTarget(
            name: "MLLMQuickStart",
            dependencies: ["MLLMKit"],
            path: "Examples/QuickStart"
        ),
    ]
)
