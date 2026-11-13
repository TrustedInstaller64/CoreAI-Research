// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "coreai-cli",
    platforms: [.macOS("27.0")],
    products: [
        .executable(name: "coreai", targets: ["coreai"])
    ],
    dependencies: [
        .package(path: "../swift-deps/swift-transformers")
    ],
    targets: [
        .executableTarget(
            name: "coreai",
            dependencies: [
                .product(name: "Tokenizers", package: "swift-transformers")
            ],
            path: "Sources/coreai",
            swiftSettings: [
                .enableUpcomingFeature("MemberImportVisibility")
            ]
        ),
        .testTarget(
            name: "coreaiTests",
            dependencies: ["coreai"],
            path: "Tests/coreaiTests",
            resources: [
                .copy("Fixtures")
            ]
        )
    ]
)
