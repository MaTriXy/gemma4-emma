// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "EmmaMLX",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "EmmaMLX", targets: ["EmmaMLX"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.21.0"),
    ],
    targets: [
        .target(
            name: "EmmaMLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "EmmaMLXTests",
            dependencies: [
                "EmmaMLX",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
    ]
)
