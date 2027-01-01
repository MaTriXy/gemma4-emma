import Foundation
import MLX

/// Mirrors ``lastkv_config.json`` exported by ``gemma4_emma.export.export_edge_bundle``.
public struct EmmaTurboQuantConfig: Codable, Sendable {
    public let enabled: Bool
    public let k_bits: Int
    public let v_bits: Int
    public let use_hadamard: Bool
}

public struct EmmaLastKVConfig: Codable, Sendable {
    public let donor_layer: Int
    public let global_layers: [Int]
    public let sliding_layers: [Int]
    public let consumer_global_layers: [Int]
    public let num_q_heads: Int
    public let num_kv_heads: Int
    public let head_dim: Int
    public let chunk_size: Int
    public let sink_tokens: Int
    public let cross_head: Bool
    public let turboquant: EmmaTurboQuantConfig

    public static func load(from bundleDir: URL) throws -> EmmaLastKVConfig {
        let data = try Data(contentsOf: bundleDir.appendingPathComponent("lastkv_config.json"))
        return try JSONDecoder().decode(EmmaLastKVConfig.self, from: data)
    }
}

/// Loads ``lastkv_config.json`` and ``lastkv_alphas.safetensors`` into native Metal MLX adapters.
public func loadEmmaAdapters(from bundleDir: URL) throws -> (EmmaLastKVConfig, [Int: EmmaDualSubspaceAdapter]) {
    let cfg = try EmmaLastKVConfig.load(from: bundleDir)
    let weights = try MLX.loadArrays(url: bundleDir.appendingPathComponent("lastkv_alphas.safetensors"))
    var adapters: [Int: EmmaDualSubspaceAdapter] = [:]
    for layerIdx in cfg.consumer_global_layers {
        guard let mk = weights["layer_\(layerIdx).m_k"],
              let mv = weights["layer_\(layerIdx).m_v"] else {
            throw NSError(
                domain: "EmmaMLX",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing m_k/m_v for layer \(layerIdx) in lastkv_alphas.safetensors"]
            )
        }
        adapters[layerIdx] = EmmaDualSubspaceAdapter(
            mK: mk,
            mV: mv,
            numQHeads: cfg.num_q_heads,
            numKVHeads: cfg.num_kv_heads,
            headDim: cfg.head_dim,
            crossHead: cfg.cross_head
        )
    }
    return (cfg, adapters)
}
