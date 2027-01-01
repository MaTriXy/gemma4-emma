import Foundation
import MLX
import XCTest
@testable import EmmaMLX

final class EmmaMLXTests: XCTestCase {

    // MARK: - FWHT Orthonormality

    func testFWHTInvolutionPowerOfTwo() {
        MLXRandom.seed(42)
        let x = MLXRandom.normal([2, 4, 16, 512]).asType(.float32)
        let y = emmaFWHTLastDim(emmaFWHTLastDim(x))
        eval(x, y)

        let maxDiff = max(abs(x - y)).item(Float.self)
        XCTAssertLessThan(maxDiff, 1e-4, "FWHT(FWHT(x)) should recover x (maxDiff=\(maxDiff))")

        // Verify orthonormality: inner products are preserved
        let a = MLXRandom.normal([1, 2, 8, 512]).asType(.float32)
        let b = MLXRandom.normal([1, 2, 8, 512]).asType(.float32)
        let dotOrig = sum(a * b, axis: -1)
        let dotRot = sum(emmaFWHTLastDim(a) * emmaFWHTLastDim(b), axis: -1)
        eval(dotOrig, dotRot)

        let dotDiff = max(abs(dotOrig - dotRot)).item(Float.self)
        XCTAssertLessThan(dotDiff, 1e-3, "FWHT should preserve inner products (dotDiff=\(dotDiff))")
    }

    func testFWHTNonPowerOfTwoPadding() {
        MLXRandom.seed(7)
        let x = MLXRandom.normal([1, 2, 5, 192]).asType(.float32)
        let hx = emmaFWHTLastDim(x)
        eval(hx)
        XCTAssertEqual(hx.shape, x.shape)
    }

    // MARK: - 2-Way Online-Softmax LSE Merge

    func testMergeLSE2WayMatchesFullAttention() {
        MLXRandom.seed(123)
        let b = 1, h = 4, sq = 3, sk1 = 7, sk2 = 5, d = 64
        let scale = Float(1.0 / sqrt(Double(d)))

        let q = MLXRandom.normal([b, h, sq, d]).asType(.float32)
        let k1 = MLXRandom.normal([b, h, sk1, d]).asType(.float32)
        let v1 = MLXRandom.normal([b, h, sk1, d]).asType(.float32)
        let k2 = MLXRandom.normal([b, h, sk2, d]).asType(.float32)
        let v2 = MLXRandom.normal([b, h, sk2, d]).asType(.float32)

        func denseAttn(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
            let scores = matmul(q, k.transposed(0, 1, 3, 2)) * scale
            let lse = logSumExp(scores, axis: -1)
            let probs = exp(scores - expandedDimensions(lse, axis: -1))
            return (matmul(probs, v), lse)
        }

        let (o1, lse1) = denseAttn(q, k1, v1)
        let (o2, lse2) = denseAttn(q, k2, v2)
        let (oMerged, lseMerged) = emmaMergeLSE2Way(o1: o1, lse1: lse1, o2: o2, lse2: lse2)

        let kAll = concatenated([k1, k2], axis: 2)
        let vAll = concatenated([v1, v2], axis: 2)
        let (oRef, lseRef) = denseAttn(q, kAll, vAll)

        eval(oMerged, lseMerged, oRef, lseRef)

        let oDiff = max(abs(oMerged - oRef)).item(Float.self)
        let lseDiff = max(abs(lseMerged - lseRef)).item(Float.self)
        XCTAssertLessThan(oDiff, 1e-4, "Merged attention output mismatch: \(oDiff)")
        XCTAssertLessThan(lseDiff, 1e-4, "Merged LSE mismatch: \(lseDiff)")
    }

    func testMergeLSE2WayHandlesNegInfBranch() {
        let o1 = MLXArray.ones([1, 2, 3, 8], type: Float.self) * 2.5
        let lse1 = MLXArray.ones([1, 2, 3], type: Float.self) * 1.2
        let o2 = MLXArray.ones([1, 2, 3, 8], type: Float.self) * 99.0
        let lse2 = broadcast(MLXArray(-Float.infinity), to: [1, 2, 3])

        let (oMerged, lseMerged) = emmaMergeLSE2Way(o1: o1, lse1: lse1, o2: o2, lse2: lse2)
        eval(oMerged, lseMerged)

        let oDiff = max(abs(oMerged - o1)).item(Float.self)
        let lseDiff = max(abs(lseMerged - lse1)).item(Float.self)
        XCTAssertLessThan(oDiff, 1e-5)
        XCTAssertLessThan(lseDiff, 1e-5)
    }

    // MARK: - EmmaDualSubspaceAdapter + EmmaPackedDonorCache on Metal GPU

    func testDualSubspaceAdapterAndPackedDonorCache() {
        MLXRandom.seed(99)
        let b = 1, numQHeads = 8, numKVHeads = 1, d = 512, seqLen = 32
        let scale = Float(1.0 / sqrt(Double(d)))

        // Identity adapters verify shape & exact passthrough
        let eye = MLXArray.eye(d).asType(.float32).reshaped([1, d, d])
        let adapter = EmmaDualSubspaceAdapter(
            mK: eye,
            mV: eye,
            numQHeads: numQHeads,
            numKVHeads: numKVHeads,
            headDim: d,
            crossHead: false
        )

        let q = MLXRandom.normal([b, numQHeads, 2, d]).asType(.float32)
        let qProj = adapter.projectQuery(q)
        eval(q, qProj)
        XCTAssertEqual(qProj.shape, q.shape)
        XCTAssertLessThan(max(abs(qProj - q)).item(Float.self), 1e-4)

        // Populate packed donor cache across 2 chunks (16 + 16 = 32 tokens)
        let cache = EmmaPackedDonorCache(kBits: 4, vBits: 3, groupSize: 64, useHadamard: true)
        XCTAssertNil(cache.attend(q: qProj, mask: nil, scale: scale))

        let k1 = MLXRandom.normal([b, numKVHeads, 16, d]).asType(.float32)
        let v1 = MLXRandom.normal([b, numKVHeads, 16, d]).asType(.float32)
        let k2 = MLXRandom.normal([b, numKVHeads, 16, d]).asType(.float32)
        let v2 = MLXRandom.normal([b, numKVHeads, 16, d]).asType(.float32)
        cache.append(k: k1, v: v1)
        cache.append(k: k2, v: v2)
        XCTAssertEqual(cache.seqLen, seqLen)
        XCTAssertGreaterThan(cache.nbytes, 0)

        // Verify packed storage is significantly smaller than fp16 K+V
        let fp16Bytes = 2 * b * numKVHeads * seqLen * d * 2
        XCTAssertLessThan(cache.nbytes, fp16Bytes)

        // Attend with GQA query [1, 8, 2, 512] against packed KV [1, 1, 32, 512]
        guard let (oDonor, lseDonor) = cache.attend(q: qProj, mask: nil, scale: scale) else {
            XCTFail("Expected non-nil donor attention output")
            return
        }
        let oOut = adapter.projectDonorOutput(oDonor)
        eval(oOut, lseDonor)

        XCTAssertEqual(oOut.shape, [b, numQHeads, 2, d])
        XCTAssertEqual(lseDonor.shape, [b, numQHeads, 2])
        XCTAssertTrue(all(isFinite(oOut)).item(Bool.self))
        XCTAssertTrue(all(isFinite(lseDonor)).item(Bool.self))

        // Compare against dense float32 reference attention
        let kFull = concatenated([k1, k2], axis: 2)
        let vFull = concatenated([v1, v2], axis: 2)
        let refScores = matmul(qProj, kFull.transposed(0, 1, 3, 2)) * scale
        let refLse = logSumExp(refScores, axis: -1)
        let refProbs = exp(refScores - expandedDimensions(refLse, axis: -1))
        let refO = matmul(refProbs, vFull)
        eval(refO, refLse)

        // 4-bit K / 3-bit V with Hadamard should closely track dense attention
        let cosSim = (sum(oOut * refO, axis: -1) /
            (sqrt(sum(oOut * oOut, axis: -1)) * sqrt(sum(refO * refO, axis: -1)) + 1e-8))
        eval(cosSim)
        let minCos = min(cosSim).item(Float.self)
        XCTAssertGreaterThan(minCos, 0.90, "Quantized donor attention cosine similarity too low: \(minCos)")

        // Verify endPos slicing
        guard let (oSliced, _) = cache.attend(q: qProj, mask: nil, scale: scale, endPos: 16) else {
            XCTFail("Expected non-nil sliced donor attention output")
            return
        }
        eval(oSliced)
        XCTAssertEqual(oSliced.shape, [b, numQHeads, 2, d])

        cache.reset()
        XCTAssertEqual(cache.seqLen, 0)
        XCTAssertEqual(cache.nbytes, 0)
    }

    // MARK: - Real Exported Bundle Verification

    func testLoadRealExportedEmmaBundle() throws {
        // Resolve <repo>/outputs/gemma4_e2b_it_emma_unpruned_bundle relative to this test file
        let thisFile = URL(fileURLWithPath: #filePath)
        let repoRoot = thisFile
            .deletingLastPathComponent() // EmmaMLXTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // repo root
        let bundleDir = repoRoot
            .appendingPathComponent("outputs")
            .appendingPathComponent("gemma4_e2b_it_emma_unpruned_bundle")

        let cfgURL = bundleDir.appendingPathComponent("lastkv_config.json")
        let alphasURL = bundleDir.appendingPathComponent("lastkv_alphas.safetensors")
        guard FileManager.default.fileExists(atPath: cfgURL.path),
              FileManager.default.fileExists(atPath: alphasURL.path) else {
            throw XCTSkip("Exported Emma bundle not present at \(bundleDir.path)")
        }

        let (cfg, adapters) = try loadEmmaAdapters(from: bundleDir)
        XCTAssertEqual(cfg.donor_layer, 14)
        XCTAssertEqual(cfg.consumer_global_layers, [4, 9])
        XCTAssertEqual(cfg.num_q_heads, 8)
        XCTAssertEqual(cfg.num_kv_heads, 1)
        XCTAssertEqual(cfg.head_dim, 512)
        XCTAssertTrue(cfg.turboquant.enabled)
        XCTAssertEqual(cfg.turboquant.k_bits, 4)
        XCTAssertEqual(cfg.turboquant.v_bits, 3)

        XCTAssertEqual(Set(adapters.keys), Set([4, 9]))

        // Project synthetic queries and donor outputs through both real adapters on Metal GPU
        MLXRandom.seed(2025)
        let q = MLXRandom.normal([1, cfg.num_q_heads, 4, cfg.head_dim]).asType(.bfloat16)
        let cache = EmmaPackedDonorCache(
            kBits: cfg.turboquant.k_bits,
            vBits: cfg.turboquant.v_bits,
            groupSize: 64,
            useHadamard: cfg.turboquant.use_hadamard
        )
        let kDonor = MLXRandom.normal([1, cfg.num_kv_heads, 32, cfg.head_dim]).asType(.bfloat16)
        let vDonor = MLXRandom.normal([1, cfg.num_kv_heads, 32, cfg.head_dim]).asType(.bfloat16)
        cache.append(k: kDonor, v: vDonor)

        let scale = Float(1.0 / sqrt(Double(cfg.head_dim)))
        for layerIdx in [4, 9] {
            let adapter = try XCTUnwrap(adapters[layerIdx])
            XCTAssertEqual(adapter.mK.shape, [cfg.num_kv_heads, cfg.head_dim, cfg.head_dim])
            XCTAssertEqual(adapter.mV.shape, [cfg.num_kv_heads, cfg.head_dim, cfg.head_dim])

            let qProj = adapter.projectQuery(q)
            let (oDonor, lseDonor) = try XCTUnwrap(cache.attend(q: qProj, mask: nil, scale: scale))
            let oConsumer = adapter.projectDonorOutput(oDonor)
            eval(qProj, oDonor, lseDonor, oConsumer)

            XCTAssertEqual(qProj.shape, q.shape)
            XCTAssertEqual(oConsumer.shape, q.shape)
            XCTAssertEqual(lseDonor.shape, [1, cfg.num_q_heads, 4])
            XCTAssertTrue(all(isFinite(oConsumer)).item(Bool.self))
            XCTAssertTrue(all(isFinite(lseDonor)).item(Bool.self))
        }
    }
}
