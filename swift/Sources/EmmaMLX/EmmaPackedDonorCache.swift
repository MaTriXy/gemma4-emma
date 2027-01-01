import Foundation
import MLX

/// Single shared donor KV cache physically packed in Metal unified memory (4-bit K / 3-bit V).
///
/// Uses Q-side / O-side orthonormal WHT folding so historical K/V tensors are NEVER
/// un-rotated during single-token decode:
///   - Stores quantized ``K_rot = FWHT(K)`` and ``V_rot = FWHT(V)`` in Metal ``uint32`` buffers.
///   - Computes donor attention scores directly via ``MLX.quantizedMM`` against ``FWHT(Q)``.
public final class EmmaPackedDonorCache {
    public let kBits: Int
    public let vBits: Int
    public let groupSize: Int
    public let useHadamard: Bool

    private var kW: MLXArray?
    private var kS: MLXArray?
    private var kB: MLXArray?
    private var vW: MLXArray?
    private var vS: MLXArray?
    private var vB: MLXArray?
    public private(set) var seqLen: Int = 0

    public init(kBits: Int = 4, vBits: Int = 3, groupSize: Int = 64, useHadamard: Bool = true) {
        self.kBits = kBits
        self.vBits = vBits
        self.groupSize = groupSize
        self.useHadamard = useHadamard
    }

    public func reset() {
        kW = nil; kS = nil; kB = nil
        vW = nil; vS = nil; vB = nil
        seqLen = 0
    }

    public func append(k: MLXArray, v: MLXArray) {
        let kRot = useHadamard ? emmaFWHTLastDim(k.asType(.float32)) : k.asType(.float32)
        let vRot = useHadamard ? emmaFWHTLastDim(v.asType(.float32)) : v.asType(.float32)
        let (kw, ks, kb) = quantized(kRot, groupSize: groupSize, bits: kBits)
        let (vw, vs, vb) = quantized(vRot, groupSize: groupSize, bits: vBits)

        if let prevKW = kW, let prevKS = kS,
           let prevVW = vW, let prevVS = vS {
            kW = concatenated([prevKW, kw], axis: 2)
            kS = concatenated([prevKS, ks], axis: 2)
            if let prevKB = kB, let kb = kb {
                kB = concatenated([prevKB, kb], axis: 2)
            } else {
                kB = kb
            }
            vW = concatenated([prevVW, vw], axis: 2)
            vS = concatenated([prevVS, vs], axis: 2)
            if let prevVB = vB, let vb = vb {
                vB = concatenated([prevVB, vb], axis: 2)
            } else {
                vB = vb
            }
        } else {
            kW = kw; kS = ks; kB = kb
            vW = vw; vS = vs; vB = vb
        }
        seqLen += k.dim(2)
    }

    /// Compute ``(O_donor, LSE_donor)`` directly against packed quantized K/V using Q-side WHT folding.
    public func attend(
        q: MLXArray,
        mask: MLXArray?,
        scale: Float,
        endPos: Int? = nil
    ) -> (MLXArray, MLXArray)? {
        guard let kw = kW, let ks = kS,
              let vw = vW, let vs = vS else {
            return nil
        }
        let avail = min(endPos ?? seqLen, seqLen)
        guard avail > 0 else { return nil }
        let qRot = useHadamard ? emmaFWHTLastDim(q.asType(.float32)) : q.asType(.float32)

        // Direct quantized dot product: [B, H, Sq, D] @ [B, H, D, avail] -> [B, H, Sq, avail]
        let kwSlice = kw[0..., 0..., 0..<avail, 0...]
        let ksSlice = ks[0..., 0..., 0..<avail, 0...]
        let kbSlice = kB.map { $0[0..., 0..., 0..<avail, 0...] }
        var scores = quantizedMM(
            qRot, kwSlice, scales: ksSlice, biases: kbSlice,
            transpose: true, groupSize: groupSize, bits: kBits
        ) * scale

        if let m = mask {
            scores = which(m, scores, MLXArray(-Float.infinity))
        }
        let lse = logSumExp(scores, axis: -1)
        let valid = isFinite(lse)
        let safeLse = which(valid, lse, MLXArray.zeros(like: lse))
        let probs = which(
            expandedDimensions(valid, axis: -1),
            exp(scores - expandedDimensions(safeLse, axis: -1)),
            MLXArray.zeros(like: scores)
        )

        // Dequantize V in rotated space, weight by probs, then ONE inverse WHT on the output token!
        let vbSlice = vB.map { $0[0..., 0..., 0..<avail, 0...] }
        let vRot = dequantized(
            vw[0..., 0..., 0..<avail, 0...],
            scales: vs[0..., 0..., 0..<avail, 0...],
            biases: vbSlice,
            groupSize: groupSize,
            bits: vBits
        )
        let oRot = matmul(probs, vRot)
        let oOut = useHadamard ? emmaFWHTLastDim(oRot) : oRot
        return (oOut.asType(q.dtype), lse)
    }

    public var nbytes: Int {
        let arrays: [MLXArray?] = [kW, kS, kB, vW, vS, vB]
        return arrays.compactMap { $0?.nbytes }.reduce(0, +)
    }
}
