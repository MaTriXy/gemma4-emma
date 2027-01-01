import Foundation
import MLX

/// Orthonormal Fast Walsh-Hadamard Transform along the last dimension in Metal MLX.
/// Satisfies H = H^T = H^{-1}, so rotating Q once avoids un-rotating the entire donor K cache.
public func emmaFWHTLastDim(_ x: MLXArray) -> MLXArray {
    let origDim = x.dim(-1)
    var padDim = 1
    while padDim < origDim { padDim <<= 1 }

    var input = x
    if padDim != origDim {
        var widths = Array(repeating: IntOrPair((0, 0)), count: x.ndim - 1)
        widths.append(IntOrPair((0, padDim - origDim)))
        input = padded(x, widths: widths)
    }

    let origShape = input.shape
    var h = input.reshaped([-1, padDim])
    var step = 1
    while step < padDim {
        h = h.reshaped([-1, padDim / (2 * step), 2, step])
        let a = h[0..., 0..., 0, 0...]
        let b = h[0..., 0..., 1, 0...]
        h = stacked([a + b, a - b], axis: 2).reshaped([-1, padDim])
        step *= 2
    }

    let scale = Float(1.0 / sqrt(Double(padDim)))
    let out = (h * scale).reshaped(origShape)
    if padDim != origDim {
        return out[.ellipsis, 0..<origDim]
    }
    return out
}

/// Exact 2-way online-softmax LSE merge in native Metal MLX.
/// Shapes: ``o1, o2: [B, H, Sq, D]``, ``lse1, lse2: [B, H, Sq]``.
public func emmaMergeLSE2Way(
    o1: MLXArray,
    lse1: MLXArray,
    o2: MLXArray,
    lse2: MLXArray
) -> (MLXArray, MLXArray) {
    let origDtype = o1.dtype
    let l1 = lse1.asType(.float32)
    let l2 = lse2.asType(.float32)
    let m = maximum(l1, l2)
    let safeM = which(isFinite(m), m, MLXArray.zeros(like: m))
    let f1 = isFinite(l1)
    let f2 = isFinite(l2)
    let w1 = which(f1, exp(which(f1, l1 - safeM, MLXArray.zeros(like: l1))), MLXArray.zeros(like: l1))
    let w2 = which(f2, exp(which(f2, l2 - safeM, MLXArray.zeros(like: l2))), MLXArray.zeros(like: l2))
    let denom = w1 + w2
    let safeDenom = which(denom .> 0, denom, MLXArray.ones(like: denom))
    let a1 = expandedDimensions(w1 / safeDenom, axis: -1)
    let a2 = expandedDimensions(w2 / safeDenom, axis: -1)
    let lseOut = which(denom .> 0, safeM + log(safeDenom), MLXArray(-Float.infinity))
    let c1 = which(expandedDimensions(w1 .> 0, axis: -1), a1 * o1.asType(.float32), MLXArray.zeros(o1.shape, type: Float.self))
    let c2 = which(expandedDimensions(w2 .> 0, axis: -1), a2 * o2.asType(.float32), MLXArray.zeros(o2.shape, type: Float.self))
    return ((c1 + c2).asType(origDtype), lseOut)
}

/// Zero-KV-overhead ``(M_k, M_v)`` adapter in native Apple Silicon MLX Swift.
public struct EmmaDualSubspaceAdapter {
    public let mK: MLXArray
    public let mV: MLXArray
    public let numQHeads: Int
    public let numKVHeads: Int
    public let numGroups: Int
    public let headDim: Int
    public let crossHead: Bool

    public init(mK: MLXArray, mV: MLXArray, numQHeads: Int, numKVHeads: Int, headDim: Int, crossHead: Bool = false) {
        self.mK = mK
        self.mV = mV
        self.numQHeads = numQHeads
        self.numKVHeads = numKVHeads
        self.numGroups = numQHeads / numKVHeads
        self.headDim = headDim
        self.crossHead = crossHead
    }

    public func projectQuery(_ q: MLXArray) -> MLXArray {
        let b = q.dim(0), hq = q.dim(1), sq = q.dim(2), d = q.dim(3)
        let dtype = q.dtype
        let qH = q
            .reshaped([b, numKVHeads, numGroups, sq, d])
            .transposed(1, 0, 2, 3, 4)
            .reshaped([numKVHeads, b * numGroups * sq, d])
        let mkT = mK.asType(dtype).transposed(0, 2, 1)
        return matmul(qH, mkT)
            .reshaped([numKVHeads, b, numGroups, sq, d])
            .transposed(1, 0, 2, 3, 4)
            .reshaped([b, hq, sq, d])
    }

    public func projectDonorOutput(_ oDonor: MLXArray) -> MLXArray {
        let b = oDonor.dim(0), hq = oDonor.dim(1), sq = oDonor.dim(2), d = oDonor.dim(3)
        let dtype = oDonor.dtype
        let oH = oDonor
            .reshaped([b, numKVHeads, numGroups, sq, d])
            .transposed(1, 0, 2, 3, 4)
            .reshaped([numKVHeads, b * numGroups * sq, d])
        return matmul(oH, mV.asType(dtype))
            .reshaped([numKVHeads, b, numGroups, sq, d])
            .transposed(1, 0, 2, 3, 4)
            .reshaped([b, hq, sq, d])
    }
}
