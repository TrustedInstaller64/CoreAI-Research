import CoreAI
import Foundation

private func elementCount(_ shape: Span<Int>) -> Int {
    var total = 1
    for index in 0..<shape.count {
        total *= shape[index]
    }
    return total
}

private func isContiguous(_ shape: Span<Int>, _ strides: Span<Int>) -> Bool {
    var expected = 1
    for index in (0..<shape.count).reversed() {
        if strides[index] != expected { return false }
        expected *= shape[index]
    }
    return true
}

func fillNDArray<T: BitwiseCopyable>(
    _ array: inout NDArray,
    as type: T.Type,
    count: Int,
    using generator: (Int) -> T
) {
    let view = array.mutableView(as: type)
    view.withUnsafeMutablePointer { pointer, shape, strides in
        precondition(count <= elementCount(shape), "fillNDArray: count exceeds capacity")
        if isContiguous(shape, strides) {
            for index in 0..<count {
                pointer[index] = generator(index)
            }
            return
        }
        var indices = [Int](repeating: 0, count: shape.count)
        for index in 0..<count {
            var offset = 0
            for dimension in 0..<shape.count {
                offset += indices[dimension] * strides[dimension]
            }
            pointer[offset] = generator(index)
            var dimension = shape.count - 1
            while dimension >= 0 {
                indices[dimension] += 1
                if indices[dimension] < shape[dimension] { break }
                indices[dimension] = 0
                dimension -= 1
            }
        }
    }
}

func fillInt32(_ array: inout NDArray, with values: [Int32]) {
    var view = array.mutableView(as: Int32.self)
    view.copyElements(fromContentsOf: values)
}

func fillFloat16(_ array: inout NDArray, with values: [Float16]) {
    var view = array.mutableView(as: Float16.self)
    view.copyElements(fromContentsOf: values)
}

func fillFloat16(_ array: inout NDArray, count: Int, value: Float16) {
    fillNDArray(&array, as: Float16.self, count: count) { _ in value }
}

func updateCausalMask(
    _ mask: inout NDArray,
    offset: Int,
    chunkSize: Int,
    pad: Int
) {
    let view = mask.mutableView(as: Float16.self)
    view.withUnsafeMutablePointer { pointer, shape, strides in
        precondition(shape.count == 4, "causal mask must have rank 4")
        let keyStride = strides[1]
        let queryStride = strides[3]
        if pad == 0 {
            for query in 0..<chunkSize {
                let limit = offset + query + 1
                for key in 0..<limit {
                    pointer[key * keyStride + query * queryStride] = 0
                }
            }
            return
        }
        // Pad queries must attend to something, otherwise softmax(all -inf) is NaN and
        // their K/V can poison later real queries through the KV cache.
        for query in 0..<pad {
            pointer[(offset + query) * keyStride + query * queryStride] = 0
        }
        for query in pad..<chunkSize {
            let real = query - pad
            for key in 0..<offset {
                pointer[key * keyStride + query * queryStride] = 0
            }
            for current in 0...real {
                let slot = offset + pad + current
                pointer[slot * keyStride + query * queryStride] = 0
            }
        }
    }
}

func readFloat16(_ array: NDArray, count: Int) -> [Float] {
    array.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
        precondition(count <= elementCount(shape), "readFloat16: count exceeds capacity")
        var result: [Float] = []
        result.reserveCapacity(count)
        if isContiguous(shape, strides) {
            for index in 0..<count {
                result.append(Float(pointer[index]))
            }
            return result
        }
        var indices = [Int](repeating: 0, count: shape.count)
        for _ in 0..<count {
            var offset = 0
            for dimension in 0..<shape.count {
                offset += indices[dimension] * strides[dimension]
            }
            result.append(Float(pointer[offset]))
            var dimension = shape.count - 1
            while dimension >= 0 {
                indices[dimension] += 1
                if indices[dimension] < shape[dimension] { break }
                indices[dimension] = 0
                dimension -= 1
            }
        }
        return result
    }
}
