import Foundation

/// SentencePiece Unigram Viterbi over Unicode scalars.
///
/// Mirrors HF `tokenizers` 0.22.2 `models/unigram`:
/// - node positions are Unicode scalar offsets (Rust uses UTF-8 byte offsets;
///   equivalent for a vocabulary of valid UTF-8 strings);
/// - every vocabulary piece matching at a position is inserted in ascending
///   length order (the trie's common-prefix search order);
/// - a single-scalar `<unk>` node with `min_score - 10.0` is inserted only when
///   no one-scalar piece matches;
/// - Viterbi keeps the first node on ties;
/// - consecutive unknown ids are fused.
struct BgeUnigramModel {
    let pieces: [String]
    private let scores: [Double]
    private let ids: [String: Int]
    let unknownID: Int
    private let minScore: Double
    private let unknownScore: Double
    private let maxPieceScalars: Int

    init(pieces: [String], scores: [Double], unknownID: Int) throws {
        guard pieces.count == scores.count, pieces.indices.contains(unknownID) else {
            throw CoreAIError.message("Unigram 词表与分数不一致")
        }
        self.pieces = pieces
        self.scores = scores
        self.unknownID = unknownID
        var ids = [String: Int]()
        ids.reserveCapacity(pieces.count)
        var minScore = Double.infinity
        var maxPieceScalars = 1
        // The XLM-R vocabulary contains duplicate surface pieces; HF resolves
        // them through a HashMap where the last occurrence wins.
        for (index, piece) in pieces.enumerated() {
            ids[piece] = index
            let score = scores[index]
            if score < minScore { minScore = score }
            let count = piece.unicodeScalars.count
            if count > maxPieceScalars { maxPieceScalars = count }
        }
        self.ids = ids
        self.minScore = minScore
        self.unknownScore = minScore - 10.0
        self.maxPieceScalars = maxPieceScalars
    }

    /// Tokenizes a whitespace-free chunk that already starts with the
    /// metaspace marker (`▁`).
    func tokenize(_ chunk: String) -> [Int] {
        let scalars = Array(chunk.unicodeScalars)
        let count = scalars.count
        guard count > 0 else { return [] }

        struct Node {
            let id: Int
            let score: Double
            var prev: Int?
            var backtrace: Double = 0
        }

        var nodes = [Node]()
        nodes.reserveCapacity(count * 4)
        var begin = [[Int]](repeating: [], count: count + 1)
        var end = [[Int]](repeating: [], count: count + 1)

        func insert(_ id: Int, start: Int, length: Int, score: Double) {
            let index = nodes.count
            nodes.append(Node(id: id, score: score))
            begin[start].append(index)
            end[start + length].append(index)
        }

        // BOS lives only in end[0], EOS only in begin[count] (HF lattice).
        // Inserting them through `insert` would also put BOS in begin[0],
        // making the Viterbi backtrace self-referential.
        nodes.append(Node(id: 0, score: 0))
        end[0].append(0)
        nodes.append(Node(id: 0, score: 0))
        begin[count].append(1)

        for position in 0..<count {
            var hasSingleScalar = false
            let limit = min(maxPieceScalars, count - position)
            if limit >= 1 {
                for length in 1...limit {
                    let piece = String(
                        String.UnicodeScalarView(
                            scalars[position..<(position + length)]
                        )
                    )
                    guard let id = ids[piece] else { continue }
                    insert(id, start: position, length: length, score: scores[id])
                    if length == 1 { hasSingleScalar = true }
                }
            }
            if !hasSingleScalar {
                insert(unknownID, start: position, length: 1, score: unknownScore)
            }
        }

        for position in 0...count {
            guard !begin[position].isEmpty else { return [] }
            for rightIndex in begin[position] {
                var bestScore = 0.0
                var bestIndex: Int?
                for leftIndex in end[position] {
                    let score = nodes[leftIndex].backtrace + nodes[rightIndex].score
                    if bestIndex == nil || score > bestScore {
                        bestIndex = leftIndex
                        bestScore = score
                    }
                }
                guard let bestIndex else { return [] }
                nodes[rightIndex].prev = bestIndex
                nodes[rightIndex].backtrace = bestScore
            }
        }

        let root = begin[count][0]
        guard let previous = nodes[root].prev else { return [] }
        var reversed = [Int]()
        var index = previous
        while let parent = nodes[index].prev {
            reversed.append(nodes[index].id)
            index = parent
        }
        reversed.reverse()

        var fused = [Int]()
        fused.reserveCapacity(reversed.count)
        for id in reversed {
            if id == unknownID, fused.last == unknownID { continue }
            fused.append(id)
        }
        return fused
    }
}
