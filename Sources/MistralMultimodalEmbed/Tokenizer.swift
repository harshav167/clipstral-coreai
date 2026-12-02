import Foundation

/// Native, zero-dependency ByteLevel BPE tokenizer reading Hugging Face `tokenizer.json` directly.
///
/// Implements the exact Mistral Tekken / ByteLevel BPE pipeline from `Mistral-Multimodal-Embed-1B`:
/// - `added_tokens` splitting (special tokens matched verbatim without BPE splitting)
/// - `Split` regex pre-tokenizer (`behavior: Isolated`)
/// - `ByteLevel` UTF-8 byte -> GPT-2 printable-unicode mapping (`add_prefix_space: false`)
/// - Ranked BPE merge loop
/// - `TemplateProcessing` wrapping `<s>` (id 1) + sequence + `</s>` (id 2), preserving trailing `</s>` on truncation.
public final class ClipstralTokenizer: Sendable {
    public let bosTokenID: Int32
    public let eosTokenID: Int32
    public let padTokenID: Int32
    public let vocabSize: Int

    private let vocab: [String: Int32]
    private let mergeRanks: [String: Int]
    private let specialTokens: [String: Int32]
    private let specialTokenRegex: NSRegularExpression?
    private let preTokenRegex: NSRegularExpression
    private let byteToChar: [Character]
    private let addPrefixSpace: Bool

    private struct TokenizerJSON: Decodable {
        struct AddedToken: Decodable {
            let id: Int32
            let content: String
            let special: Bool
            let single_word: Bool?
            let lstrip: Bool?
            let rstrip: Bool?
            let normalized: Bool?
        }
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int32]
            let merges: [MergeEntry]
        }
        enum MergeEntry: Decodable {
            case string(String)
            case pair(String, String)
            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let s = try? container.decode(String.self) {
                    self = .string(s)
                } else {
                    let arr = try container.decode([String].self)
                    guard arr.count == 2 else {
                        throw DecodingError.dataCorruptedError(in: container, debugDescription: "Expected 2-element merge pair")
                    }
                    self = .pair(arr[0], arr[1])
                }
            }
            var key: String {
                switch self {
                case .string(let s): return s
                case .pair(let a, let b): return "\(a) \(b)"
                }
            }
        }
        struct PreTokenizer: Decodable {
            let type: String
            let pretokenizers: [SubPreTokenizer]?
            let add_prefix_space: Bool?
        }
        struct SubPreTokenizer: Decodable {
            struct Pattern: Decodable {
                let Regex: String?
            }
            let type: String
            let pattern: Pattern?
            let add_prefix_space: Bool?
        }
        let added_tokens: [AddedToken]?
        let model: Model
        let pre_tokenizer: PreTokenizer?
    }

    public init(tokenizerJSONURL: URL) throws {
        let data = try Data(contentsOf: tokenizerJSONURL)
        let parsed = try JSONDecoder().decode(TokenizerJSON.self, from: data)

        self.vocab = parsed.model.vocab
        self.vocabSize = parsed.model.vocab.count

        var ranks = [String: Int]()
        ranks.reserveCapacity(parsed.model.merges.count)
        for (idx, m) in parsed.model.merges.enumerated() {
            ranks[m.key] = idx
        }
        self.mergeRanks = ranks

        var specials = [String: Int32]()
        if let added = parsed.added_tokens {
            for tok in added {
                specials[tok.content] = tok.id
            }
        }
        self.specialTokens = specials
        self.bosTokenID = specials["<s>"] ?? parsed.model.vocab["<s>"] ?? 1
        self.eosTokenID = specials["</s>"] ?? parsed.model.vocab["</s>"] ?? 2
        self.padTokenID = specials["<pad>"] ?? parsed.model.vocab["<pad>"] ?? 11

        // Build alternation regex matching longest added tokens first
        if !specials.isEmpty {
            let escaped = specials.keys
                .sorted { $0.count > $1.count }
                .map { NSRegularExpression.escapedPattern(for: $0) }
                .joined(separator: "|")
            self.specialTokenRegex = try NSRegularExpression(pattern: escaped, options: [])
        } else {
            self.specialTokenRegex = nil
        }

        // Extract pre-tokenizer regex and add_prefix_space flag from tokenizer.json
        var regexPattern = #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        var prefixSpace = false
        if let pt = parsed.pre_tokenizer {
            if let subs = pt.pretokenizers {
                for sub in subs {
                    if sub.type == "Split", let r = sub.pattern?.Regex {
                        regexPattern = r
                    }
                    if sub.type == "ByteLevel", let aps = sub.add_prefix_space {
                        prefixSpace = aps
                    }
                }
            } else if let aps = pt.add_prefix_space {
                prefixSpace = aps
            }
        }
        self.addPrefixSpace = prefixSpace
        self.preTokenRegex = try NSRegularExpression(pattern: regexPattern, options: [])
        self.byteToChar = Self.buildByteToUnicodeTable()
    }

    /// Encode text with `<s>` prefix and `</s>` suffix, truncating to `maxTokens` while keeping trailing `</s>`.
    public func encode(_ text: String, maxTokens: Int = 8192, addSpecialTokens: Bool = true) -> [Int32] {
        var ids: [Int32] = []
        if addSpecialTokens {
            ids.append(bosTokenID)
        }

        // Split around added/special tokens first
        if let specialRx = specialTokenRegex, !text.isEmpty {
            let ns = text as NSString
            let fullRange = NSRange(location: 0, length: ns.length)
            var cursor = 0
            let matches = specialRx.matches(in: text, options: [], range: fullRange)
            for m in matches {
                if m.range.location > cursor {
                    let chunk = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                    encodeOrdinary(chunk, into: &ids)
                }
                let tokStr = ns.substring(with: m.range)
                if let sid = specialTokens[tokStr] {
                    ids.append(sid)
                }
                cursor = m.range.location + m.range.length
            }
            if cursor < ns.length {
                let tail = ns.substring(from: cursor)
                encodeOrdinary(tail, into: &ids)
            }
        } else if !text.isEmpty {
            encodeOrdinary(text, into: &ids)
        }

        if addSpecialTokens {
            if ids.count >= maxTokens {
                ids = Array(ids.prefix(max(1, maxTokens - 1)))
            }
            ids.append(eosTokenID)
        } else if ids.count > maxTokens {
            ids = Array(ids.prefix(maxTokens))
        }
        return ids
    }

    private func encodeOrdinary(_ text: String, into out: inout [Int32]) {
        let input = (addPrefixSpace && !text.hasPrefix(" ")) ? " " + text : text
        let ns = input as NSString
        let matches = preTokenRegex.matches(in: input, options: [], range: NSRange(location: 0, length: ns.length))
        for match in matches {
            let piece = ns.substring(with: match.range)
            // ByteLevel encode UTF-8 bytes to unicode characters
            var byteChars: [String] = []
            byteChars.reserveCapacity(piece.utf8.count)
            for b in piece.utf8 {
                byteChars.append(String(byteToChar[Int(b)]))
            }
            let merged = bpe(byteChars)
            for tok in merged {
                if let id = vocab[tok] {
                    out.append(id)
                } else {
                    // Fallback byte-by-byte if an unseen piece ever occurs
                    for ch in tok {
                        if let cid = vocab[String(ch)] {
                            out.append(cid)
                        }
                    }
                }
            }
        }
    }

    private func bpe(_ initial: [String]) -> [String] {
        if initial.count <= 1 { return initial }
        var word = initial
        while word.count > 1 {
            var bestRank = Int.max
            var bestPairIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i]) \(word[i + 1])"
                if let rank = mergeRanks[key], rank < bestRank {
                    bestRank = rank
                    bestPairIdx = i
                }
            }
            if bestPairIdx == -1 { break }
            let first = word[bestPairIdx]
            let second = word[bestPairIdx + 1]
            let combined = first + second
            var next: [String] = []
            next.reserveCapacity(word.count - 1)
            var i = 0
            while i < word.count {
                if i < word.count - 1 && word[i] == first && word[i + 1] == second {
                    next.append(combined)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }
        return word
    }

    /// Standard GPT-2 / HuggingFace ByteLevel byte -> unicode scalar mapping.
    private static func buildByteToUnicodeTable() -> [Character] {
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)     // '!' ... '~'
        bs.append(contentsOf: 161...172)    // '¡' ... '¬'
        bs.append(contentsOf: 174...255)    // '®' ... 'ÿ'
        var cs = bs
        var n = 0
        for b in 0..<256 {
            if !bs.contains(b) {
                bs.append(b)
                cs.append(256 + n)
                n += 1
            }
        }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) {
            table[b] = Character(UnicodeScalar(c)!)
        }
        return table
    }
}
