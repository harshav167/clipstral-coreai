import Foundation

/// Resolves local bundles or downloads pinned Hugging Face variant artifacts on demand.
public struct ClipstralModelStore: Sendable {
    public let cacheDirectory: URL

    public static var `default`: ClipstralModelStore {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return ClipstralModelStore(
            cacheDirectory: base
                .appendingPathComponent("MistralMultimodalEmbed", isDirectory: true)
                .appendingPathComponent("Models", isDirectory: true)
        )
    }

    public init(cacheDirectory: URL) {
        self.cacheDirectory = cacheDirectory
    }

    /// Load `manifest.json` from a local release directory.
    public static func loadManifest(at rootURL: URL) throws -> ClipstralManifest {
        let url = rootURL.appendingPathComponent("manifest.json")
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ClipstralManifest.self, from: data)
    }

    /// Download a single file from Hugging Face Hub if not already cached locally.
    public func downloadFile(
        repoID: String,
        revision: String,
        remotePath: String
    ) async throws -> URL {
        let dest = cacheDirectory
            .appendingPathComponent(repoID.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
            .appendingPathComponent(remotePath)

        if FileManager.default.fileExists(atPath: dest.path) {
            return dest
        }

        try FileManager.default.createDirectory(
            at: dest.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let encodedPath = remotePath
            .split(separator: "/")
            .map { $0.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? String($0) }
            .joined(separator: "/")
        guard let url = URL(string: "https://huggingface.co/\(repoID)/resolve/\(revision)/\(encodedPath)") else {
            throw NSError(domain: "ClipstralModelStore", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid HF URL"])
        }

        var request = URLRequest(url: url)
        if let token = ProcessInfo.processInfo.environment["HF_TOKEN"] {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }

        let (tempURL, response) = try await URLSession.shared.download(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(
                domain: "ClipstralModelStore",
                code: code,
                userInfo: [NSLocalizedDescriptionKey: "Failed to download \(url.absoluteString) (HTTP \(code))"]
            )
        }
        if FileManager.default.fileExists(atPath: dest.path) {
            try FileManager.default.removeItem(at: dest)
        }
        try FileManager.default.moveItem(at: tempURL, to: dest)
        return dest
    }

    /// Download `manifest.json`, `tokenizer.json`, and only the `.aimodel` assets required for `variantID`
    /// from Hugging Face Hub, returning the local bundle root directory ready for `MistralMultimodalEmbed.load`.
    public func downloadVariant(
        repoID: String = "harshav/Mistral-Multimodal-Embed-1B-CoreAI",
        revision: String = "main",
        variantID: String? = nil,
        includeText: Bool = true,
        includeVision: Bool = true,
        includeTemporal: Bool = true
    ) async throws -> URL {
        let manifestURL = try await downloadFile(repoID: repoID, revision: revision, remotePath: "manifest.json")
        let bundleRoot = manifestURL.deletingLastPathComponent()
        let manifest = try Self.loadManifest(at: bundleRoot)
        let resolvedID = variantID ?? manifest.defaultVariant
        guard let variant = manifest.variant(id: resolvedID) else {
            throw NSError(
                domain: "ClipstralModelStore",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Unknown variant '\(resolvedID)' in manifest.json"]
            )
        }

        if includeText {
            _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "tokenizer.json")
        }

        var assets: [String] = []
        if includeText { assets.append(variant.textAsset) }
        if includeVision { assets.append(variant.visionAsset) }
        if includeTemporal { assets.append(variant.temporalAsset) }

        let aimodelFiles = ["main.hash", "main.mlirb", "metadata.json"]
        for asset in Set(assets) {
            for file in aimodelFiles {
                _ = try await downloadFile(repoID: repoID, revision: revision, remotePath: "\(asset)/\(file)")
            }
        }
        return bundleRoot
    }
}
