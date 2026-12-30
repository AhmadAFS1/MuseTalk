#!/bin/bash
# Only validate the downloaded data. No model loading, inference, simulator or app build.
set -euo pipefail
bundles="${1:?Pass the output directory that contains the bundles folder}/bundles"
core="$(cd "$(dirname "$0")/../../.." && pwd)/ios/MuseTalkStudentQA/Sources/HarnessCore"
temp="$(mktemp -d)"
trap 'rm -rf "$temp"' EXIT
cat "$core/TarArchive.swift" "$core/RemoteBundle.swift" > "$temp/verify.swift"
cat >> "$temp/verify.swift" <<'SWIFT'

func now() -> Double { ProcessInfo.processInfo.systemUptime }
let bundles = URL(fileURLWithPath: CommandLine.arguments[1])
let scratch = URL(fileURLWithPath: CommandLine.arguments[2])
do {
    for key in ["blair_wide", "blair_close", "mei_wide", "mei_close"] {
        let tar = bundles.appendingPathComponent(key + ".tar")
        let dest = scratch.appendingPathComponent(key)
        let record = try Data(contentsOf: bundles.appendingPathComponent(key + ".json"))
        let sidecar = try JSONSerialization.jsonObject(with: record) as? [String:Any]
        guard let hash = sidecar?["sha256"] as? String, hash == (try RemoteBundle.sha256Hex(of: tar)) else {
            throw BundleError.checksum("Bundle digest differs for " + key)
        }
        try TarArchive.extract(tar, to: dest, strict: true, maxExpandedBytes: 100_000_000)
        let files = try RemoteBundle.validateAvatarBundle(at: dest, avatarId: key)
        print("Validated", key, files.count, "files")
        try FileManager.default.removeItem(at: dest)
    }
} catch {
    print(error)
    exit(1)
}
SWIFT
xcrun swift "$temp/verify.swift" "$bundles" "$temp"
