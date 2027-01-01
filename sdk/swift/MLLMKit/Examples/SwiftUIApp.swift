import SwiftUI
import MLLMKit

/// Minimal macOS / iOS / iPadOS SwiftUI view running local Metal 4 inference.
struct LocalChatView: View {
    let engine: MLLMEngine
    @State private var prompt = "Write a Swift async sequence example."
    @State private var output = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            TextField("Prompt", text: $prompt)
            Button("Generate") {
                output = ""
                Task {
                    for try await tok in engine.stream(prompt, maxTokens: 128) {
                        output += tok
                    }
                }
            }
            ScrollView { Text(output).frame(maxWidth: .infinity, alignment: .leading) }
        }
        .padding()
        .mllmBackgroundLifecycle(engine)
    }
}
