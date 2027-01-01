import Foundation
import MLLMKit

// Local Metal 4 LLM inference in < 10 lines of Swift:
let modelPath = CommandLine.arguments.dropFirst().first ?? ""
let prompt = CommandLine.arguments.dropFirst(2).first ?? "Explain Apple Silicon unified memory in one sentence."
let engine = try MLLMEngine(modelPath: modelPath)
for try await token in engine.stream(prompt, maxTokens: 48) {
    print(token, terminator: "")
    fflush(stdout)
}
print()
