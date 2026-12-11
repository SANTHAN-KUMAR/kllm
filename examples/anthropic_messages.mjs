// Runnable Anthropic Node.js SDK example against the local kllm relay.
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  baseURL: process.env.ANTHROPIC_BASE_URL || "http://127.0.0.1:8080",
  apiKey: process.env.KLLM_API_KEY || "local",
});

const model = process.env.KLLM_MODEL || "kllm";

const message = await client.messages.create({
  model,
  max_tokens: 256,
  messages: [
    { role: "user", content: "Explain binary search time complexity in two sentences." },
  ],
});
for (const block of message.content) {
  if (block.type === "text") console.log(block.text);
}

console.log("\n--- Streaming ---");
const stream = client.messages.stream({
  model,
  max_tokens: 256,
  messages: [{ role: "user", content: "Give 3 short tips for writing clean git commits." }],
});
stream.on("text", (text) => process.stdout.write(text));
await stream.finalMessage();
console.log();
