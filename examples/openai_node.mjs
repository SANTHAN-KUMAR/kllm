// Streaming chat completion through kllm's OpenAI-compatible relay.
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.KLLM_BASE_URL || "http://127.0.0.1:8080/v1",
  apiKey: process.env.KLLM_API_KEY || "sk-kllm-local",
  timeout: 900 * 1000, // a cold start can take about 10 minutes
});

const stream = await client.chat.completions.create({
  model: "kllm",
  messages: [{ role: "user", content: "Say hello in one sentence." }],
  stream: true,
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
console.log();
