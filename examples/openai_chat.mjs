// Runnable OpenAI Node.js SDK example against the local kllm relay.
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: process.env.KLLM_BASE_URL || "http://127.0.0.1:8080/v1",
  apiKey: process.env.KLLM_API_KEY || "local",
});

const model = process.env.KLLM_MODEL || "kllm";

const completion = await client.chat.completions.create({
  model,
  messages: [
    { role: "system", content: "You are a concise coding assistant." },
    { role: "user", content: "Write a JavaScript function to debounce a callback." },
  ],
});
console.log(completion.choices[0].message.content);

console.log("\n--- Streaming ---");
const stream = await client.chat.completions.create({
  model,
  messages: [{ role: "user", content: "List 3 benefits of prompt caching in one line each." }],
  stream: true,
});
for await (const chunk of stream) {
  const delta = chunk.choices?.[0]?.delta?.content;
  if (delta) process.stdout.write(delta);
}
console.log();
