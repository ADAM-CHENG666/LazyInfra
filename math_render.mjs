import { createInterface } from "node:readline";
import katex from "katex";

for await (const line of createInterface({ input: process.stdin })) {
  try {
    const [formula, displayMode] = JSON.parse(line);
    const html = katex.renderToString(formula, {
      displayMode,
      output: "mathml",
      strict: "error",
      throwOnError: true,
      trust: false,
    });
    process.stdout.write(JSON.stringify({ html }) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({ error: error.message }) + "\n");
  }
}
