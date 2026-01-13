import fs from "fs";
import { pipeline } from "@xenova/transformers";

type Passage = { id: string; text: string };
type Vec = number[];

async function embedAll(texts: string[]): Promise<Vec[]> {
  const encoder = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
  );

  const out: Vec[] = [];
  for (const t of texts) {
    const r = await encoder(t, { pooling: "mean", normalize: true });
    out.push(Array.from(r.data));
  }
  return out;
}

(async () => {
  const passages: Passage[] = JSON.parse(
    fs.readFileSync("./passages.json", "utf8"),
  );

  const vecs = await embedAll(passages.map((p) => p.text));
  const store = passages.map((p, i) => ({ id: p.id, vec: vecs[i] }));
  fs.writeFileSync("./passages.vec.json", JSON.stringify(store));
})();
