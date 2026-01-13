import fs from "fs";
import { pipeline } from "@xenova/transformers";

type Vec = number[];

function cosine(a: Vec, b: Vec) {
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

async function embedOne(text: string): Promise<Vec> {
  const encoder = await pipeline(
    "feature-extraction",
    "Xenova/all-MiniLM-L6-v2",
  );
  const r = await encoder(text, { pooling: "mean", normalize: true });
  return Array.from(r.data);
}

(async () => {
  const q = process.argv.slice(2).join(" ");
  if (!q.trim()) {
    console.log("No query");
    process.exit(1);
  }

  const passages = JSON.parse(fs.readFileSync("./passages.json", "utf8")) as {
    id: string;
    text: string;
  }[];
  const store = JSON.parse(fs.readFileSync("./passages.vec.json", "utf8")) as {
    id: string;
    vec: Vec;
  }[];

  const qvec = await embedOne(q);
  const hits = store
    .map((e) => ({ id: e.id, score: cosine(qvec, e.vec) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);

  if (!hits.length) {
    console.log("Geen match");
    process.exit(0);
  }

  for (const h of hits) {
    const p = passages.find((x) => x.id === h.id);
    console.log(`Best match: ${h.id} (score ${h.score.toFixed(3)})`);
    console.log(p?.text);
  }
})();
