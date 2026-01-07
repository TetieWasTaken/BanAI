import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { normalize } from "./utils/text.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

type Passage = { id: string; text: string };
type Embedding = { id: string; vec: Map<string, number> };

function tokenize(s: string) {
  return normalize(s).match(/[a-z0-9]+/g) ?? [];
}

function termFreq(tokens: string[]) {
  const map = new Map<string, number>();
  for (const t of tokens) map.set(t, (map.get(t) ?? 0) + 1);
  return map;
}

function loadPassages(filePath: string): Passage[] {
  return JSON.parse(fs.readFileSync(filePath, "utf8"));
}

function buildEmbeddings(passages: Passage[]): Embedding[] {
  return passages.map((p) => ({ id: p.id, vec: termFreq(tokenize(p.text)) }));
}

function cosine(a: Map<string, number>, b: Map<string, number>): number {
  let dot = 0,
    na = 0,
    nb = 0;
  for (const [k, v] of a) {
    na += v * v;
    if (b.has(k)) dot += v * (b.get(k) ?? 0);
  }
  for (const v of b.values()) nb += v * v;
  return dot / (Math.sqrt(na || 1e-9) * Math.sqrt(nb || 1e-9));
}

function topK(query: string, embeddings: Embedding[], k = 5) {
  const qVec = termFreq(tokenize(query));
  const scored = embeddings.map((e) => ({
    id: e.id,
    score: cosine(qVec, e.vec),
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, k);
}

// ---- main ----
const passagesPath = path.join(__dirname, "passages.json");
const passages = loadPassages(passagesPath);
const embeddings = buildEmbeddings(passages);

const q = process.argv.slice(2).join(" ") || "";
if (!q.trim()) {
  console.log("Invalid input | No input");
  process.exit(1);
}

const hits = topK(q, embeddings, 5).filter((h) => h.score >= 0.01);
if (!hits.length) {
  console.log("Geen relevante match gevonden (score < 0.01).");
  process.exit(0);
}

// Highlight simpele woorden uit query
const terms = tokenize(q);
for (const h of hits) {
  const text = passages.find((p) => p.id === h.id)?.text ?? "";
  const highlighted = terms.reduce(
    (t, term) => t.replace(new RegExp(`(${term})`, "ig"), "[$1]"),
    text,
  );
  console.log(`Best match: ${h.id} (score ${h.score.toFixed(3)})`);
  console.log(" ", JSON.stringify({ id: h.id, text: highlighted }, null, 2));
}
