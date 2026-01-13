import fs from "fs";
import readline from "readline";
import { pipeline } from "@xenova/transformers";

type Vec = number[];
type Passage = { id: string; text: string };
type StoreItem = { id: string; vec: Vec };
type Feedback = { id: string; fb: "good" | "bad"; query: string; ts: number };

const PASSAGES_PATH = "./passages.json";
const VEC_PATH = "./passages.vec.json";
const FEEDBACK_PATH = "./feedback.json";
const MODEL = "Xenova/all-MiniLM-L6-v2";
const TOPK = 5;
const BIAS_STEP = 0.05;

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
  const encoder = await pipeline("feature-extraction", MODEL);
  const r = await encoder(text, { pooling: "mean", normalize: true });
  return Array.from(r.data);
}

function loadJSON<T>(path: string, fallback: T): T {
  if (!fs.existsSync(path)) return fallback;
  return JSON.parse(fs.readFileSync(path, "utf8"));
}
function saveJSON(path: string, data: any) {
  fs.writeFileSync(path, JSON.stringify(data, null, 2));
}

function buildBiasMap(fb: Feedback[]): Map<string, number> {
  const bias = new Map<string, number>();
  for (const f of fb) {
    const delta = f.fb === "good" ? BIAS_STEP : -BIAS_STEP;
    bias.set(f.id, (bias.get(f.id) ?? 0) + delta);
  }
  return bias;
}

async function askRelevant(rl: readline.Interface, hitIdx: number, id: string) {
  return new Promise<"good" | "bad" | null>((resolve) => {
    rl.question(`#${hitIdx + 1} relevant? (y/n/enter=skip): `, (ans) => {
      const a = ans.trim().toLowerCase();
      if (a === "y") return resolve("good");
      if (a === "n") return resolve("bad");
      return resolve(null);
    });
  });
}

(async () => {
  const query = process.argv.slice(2).join(" ");
  if (!query.trim()) {
    console.log('use: ts-node app.ts "input"');
    process.exit(1);
  }

  const passages = loadJSON<Passage[]>(PASSAGES_PATH, []);
  const store = loadJSON<StoreItem[]>(VEC_PATH, []);
  if (!passages.length || !store.length) {
    ("no passages.json or passages.vec.json");
    process.exit(1);
  }

  const fb = loadJSON<Feedback[]>(FEEDBACK_PATH, []);
  const biasMap = buildBiasMap(fb);

  const qvec = await embedOne(query);
  const hits = store
    .map((e) => {
      const base = cosine(qvec, e.vec);
      const bias = biasMap.get(e.id) ?? 0;
      return { id: e.id, score: base * (1 + bias) };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, TOPK);

  if (!hits.length) {
    console.log("No match");
    process.exit(0);
  }

  for (const [i, h] of hits.entries()) {
    const p = passages.find((x) => x.id === h.id);
    console.log(
      `\n#${i + 1} Best match: ${h.id} (score ${h.score.toFixed(3)})`,
    );
    console.log(p?.text);
  }

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  for (const [i, h] of hits.entries()) {
    const resp = await askRelevant(rl, i, h.id);
    if (!resp) continue;
    fb.push({ id: h.id, fb: resp, query, ts: Date.now() });
  }
  rl.close();

  saveJSON(FEEDBACK_PATH, fb);
})();
