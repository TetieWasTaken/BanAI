import { normalize } from "./utils/text";

type Hit = { id: string; text: string; score: number };

export function searchPassages(
  query: string,
  idx: any,
  topK = 5,
  minScore = 0.35,
): Hit[] {
  const q = normalize(query);
  const hits: Hit[] = idx.query(q, topK); // jouw bestaande index-aanroep
  const filtered = hits.filter((h) => h.score >= minScore);
  return filtered;
}
