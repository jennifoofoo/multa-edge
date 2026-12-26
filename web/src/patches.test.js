import { describe, expect, it } from "vitest";
import {
  closestSimilarities,
  highlightAlpha,
  hottestPatch,
  MIN_REFS,
  PATCHES,
  patchDistances,
} from "./patches.js";

const DIM = 8;

function photo(seed) {
  let state = seed;
  const next = () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648 - 0.5;
  };
  const feats = new Float32Array(PATCHES * DIM);
  for (let p = 0; p < PATCHES; p++) {
    const v = Array.from({ length: DIM }, next);
    const norm = Math.hypot(...v);
    v.forEach((x, d) => {
      feats[p * DIM + d] = x / norm;
    });
  }
  return feats;
}

const refs = [1, 2, 3, 4, 5, 6].map(photo);
const similarities = (test, bank) => bank.map((r) => closestSimilarities(test, r, DIM));

describe("patch distances", () => {
  it("match a plain nearest-patch search over all photos", () => {
    const test = photo(99);
    const dists = patchDistances(similarities(test, refs));
    for (const p of [0, 1, 500, PATCHES - 1]) {
      let best = -1;
      for (const ref of refs) {
        for (let b = 0; b < PATCHES; b++) {
          let dot = 0;
          for (let d = 0; d < DIM; d++) dot += test[p * DIM + d] * ref[b * DIM + d];
          best = Math.max(best, dot);
        }
      }
      expect(dists[p]).toBeCloseTo(1 - best, 5);
    }
  });

  it("are close to 0 for a photo that is also a reference", () => {
    expect(Math.max(...patchDistances(similarities(refs[2], refs)))).toBeLessThan(1e-5);
  });

  it("change when the matching reference is removed", () => {
    const sims = similarities(refs[2], refs);
    expect(Math.max(...patchDistances(sims.filter((_, i) => i !== 2)))).toBeGreaterThan(0.01);
  });

  it("give no result with too few photos", () => {
    const sims = similarities(photo(99), refs);
    expect(patchDistances(sims.slice(0, MIN_REFS - 1))).toBeNull();
    expect(patchDistances(sims.slice(0, MIN_REFS))).not.toBeNull();
  });

  it("locate the hottest patch", () => {
    const dists = new Float32Array(PATCHES).fill(0.02);
    dists[321] = 0.4;
    expect(hottestPatch(dists)).toBe(321);
  });
});

describe("highlight", () => {
  // Peak distances of the bundled example photos
  it("stays pale for intact photos and is strong for damaged ones", () => {
    for (const peak of [0.096, 0.162, 0.169]) expect(highlightAlpha(peak)).toBeLessThan(0.25);
    for (const peak of [0.368, 0.413, 0.481]) expect(highlightAlpha(peak)).toBeCloseTo(0.72);
  });

  it("is invisible for ordinary patches", () => {
    expect(highlightAlpha(0.05)).toBe(0);
  });
});
