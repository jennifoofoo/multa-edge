export const GRID = 32;
export const PATCHES = GRID * GRID;
export const MIN_REFS = 5;
export const MAX_REFS = 10;

// Fixed distance scale from the VisA validation photos: 99% of intact patches are below about 0.1,
// and nine in ten intact photos stay below about 0.2 at their most unusual patch
const VISIBLE_FROM = 0.1;
const FULL_FROM = 0.25;
const MAX_ALPHA = 0.72;

// Cosine similarity of each test patch to its closest patch in one reference photo
export function closestSimilarities(test, ref, dim) {
  const best = new Float32Array(PATCHES).fill(-1);
  const refEnd = PATCHES * dim;
  for (let p = 0; p < PATCHES; p++) {
    const t = p * dim;
    let top = -1;
    // Four reference patches at a time for speed
    for (let b0 = 0; b0 < refEnd; b0 += 4 * dim) {
      const b1 = b0 + dim;
      const b2 = b1 + dim;
      const b3 = b2 + dim;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      for (let d = 0; d < dim; d++) {
        const v = test[t + d];
        s0 += v * ref[b0 + d];
        s1 += v * ref[b1 + d];
        s2 += v * ref[b2 + d];
        s3 += v * ref[b3 + d];
      }
      if (s0 > top) top = s0;
      if (s1 > top) top = s1;
      if (s2 > top) top = s2;
      if (s3 > top) top = s3;
    }
    best[p] = top;
  }
  return best;
}

// Distance to the closest reference patch, null with fewer than MIN_REFS photos
export function patchDistances(similarities) {
  if (similarities.length < MIN_REFS) return null;
  const dists = new Float32Array(PATCHES);
  for (let p = 0; p < PATCHES; p++) {
    let top = -1;
    for (const s of similarities) if (s[p] > top) top = s[p];
    dists[p] = Math.max(0, 1 - top);
  }
  return dists;
}

export function hottestPatch(dists) {
  let hot = 0;
  for (let p = 1; p < dists.length; p++) if (dists[p] > dists[hot]) hot = p;
  return hot;
}

export function highlightStrength(distance) {
  return Math.max(0, Math.min(1, (distance - VISIBLE_FROM) / (FULL_FROM - VISIBLE_FROM)));
}

export function highlightAlpha(distance) {
  return highlightStrength(distance) ** 1.6 * MAX_ALPHA;
}
