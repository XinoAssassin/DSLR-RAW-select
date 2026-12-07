import { describe, expect, it } from "vitest";

import {
  computeFocusPeakingMask,
  PeakingColorRgb,
  peakingScratchSize,
  sensitivityToThreshold,
} from "./focusPeaking";

/** An ImageData-shaped RGBA frame from a grey-level function (jsdom has no ImageData). */
function greyImage(w: number, h: number, grey: (x: number, y: number) => number): ImageData {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const p = (y * w + x) * 4;
      const v = grey(x, y);
      data[p] = v;
      data[p + 1] = v;
      data[p + 2] = v;
      data[p + 3] = 255;
    }
  }
  return { width: w, height: h, data, colorSpace: "srgb" } as ImageData;
}

function highlighted(mask: ImageData): number[] {
  const out: number[] = [];
  for (let i = 0; i < mask.width * mask.height; i += 1) {
    if (mask.data[i * 4 + 3]! > 0) out.push(i);
  }
  return out;
}

describe("sensitivityToThreshold", () => {
  it("hits the calibrated anchors", () => {
    expect(sensitivityToThreshold(0)).toBe(240);
    expect(sensitivityToThreshold(55)).toBe(115);
    expect(sensitivityToThreshold(100)).toBe(36);
  });

  it("clamps out-of-range input", () => {
    expect(sensitivityToThreshold(-50)).toBe(240);
    expect(sensitivityToThreshold(250)).toBe(36);
  });

  it("falls back to the default sensitivity for NaN", () => {
    expect(sensitivityToThreshold(Number.NaN)).toBe(115);
  });

  it("strictly decreases as sensitivity rises", () => {
    let prev = Infinity;
    for (let s = 0; s <= 100; s += 5) {
      const t = sensitivityToThreshold(s);
      expect(t).toBeLessThan(prev);
      prev = t;
    }
  });
});

describe("computeFocusPeakingMask", () => {
  it("leaves a flat image fully transparent", () => {
    const mask = computeFocusPeakingMask(greyImage(32, 24, () => 128), {
      color: "red",
      sensitivity: 100,
    });
    expect(mask.width).toBe(32);
    expect(mask.height).toBe(24);
    expect(highlighted(mask)).toHaveLength(0);
    expect(mask.data.every((v) => v === 0)).toBe(true);
  });

  it("marks a sharp vertical step edge in Leica red, and only there", () => {
    const w = 20;
    const h = 10;
    const mask = computeFocusPeakingMask(greyImage(w, h, (x) => (x < 10 ? 0 : 255)), {
      color: "red",
      sensitivity: 55,
    });
    const hits = highlighted(mask);
    // the two columns either side of the step, minus the one-pixel border rows
    expect(hits).toHaveLength(2 * (h - 2));
    for (const i of hits) {
      const x = i % w;
      const y = Math.floor(i / w);
      expect([9, 10]).toContain(x);
      expect(y).toBeGreaterThan(0);
      expect(y).toBeLessThan(h - 1);
      const p = i * 4;
      expect([mask.data[p], mask.data[p + 1], mask.data[p + 2]]).toEqual([255, 42, 60]);
    }
  });

  it("paints the cyan variant with #00e5ff", () => {
    const mask = computeFocusPeakingMask(greyImage(12, 6, (x) => (x < 6 ? 10 : 240)), {
      color: "cyan",
      sensitivity: 55,
    });
    const hits = highlighted(mask);
    expect(hits.length).toBeGreaterThan(0);
    const p = hits[0]! * 4;
    expect([mask.data[p], mask.data[p + 1], mask.data[p + 2]]).toEqual([...PeakingColorRgb.cyan]);
  });

  it("scales alpha with opacity and with how far the edge clears the threshold", () => {
    const step = greyImage(12, 6, (x) => (x < 6 ? 0 : 255));
    const full = computeFocusPeakingMask(step, { color: "red", sensitivity: 55, opacity: 1 });
    const half = computeFocusPeakingMask(step, { color: "red", sensitivity: 55, opacity: 0.5 });
    const i = highlighted(full)[0]!;
    // |gx| = 4 * 255 = 1020, far past twice the threshold: the full peak alpha
    expect(full.data[i * 4 + 3]).toBe(255);
    expect(half.data[i * 4 + 3]).toBe(128);

    // a 40-level step: |gx| = 160, just past the threshold of 115 -> a partial alpha
    const soft = computeFocusPeakingMask(
      greyImage(12, 6, (x) => (x < 6 ? 100 : 140)),
      { color: "red", sensitivity: 55, opacity: 1 },
    );
    const alphas = highlighted(soft).map((j) => soft.data[j * 4 + 3]!);
    expect(alphas.length).toBeGreaterThan(0);
    for (const a of alphas) {
      expect(a).toBeGreaterThan(0.4 * 255 - 1);
      expect(a).toBeLessThan(255);
    }
  });

  it("highlights more of a soft gradient edge as sensitivity rises", () => {
    // a 24 px linear ramp from 40 to 220 with a little texture: weak, widening gradients
    const img = greyImage(64, 16, (x, y) => {
      const ramp = x < 20 ? 40 : x > 44 ? 220 : 40 + ((x - 20) * 180) / 24;
      return Math.round(ramp + ((x * 7 + y * 13) % 5) * 6);
    });
    const counts = [0, 25, 55, 75, 100].map(
      (s) => highlighted(computeFocusPeakingMask(img, { color: "red", sensitivity: s })).length,
    );
    for (let k = 1; k < counts.length; k += 1) {
      expect(counts[k]).toBeGreaterThanOrEqual(counts[k - 1]!);
    }
    expect(counts[counts.length - 1]).toBeGreaterThan(counts[0]!);
  });

  it("returns an empty transparent mask for images under 3 px", () => {
    for (const [w, h] of [
      [2, 2],
      [1, 40],
      [40, 2],
      [0, 0],
    ] as const) {
      const mask = computeFocusPeakingMask(greyImage(w, h, (x) => (x ? 255 : 0)), {
        color: "red",
        sensitivity: 100,
      });
      expect(mask.width).toBe(w);
      expect(mask.height).toBe(h);
      expect(mask.data).toHaveLength(w * h * 4);
      expect(mask.data.every((v) => v === 0)).toBe(true);
    }
  });

  it("ignores the source alpha channel", () => {
    const img = greyImage(12, 6, (x) => (x < 6 ? 0 : 255));
    for (let p = 3; p < img.data.length; p += 4) img.data[p] = 0;
    expect(highlighted(computeFocusPeakingMask(img, { color: "red", sensitivity: 55 })).length)
      .toBeGreaterThan(0);
  });
});

describe("peakingScratchSize", () => {
  it("caps the long side and keeps the aspect ratio", () => {
    expect(peakingScratchSize(2048, 1365)).toEqual({ width: 1024, height: 683 });
    expect(peakingScratchSize(1080, 1616)).toEqual({ width: 684, height: 1024 });
  });

  it("never upscales", () => {
    expect(peakingScratchSize(800, 600)).toEqual({ width: 800, height: 600 });
    expect(peakingScratchSize(4000, 3000, 500)).toEqual({ width: 500, height: 375 });
  });
});
