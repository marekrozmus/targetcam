import { label4, meshKind, meshPaths, outlineMesh, pad } from "@/lib/terminator";
import type { ScanItem, ScanResult } from "@/lib/types";

/** A found item, selected like in the film: a wireframe mesh over it (a globe for faces, a lattice otherwise). */
export default function WireMesh({ item, index, result }: { item: ScanItem; index: number; result: ScanResult }) {
  // When the scan cut the object out of its box, the mesh wraps that outline; otherwise it fills the rectangle.
  const cut = item.outline && item.outline.length >= 3 ? outlineMesh(item.outline) : null;
  const shape = cut && cut.paths.length > 0 ? cut : null;
  const box = shape ? shape.box : item;
  const paths = shape ? shape.paths : meshPaths(meshKind(item.label));
  return (
    <div
      className={`scan-mesh${index === 0 ? " primary" : ""}${shape ? " cut" : ""}`}
      style={{
        left: `${(box.x / result.width) * 100}%`,
        top: `${(box.y / result.height) * 100}%`,
        width: `${(box.w / result.width) * 100}%`,
        height: `${(box.h / result.height) * 100}%`,
        animationDelay: `${index * 160}ms`,
      }}
    >
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        {paths.map((d, i) => (
          <path key={i} d={d} />
        ))}
      </svg>
      <span className="scan-tag">
        {pad(index + 1, 2)} {label4(item.label)} {pad(item.score * 100, 2)}
      </span>
    </div>
  );
}
