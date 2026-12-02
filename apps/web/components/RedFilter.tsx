import { redTable } from "@/lib/terminator";

/**
 * SVG filter that turns the camera picture into the T-800's red vision: brightness becomes colour through the
 * mapping measured from the film (see lib/terminator.ts). Used as `filter: url(#t800-red)` in theme.css.
 */
export default function RedFilter() {
  return (
    <svg width="0" height="0" style={{ position: "absolute" }} aria-hidden="true" focusable="false">
      <filter id="t800-red" colorInterpolationFilters="sRGB">
        <feColorMatrix type="matrix" values="0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0.299 0.587 0.114 0 0  0 0 0 1 0" />
        <feComponentTransfer>
          <feFuncR type="table" tableValues={redTable(0)} />
          <feFuncG type="table" tableValues={redTable(1)} />
          <feFuncB type="table" tableValues={redTable(2)} />
        </feComponentTransfer>
      </filter>
    </svg>
  );
}
