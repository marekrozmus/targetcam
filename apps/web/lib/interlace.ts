/**
 * Fake video interlacing: every frame only half of the rows (alternately the even and the odd
 * ones) are replaced, the other rows keep the previous frame. On a still picture you see nothing,
 * on movement you get the comb-like streaks of old interlaced video.
 */
export class Interlacer {
  private parity = 0;
  private masks: [HTMLCanvasElement, HTMLCanvasElement] | null = null;
  private scratch: HTMLCanvasElement | null = null;
  private primed = false; // the target canvas already holds a full picture
  private w = 0;
  private h = 0;

  private ensure(w: number, h: number): void {
    if (this.masks && this.w === w && this.h === h) return;
    this.w = w;
    this.h = h;
    const make = (p: number): HTMLCanvasElement => {
      const c = document.createElement("canvas");
      c.width = w;
      c.height = h;
      const ctx = c.getContext("2d")!;
      ctx.fillStyle = "#000";
      for (let y = p; y < h; y += 2) ctx.fillRect(0, y, w, 1);
      return c;
    };
    this.masks = [make(0), make(1)];
    this.scratch = document.createElement("canvas");
    this.scratch.width = w;
    this.scratch.height = h;
  }

  /** Draw `bmp` onto `canvas`, interlaced or (when `interlaced` is false) as a plain full frame. */
  draw(canvas: HTMLCanvasElement, bmp: ImageBitmap, interlaced: boolean): void {
    if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      this.primed = false;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    if (!interlaced || !this.primed) {
      ctx.drawImage(bmp, 0, 0); // first frame (or filter off): nothing old to keep
      this.primed = interlaced;
      return;
    }
    this.ensure(bmp.width, bmp.height);
    const s = this.scratch!.getContext("2d")!;
    s.globalCompositeOperation = "source-over";
    s.clearRect(0, 0, this.w, this.h);
    s.drawImage(bmp, 0, 0);
    s.globalCompositeOperation = "destination-in"; // keep only this field's rows
    s.drawImage(this.masks![this.parity], 0, 0);
    ctx.drawImage(this.scratch!, 0, 0); // other rows stay as they were
    this.parity ^= 1;
  }
}
