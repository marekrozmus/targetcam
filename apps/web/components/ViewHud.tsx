/** Small readout in the top-left corner of a video frame: a LIVE dot and a few facts about the picture. */
export default function ViewHud({ items, live = true }: { items: (string | null | undefined | false)[]; live?: boolean }) {
  return (
    <div className="view-hud">
      {live && <span className="live">live</span>}
      {items.filter(Boolean).map((t) => (
        <span key={String(t)}>{t}</span>
      ))}
    </div>
  );
}
