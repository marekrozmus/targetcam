/** The 8 expressions the backend reports (friendly names, same order as app/emotion.py LABELS). */
export const EMOTIONS = ["neutral", "happy", "surprised", "sad", "angry", "disgusted", "scared", "smirking"] as const;
export type Emotion = (typeof EMOTIONS)[number];

/** Expression of a face target, from the backend: the most likely one plus the probability of every one. */
export interface EmotionReading {
  label: Emotion;
  score: number; // 0..1
  scores: Record<Emotion, number>;
  raw?: Record<Emotion, number>; // what the model itself said (before sensitivity / calibration)
  calibrated?: boolean; // scores are relative to the user's resting face
}

/** Tongue-in-cheek "HR verdicts" for the demo. Entertainment only. */
export const VERDICTS: Record<Emotion, string> = {
  neutral: "Poker face detected. Strong negotiator, or just thinking about lunch.",
  happy: "Enthusiasm detected. Someone mentioned the free coffee.",
  surprised: "Candidate just heard the salary range.",
  sad: "Candidate learned that “hybrid” means four days in the office.",
  angry: "Candidate was asked: “Where do you see yourself in 5 years?”",
  disgusted: "Candidate tried the office coffee.",
  scared: "Incoming question: “What is your biggest weakness?”",
  smirking: "Unimpressed by “we are like a family here”.",
};

export function verdictFor(label: Emotion): string {
  return VERDICTS[label];
}

/** The `count` most likely expressions, best first. */
export function topEmotions(reading: EmotionReading, count = 4): { label: Emotion; score: number }[] {
  return EMOTIONS.map((label) => ({ label, score: reading.scores[label] ?? 0 }))
    .sort((a, b) => b.score - a.score)
    .slice(0, count);
}
