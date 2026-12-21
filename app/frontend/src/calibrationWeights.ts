import type { CalibrationWeights } from './types';

export const WEIGHT_LABELS: Record<keyof CalibrationWeights, string> = {
  quality: 'Calidad',
  latency: 'Latencia',
  cost: 'Coste',
  privacy: 'Privacidad',
  stability: 'Estabilidad',
};
export const WEIGHT_KEYS = Object.keys(WEIGHT_LABELS) as Array<keyof CalibrationWeights>;

// Normalize the five priorities the same way as CalibrationWeights.normalized.
export function savedWeightLabels(weights: unknown) {
  if (!weights || typeof weights !== 'object') return null;
  const values = weights as CalibrationWeights;
  if (WEIGHT_KEYS.some(key => !Number.isFinite(values[key]) || values[key] < 0)) return null;
  const total = WEIGHT_KEYS.reduce((sum, key) => sum + values[key], 0);
  if (!total || !Number.isFinite(total)) return null;
  const labels = { ...WEIGHT_LABELS };
  for (const key of WEIGHT_KEYS) {
    const points = (values[key] / total * 100).toLocaleString('es-ES', { maximumFractionDigits: 2 });
    labels[key] = `${labels[key]} (${points} %)`;
  }
  return labels;
}
