import type { CutKind } from '@/types/api';

/** Every cut kind in display order — the one list each kind picker, filter
 *  and count reads (config.CUT_KINDS on the server). */
export const CUT_KIND_OPTIONS: { kind: CutKind; label: string; badge: string }[] = [
  { kind: 'broadcast', label: 'Broadcast', badge: 'cast' },
  { kind: 'sideline', label: 'Sideline', badge: 'side' },
  { kind: 'baseline', label: 'Baseline', badge: '底線' },
  { kind: 'corner', label: 'Corner', badge: '角落' },
  { kind: 'high', label: 'High', badge: '高處' },
  { kind: 'center', label: 'Center', badge: '中線' },
];
