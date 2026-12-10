// Inline stroke icons; they inherit currentColor so they theme with the text.

type P = { size?: number };

const svg = (size: number, strokeWidth = 1.8) => ({
  width: size,
  height: size,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  focusable: false,
});

export const ThumbUp = ({ size = 18 }: P) => (
  <svg {...svg(size)}>
    <path d="M7 10v11H3V10h4Zm0 0 4-8a2.5 2.5 0 0 1 3 2.6L13.4 9H19a2 2 0 0 1 2 2.3l-1.3 8A2 2 0 0 1 17.7 21H7" />
  </svg>
);

export const ThumbDown = ({ size = 18 }: P) => (
  <svg {...svg(size)}>
    <path d="M17 14V3h4v11h-4Zm0 0-4 8a2.5 2.5 0 0 1-3-2.6l.6-4.4H5a2 2 0 0 1-2-2.3l1.3-8A2 2 0 0 1 6.3 3H17" />
  </svg>
);

export const Close = ({ size = 14 }: P) => (
  <svg {...svg(size, 2)}>
    <path d="M6 6l12 12M18 6 6 18" />
  </svg>
);

export const ArrowUpRight = ({ size = 14 }: P) => (
  <svg {...svg(size, 2)}>
    <path d="M7 17 17 7M8 7h9v9" />
  </svg>
);

export const Plus = ({ size = 14 }: P) => (
  <svg {...svg(size, 2)}>
    <path d="M12 5v14M5 12h14" />
  </svg>
);

export const Chevron = ({ size = 14 }: P) => (
  <svg {...svg(size, 2)}>
    <path d="m6 9 6 6 6-6" />
  </svg>
);

export const SearchOff = ({ size = 22 }: P) => (
  <svg {...svg(size)}>
    <circle cx="10.5" cy="10.5" r="6.5" />
    <path d="m20 20-4.9-4.9M8 8.5l5 5M13 8.5l-5 5" />
  </svg>
);

export const StopSquare = ({ size = 12 }: P) => (
  <svg width={size} height={size} viewBox="0 0 12 12" aria-hidden focusable={false}>
    <rect x="1" y="1" width="10" height="10" rx="2" fill="currentColor" />
  </svg>
);
