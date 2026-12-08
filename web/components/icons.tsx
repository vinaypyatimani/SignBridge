// Minimal line icons (24px grid, 1.75 stroke, currentColor). Decorative: label the button, not the icon.
import type { SVGProps } from "react";

function Icon({ children, ...rest }: SVGProps<SVGSVGElement>) {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden focusable="false" {...rest}>
      {children}
    </svg>
  );
}

export const SendIcon = () => <Icon><path d="M5 12h14M13 6l6 6-6 6" /></Icon>;
export const FlipIcon = () => (
  <Icon><path d="M4 12a8 8 0 0 1 14-5.3M20 12a8 8 0 0 1-14 5.3" /><path d="M18 3v4h-4M6 21v-4h4" /></Icon>
);
export const ReplayIcon = () => <Icon><path d="M4 12a8 8 0 1 0 2.4-5.7" /><path d="M4 4v4h4" /></Icon>;
export const CameraIcon = () => (
  <Icon><rect x="3" y="6" width="13" height="12" rx="2.5" /><path d="m16 10 5-3v10l-5-3" /></Icon>
);
export const CloseIcon = () => <Icon><path d="M6 6l12 12M18 6 6 18" /></Icon>;
export const ArrowsIcon = () => <Icon><path d="M7 8h12l-3-3M17 16H5l3 3" /></Icon>;
