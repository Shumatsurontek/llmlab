import type { Metadata } from "next";
import { Shell } from "@/components/shell";
import { StudioProvider } from "@/lib/studio-context";
import { TalkProvider } from "@/lib/talk";
import { THEME_SCRIPT } from "@/lib/theme";
import "./globals.css";

export const metadata: Metadata = { title: "Studio", description: "Fine-tune a small model from your Mac", icons: { icon: "/icon.svg" } };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} /></head>
      <body><StudioProvider><TalkProvider><Shell>{children}</Shell></TalkProvider></StudioProvider></body>
    </html>
  );
}
