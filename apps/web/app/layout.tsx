import type { Metadata } from "next";
import "./globals.css";
import "./theme.css";
import Clock from "@/components/Clock";

export const metadata: Metadata = {
  title: "Targetcam",
  description: "Live thermal viewer for the InfiRay P2 Pro",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="header">
          <span className="logo" />
          Targetcam
          <small>thermal · targeting system</small>
          <span className="spacer" />
          <Clock />
        </header>
        {children}
      </body>
    </html>
  );
}
