import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AeroPHM Monitor — Aerospace Predictive Maintenance",
  description:
    "Real-time Remaining Useful Life (RUL) estimation for NASA CMAPSS FD001 turbofan engines.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased bg-slate-50 text-slate-900 font-sans">
        {children}
      </body>
    </html>
  );
}
