/** @type {import('next').NextConfig} */
const nextConfig = {
  // A plain static site (apps/web/out): the Python backend serves it, so Node is only needed to build it.
  output: "export",
};
export default nextConfig;
