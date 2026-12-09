import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

// These three bases support URL parsing when React Router has no browser origin.
function routerParsingOrigin(): Plugin {
  let patched = false;
  return {
    name: "router-parsing-origin",
    apply: "build",
    enforce: "pre",
    transform(code, id) {
      if (!id.includes("/node_modules/react-router/dist/") || !id.endsWith(".mjs")) return;
      const match = code.match(/function createBrowserURLImpl\([^\n]*\) \{\s*let base = ("[^"]+");/);
      if (!match) return;
      const origin = match[1];
      const sites = [
        `let base = ${origin};`,
        `new URL(createHref2(to), ${origin})`,
        `new URL(href, ${origin})`
      ];
      for (const site of sites) {
        if (code.split(site).length !== 2) this.error("Review the React Router URL parsing sites.");
        code = code.replace(site, site.replace(origin, '"http://router.invalid"'));
      }
      patched = true;
      return code;
    },
    generateBundle() {
      if (!patched) this.error("Review the installed React Router URL parser before building.");
    }
  };
}

export default defineConfig(({ command, mode, isPreview }) => {
  const { KNOW_SURGERY_API_URL: apiUrl } = loadEnv(mode, ".", "KNOW_SURGERY_");
  if (command === "serve" && mode !== "test" && !isPreview && !apiUrl) {
    throw new Error("Set KNOW_SURGERY_API_URL to the backend URL before running the dev server.");
  }
  return {
    plugins: [react(), routerParsingOrigin()],
    server: { port: 5173, proxy: apiUrl ? { "/api": apiUrl } : undefined },
    build: { target: "es2022", sourcemap: false, license: { fileName: "licenses.md" } }
  };
});
