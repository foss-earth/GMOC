import { copyFileSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(fileURLToPath(new URL("..", import.meta.url)));
mkdirSync(path.join(root, "dist", "panel"), { recursive: true });
copyFileSync(
  path.join(root, "src", "panel", "panel.css"),
  path.join(root, "dist", "panel", "panel.css"),
);
