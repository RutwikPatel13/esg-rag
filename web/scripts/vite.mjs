#!/usr/bin/env node
// Runs vite or vitest from a '#'-free path.
//
// The repo lives under ".../#RA/...". Vite treats '#' in a file path as the
// start of a URL fragment, so it can neither serve nor build from there (it
// warns, then fails to resolve /src/main.tsx). This script points a symlink in
// the OS temp dir at web/ and runs the tool through it, with Node and Vite both
// told to keep symlinked paths instead of resolving back to the real one.
//
//   node scripts/vite.mjs vite [args]     node scripts/vite.mjs vitest [args]
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { lstatSync, readlinkSync, symlinkSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const webDir = dirname(dirname(fileURLToPath(import.meta.url)));
const [tool = 'vite', ...args] = process.argv.slice(2);
const bins = { vite: 'node_modules/vite/bin/vite.js', vitest: 'node_modules/vitest/vitest.mjs' };
if (!bins[tool]) {
  console.error(`usage: node scripts/vite.mjs <vite|vitest> [args]`);
  process.exit(2);
}

let root = webDir;
if (webDir.includes('#')) {
  root = join(tmpdir(), `esg-rag-web-${createHash('sha1').update(webDir).digest('hex').slice(0, 8)}`);
  let ok = false;
  try {
    ok = lstatSync(root).isSymbolicLink() && readlinkSync(root) === webDir;
    if (!ok) unlinkSync(root);
  } catch {
    /* no link yet */
  }
  if (!ok) symlinkSync(webDir, root, 'dir');
}

const child = spawn(
  process.execPath,
  ['--preserve-symlinks', '--preserve-symlinks-main', join(root, bins[tool]), ...args, '--config', join(root, 'vite.config.ts')],
  { cwd: root, stdio: 'inherit', env: { ...process.env, ESG_WEB_ROOT: root } },
);
child.on('exit', (code, signal) => (signal ? process.kill(process.pid, signal) : process.exit(code ?? 1)));
for (const s of ['SIGINT', 'SIGTERM']) process.on(s, () => child.kill(s));
