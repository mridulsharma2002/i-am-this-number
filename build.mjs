import { build } from 'esbuild';
import { cpSync, mkdirSync, rmSync } from 'node:fs';
rmSync('dist', { recursive: true, force: true });
mkdirSync('dist', { recursive: true });
await build({ entryPoints: ['src/app.js'], bundle: true, format: 'esm', minify: true, target: 'es2020', outfile: 'dist/app.js', logLevel: 'warning' });
for (const f of ['index.html', 'style.css']) cpSync(f, `dist/${f}`);
cpSync('public', 'dist', { recursive: true });
console.log('built dist/');
