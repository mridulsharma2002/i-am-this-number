# I am this number

**Live:** https://number.mridulmerges.ca

Point your camera at your face and watch it turn into numbers:

1. **Pixels.** A 640×480 frame is 921,600 numbers (red, green, blue for every dot). Change the light and nearly all of them change.
2. **Embedding.** A face neural network squeezes that into **128 numbers** that describe your face, not the lighting. Two photos of the same person land close together (distance under 0.6). This is the kind of number list AI systems pass to each other.
3. **Hash.** SHA-256 of those 128 numbers gives **one number**, up to 78 digits. Snap again and the embedding barely moves, but the hash is completely different. Similar in → similar out is AI. Similar in → unrelated out is security.
4. **Lock it.** The number is encrypted for real, twice: **RSA-2048** (Web Crypto, RSA-OAEP) and **ML-KEM-768** (FIPS 203, post-quantum) + AES-GCM. The page shows key sizes and timings measured on your device.

Everything runs in your browser. No uploads, no analytics, no storage. The face model files are served from this site.

## Run it

```bash
npm install
npm run build      # outputs dist/
npx serve dist     # camera needs https or localhost
```

## How it works

| Step | Code |
| --- | --- |
| Face detection + 128-d descriptor | [`@vladmandic/face-api`](https://github.com/vladmandic/face-api): TinyFaceDetector, tiny 68-point landmarks (alignment), dlib's ResNet face recognition model |
| Hash | `crypto.subtle.digest('SHA-256', descriptor.buffer)` → `BigInt` → decimal |
| RSA | `crypto.subtle.generateKey({ name: 'RSA-OAEP', modulusLength: 2048 })` |
| Post-quantum | [`@noble/post-quantum`](https://github.com/paulmillr/noble-post-quantum) `ml_kem768` → shared secret → AES-GCM |

All the logic is in [`src/app.js`](src/app.js).

## Not a security product

This is a learning toy. Don't use a face hash as a password: it changes every snap, and your face isn't a secret.

Built by [Mridul](https://mridulmerges.ca) · MIT license
