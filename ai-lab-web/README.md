# AI Lab · C++ Solutions

A tiny static site for the 62 AI lab practice problems.

Type a question number (1–62), press **Get code**, and the matching standalone
C++ solution is copied to the clipboard. The code is also shown on the page,
with the problem statement available in a collapsible section.

## Layout

```
F:\AI_Lab
├─ q_ans.cpp                 original all-in-one source
├─ solutions\                split, compile-ready files
│  ├─ q01.cpp
│  ├─ q02.cpp
│  └─ ... q62.cpp
└─ ai-lab-web\               <- deploy this folder to Vercel
   ├─ index.html
   ├─ style.css
   ├─ app.js
   ├─ solutions.js           generated: metadata + code for all 62
   ├─ vercel.json
   └─ scripts\split_solutions.py
```

## Deploy to Vercel

From `F:\AI_Lab\ai-lab-web`:

```powershell
npx vercel          # preview deployment
npx vercel --prod   # production deployment
```

Or drag the `ai-lab-web` folder onto <https://vercel.com/new>. No build step,
framework preset, or environment variables are needed — it is a static site.

## Regenerate the split files

If `q_ans.cpp` changes, rerun:

```powershell
python ai-lab-web\scripts\split_solutions.py
```

This rewrites `solutions\q01.cpp` … `q62.cpp` and `ai-lab-web\solutions.js`.
Each `.cpp` file is self-contained (shared helpers are included only where
needed) and has its own `main()`.

Compile any of them with:

```powershell
g++ -O2 -std=c++11 solutions\q07.cpp -o q07
```

## Theme

The UI uses a deliberately minimal dark palette:

| Token | Colour | Use |
| --- | --- | --- |
| Canvas | `#0b0e13` | page background |
| Surface | `#111721` | input / cards |
| Code surface | `#090d12` | code block |
| Border | `#1e2733` | hairlines |
| Text | `#e6edf3` | headings, code |
| Muted | `#8b98a9` | labels, hints |
| Accent | `#7ee2a8` (mint) | primary action, success |
| Focus | `#7aa2f7` (blue) | keyboard focus ring |

Mint on near-black keeps the single action obvious without making the page
feel like a dashboard. A faint radial glow and grid texture add depth; there
are no external fonts, images, or libraries.
