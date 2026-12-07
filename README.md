# AI Lab App

A minimal static web app for the 62 AI lab practice problems.

Enter a question number (1–62) and the matching standalone C++ solution is
shown on the page and copied to the clipboard.

The site lives at the **repository root**, so Vercel needs no Root Directory
setting and no build step.

## Repository layout

```
.
├── index.html                web app entry point
├── style.css
├── app.js
├── solutions.js              question titles, statements, and code
├── vercel.json
├── q_ans.cpp                 original all-in-one lab source
├── solutions/
│   ├── README.md             index of all 62 questions
│   └── q01.cpp … q62.cpp     standalone, compile-ready solutions
└── scripts/                  optional splitter + problem statements
```

`scripts/`, `solutions/`, `q_ans.cpp`, and `README.md` are excluded from the
Vercel deployment with `.vercelignore`; the deployed app only needs the five
frontend files above.

## Deploy to Vercel

The app is fully static. No build command, output directory, or environment
variables are needed.

### From GitHub

1. Import this repository on <https://vercel.com/new>.
2. Leave **Root Directory** empty (the repository root).
3. Use framework preset **Other**.
4. Deploy.

> If the project was created earlier with `ai-lab-web` as its Root Directory,
> open **Project Settings → General → Root Directory** and clear it before
> redeploying.

### From the CLI

```powershell
cd F:\AI_Lab
npx vercel --prod
```

## Run locally

```powershell
cd F:\AI_Lab
python -m http.server 4173
```

Then open <http://127.0.0.1:4173>. Deep links work too, for example
`http://127.0.0.1:4173/?q=7`.

## Compile a solution

```powershell
g++ -O2 -std=c++11 solutions\q07.cpp -o q07
.\q07.exe
```

Each file is self-contained: it includes only the shared helpers it needs and
its own `main()`. All 62 files were compiled and executed as a smoke test.

## Regenerate the split files

```powershell
python scripts\split_solutions.py
```

This rewrites `solutions/q01.cpp` … `solutions/q62.cpp`,
`solutions/README.md`, and `solutions.js`.

## Theme

A minimal dark UI: near-black canvas (`#0b0e13`), cool slate surfaces
(`#111721`), mint accent (`#7ee2a8`), and a blue focus ring (`#7aa2f7`).
No external fonts, images, or libraries.
