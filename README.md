# AI Lab App

A minimal static web app for the 62 AI lab practice problems.

Enter a question number (1–62) and the matching standalone C++ solution is
shown on the page and copied to the clipboard.

**Live app:** deploy `ai-lab-web/` to Vercel (see below).

## Repository layout

```
.
├── q_ans.cpp                 original all-in-one lab source
├── solutions/
│   ├── README.md             index of all 62 questions
│   └── q01.cpp … q62.cpp     standalone, compile-ready solutions
└── ai-lab-web/               static app — deploy this folder
    ├── index.html
    ├── style.css
    ├── app.js
    ├── solutions.js          question titles, statements, and code
    ├── vercel.json
    └── scripts/              optional splitter + problem statements
```

## Deploy to Vercel

The app is fully static. No build step or environment variables are needed.

```powershell
cd ai-lab-web
npx vercel --prod
```

Or drag the `ai-lab-web` folder onto <https://vercel.com/new>.

## Run locally

```powershell
cd ai-lab-web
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
python ai-lab-web\scripts\split_solutions.py
```

This rewrites `solutions/q01.cpp` … `solutions/q62.cpp`,
`solutions/README.md`, and `ai-lab-web/solutions.js`.

## Theme

A minimal dark UI: near-black canvas (`#0b0e13`), cool slate surfaces
(`#111721`), mint accent (`#7ee2a8`), and a blue focus ring (`#7aa2f7`).
No external fonts, images, or libraries.
