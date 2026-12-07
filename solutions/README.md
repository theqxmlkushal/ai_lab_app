# Split solutions

One standalone, compile-ready C++ file per practice problem.
Each file includes only the shared helpers it needs and its own `main()`.

| Q | File | Topic |
| --- | --- | --- |
| 1 | [`q01.cpp`](q01.cpp) | Ambulance dispatch - A* |
| 2 | [`q02.cpp`](q02.cpp) | Connect-3 - Minimax + Alpha-Beta |
| 3 | [`q03.cpp`](q03.cpp) | Campus evacuation - BFS & DFS |
| 4 | [`q04.cpp`](q04.cpp) | Hospital delivery robot - BFS & DFS |
| 5 | [`q05.cpp`](q05.cpp) | Water supply connectivity - DFS & BFS |
| 6 | [`q06.cpp`](q06.cpp) | Smart city A* + warehouse grid A* |
| 7 | [`q07.cpp`](q07.cpp) | Tourist route - A* |
| 8 | [`q08.cpp`](q08.cpp) | Tourist route - Greedy Best-First |
| 9 | [`q09.cpp`](q09.cpp) | Warehouse robot - Goal Stack Planning |
| 10 | [`q10.cpp`](q10.cpp) | Smart home - Goal Stack Planning |
| 11 | [`q11.cpp`](q11.cpp) | Hospital admission - Goal Stack Planning |
| 12 | [`q12.cpp`](q12.cpp) | Symposium - Partial Order Planning |
| 13 | [`q13.cpp`](q13.cpp) | Tic-Tac-Toe - Minimax |
| 14 | [`q14.cpp`](q14.cpp) | Exam timetable - CSP |
| 15 | [`q15.cpp`](q15.cpp) | Classroom allocation - CSP |
| 16 | [`q16.cpp`](q16.cpp) | Shift scheduling - CSP |
| 17 | [`q17.cpp`](q17.cpp) | Map colouring - CSP |
| 18 | [`q18.cpp`](q18.cpp) | Airline crew assignment - CSP |
| 19 | [`q19.cpp`](q19.cpp) | Job scheduling - CSP |
| 20 | [`q20.cpp`](q20.cpp) | Delivery vehicle assignment - CSP |
| 21 | [`q21.cpp`](q21.cpp) | Project group allocation - CSP |
| 22 | [`q22.cpp`](q22.cpp) | N-Queens - CSP |
| 23 | [`q23.cpp`](q23.cpp) | Delivery route (TSP) - GA |
| 24 | [`q24.cpp`](q24.cpp) | Employee-task assignment - GA |
| 25 | [`q25.cpp`](q25.cpp) | Exam timetable - GA |
| 26 | [`q26.cpp`](q26.cpp) | EV delivery energy - GA |
| 27 | [`q27.cpp`](q27.cpp) | Production scheduling - GA |
| 28 | [`q28.cpp`](q28.cpp) | Cloud task to VM - GA |
| 29 | [`q29.cpp`](q29.cpp) | Traffic signal timing - GA |
| 30 | [`q30.cpp`](q30.cpp) | Economic load dispatch - GA |
| 31 | [`q31.cpp`](q31.cpp) | Network routing - GA |
| 32 | [`q32.cpp`](q32.cpp) | Feature selection - GA |
| 33 | [`q33.cpp`](q33.cpp) | Neural net hyper-parameters - GA |
| 34 | [`q34.cpp`](q34.cpp) | Sensor placement - GA |
| 35 | [`q35.cpp`](q35.cpp) | Traffic signal timing - PSO |
| 36 | [`q36.cpp`](q36.cpp) | EV fleet energy - PSO |
| 37 | [`q37.cpp`](q37.cpp) | Cloud task to VM - PSO |
| 38 | [`q38.cpp`](q38.cpp) | Sensor placement - PSO |
| 39 | [`q39.cpp`](q39.cpp) | Economic load dispatch - PSO |
| 40 | [`q40.cpp`](q40.cpp) | Production allocation - PSO |
| 41 | [`q41.cpp`](q41.cpp) | Water pumping energy - PSO |
| 42 | [`q42.cpp`](q42.cpp) | Solar panel tilt - PSO |
| 43 | [`q43.cpp`](q43.cpp) | Neural net hyper-parameters - PSO |
| 44 | [`q44.cpp`](q44.cpp) | Feature selection - Binary PSO |
| 45 | [`q45.cpp`](q45.cpp) | Network routing - PSO |
| 46 | [`q46.cpp`](q46.cpp) | Image segmentation - PSO (Otsu) |
| 47 | [`q47.cpp`](q47.cpp) | Delivery route (TSP) - ACO |
| 48 | [`q48.cpp`](q48.cpp) | Ambulance route - ACO |
| 49 | [`q49.cpp`](q49.cpp) | Network routing - ACO |
| 50 | [`q50.cpp`](q50.cpp) | Tourist itinerary - ACO |
| 51 | [`q51.cpp`](q51.cpp) | Job sequencing - ACO |
| 52 | [`q52.cpp`](q52.cpp) | Warehouse robot path - ACO |
| 53 | [`q53.cpp`](q53.cpp) | EV route with charging - ACO |
| 54 | [`q54.cpp`](q54.cpp) | Water network design - ACO |
| 55 | [`q55.cpp`](q55.cpp) | Feature selection - ACO |
| 56 | [`q56.cpp`](q56.cpp) | Image segmentation - ACO |
| 57 | [`q57.cpp`](q57.cpp) | Tower placement - ACO |
| 58 | [`q58.cpp`](q58.cpp) | Exam timetable - ACO |
| 59 | [`q59.cpp`](q59.cpp) | Warehouse robot - A* |
| 60 | [`q60.cpp`](q60.cpp) | Warehouse robot - Best First |
| 61 | [`q61.cpp`](q61.cpp) | Timetable - DFS backtracking |
| 62 | [`q62.cpp`](q62.cpp) | Timetable - CSP |

Compile any file with:

```sh
g++ -O2 -std=c++11 q07.cpp -o q07
./q07
```

Regenerate with `python ai-lab-web/scripts/split_solutions.py`.
