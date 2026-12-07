/*
 * AI Lab - Practice Problem 52: Warehouse robot path - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q52.cpp -o q52
 * Run     : ./q52          (Windows: q52.exe)
 *
 * Random data uses rand(); rerun for a different sample.
 */

#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <string>
#include <queue>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
using namespace std;

const double INF = 1e18;
const double PI = 3.14159265358979;
bool interactive = false;

double rnd() { return rand() / (RAND_MAX + 1.0); }                    // [0,1)
double rndR(double a, double b) { return a + (b - a) * rnd(); }       // [a,b)
int rndI(int a, int b) { return a + rand() % (b - a + 1); }           // [a,b] inclusive
double gauss() { double u = rnd() + 1e-12, v = rnd(); return sqrt(-2.0 * log(u)) * cos(2 * PI * v); }
double clampD(double x, double lo, double hi) { if (x < lo) return lo; if (x > hi) return hi; return x; }
int roundI(double x) { return (int)floor(x + 0.5); }

string Si(int x) { return to_string(x); }
string Sd(double x, int d = 2) { ostringstream o; o << fixed << setprecision(d) << x; return o.str(); }
string pad(string s, int w) { while ((int)s.size() < w) s += " "; return s; }
void printRow(vector<string> cells, int w = 14) {
    cout << "  ";
    for (size_t i = 0; i < cells.size(); i++) cout << pad(cells[i], w) << " ";
    cout << "\n";
}
void banner(int n, string title) {
    cout << "\n" << string(78, '=') << "\nPROBLEM " << n << ": " << title << "\n" << string(78, '=') << "\n";
}
bool has(vector<string>& v, string s) {
    for (size_t i = 0; i < v.size(); i++) if (v[i] == s) return true;
    return false;
}
// pick index with probability proportional to weights
int pickWeighted(vector<double>& w) {
    double sum = 0;
    for (size_t i = 0; i < w.size(); i++) sum += w[i];
    double r = rnd() * sum, acc = 0;
    for (size_t i = 0; i < w.size(); i++) { acc += w[i]; if (r <= acc) return i; }
    return w.size() - 1;
}

vector<string> WAREHOUSE;
void initWarehouse() {
    WAREHOUSE.clear();
    WAREHOUSE.push_back("S00100");
    WAREHOUSE.push_back("010101");
    WAREHOUSE.push_back("010000");
    WAREHOUSE.push_back("000110");
    WAREHOUSE.push_back("110000");
    WAREHOUSE.push_back("00010G");
}
void showGrid(vector<string>& grid, vector<pair<int, int> >& path) {
    for (size_t r = 0; r < grid.size(); r++) {
        cout << "   ";
        for (size_t c = 0; c < grid[r].size(); c++) {
            char ch = grid[r][c];
            bool onPath = false;
            for (size_t k = 0; k < path.size(); k++) if (path[k].first == (int)r && path[k].second == (int)c) onPath = true;
            if (onPath && ch != 'S' && ch != 'G') cout << "* ";
            else if (ch == '1') cout << "# ";
            else if (ch == '0') cout << ". ";
            else cout << ch << " ";
        }
        cout << "\n";
    }
}
// astar = true -> f = g + h ; astar = false -> greedy best-first f = h.  4-direction moves, Manhattan h.
bool gridSearch(vector<string>& grid, bool astar, bool verbose, vector<pair<int, int> >& path, int& expanded) {
    int R = grid.size(), C = grid[0].size();
    int sr = 0, sc = 0, gr = 0, gc2 = 0;
    for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) {
        if (grid[r][c] == 'S') { sr = r; sc = c; }
        if (grid[r][c] == 'G') { gr = r; gc2 = c; }
    }
    vector<vector<int> > g(R, vector<int>(C, 1000000)), pr(R, vector<int>(C, -1)), pc(R, vector<int>(C, -1));
    vector<vector<bool> > open(R, vector<bool>(C, false)), closed(R, vector<bool>(C, false));
    vector<pair<int, int> > closedList;
    g[sr][sc] = 0; open[sr][sc] = true;
    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    int it = 0;
    while (true) {
        int br = -1, bc = -1, bf = 0, bh = 0;
        for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) {
            if (!open[r][c]) continue;
            int h = abs(r - gr) + abs(c - gc2);
            int f = astar ? g[r][c] + h : h;
            if (br == -1 || f < bf || (f == bf && h < bh)) { br = r; bc = c; bf = f; bh = h; }
        }
        if (br == -1) return false;
        open[br][bc] = false; closed[br][bc] = true; closedList.push_back(make_pair(br, bc)); it++;
        if (br == gr && bc == gc2) {
            if (verbose) cout << "Iteration " << it << ": expand (" << br << "," << bc << ") -> GOAL REACHED  (nodes expanded = " << closedList.size() << ")\n";
            path.clear();
            int r = br, c = bc;
            while (r != -1) { path.push_back(make_pair(r, c)); int r2 = pr[r][c], c2 = pc[r][c]; r = r2; c = c2; }
            reverse(path.begin(), path.end());
            expanded = closedList.size();
            return true;
        }
        for (int d = 0; d < 4; d++) {
            int nr = br + dr[d], nc = bc + dc[d];
            if (nr < 0 || nr >= R || nc < 0 || nc >= C || grid[nr][nc] == '1' || closed[nr][nc]) continue;
            int ng = g[br][bc] + 1;
            if (astar) { if (ng < g[nr][nc]) { g[nr][nc] = ng; pr[nr][nc] = br; pc[nr][nc] = bc; open[nr][nc] = true; } }
            else if (g[nr][nc] == 1000000) { g[nr][nc] = ng; pr[nr][nc] = br; pc[nr][nc] = bc; open[nr][nc] = true; }
        }
        if (verbose) {
            cout << "Iteration " << it << ": expand (" << br << "," << bc << ") g=" << g[br][bc] << " h=" << abs(br - gr) + abs(bc - gc2) << "\n   OPEN  :";
            vector<vector<int> > ol;
            for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) if (open[r][c]) {
                int h = abs(r - gr) + abs(c - gc2);
                vector<int> e; e.push_back(astar ? g[r][c] + h : h); e.push_back(r); e.push_back(c); ol.push_back(e);
            }
            sort(ol.begin(), ol.end());
            for (size_t i = 0; i < ol.size(); i++) cout << " (" << ol[i][1] << "," << ol[i][2] << "):f=" << ol[i][0];
            cout << "\n   CLOSED:";
            for (size_t i = 0; i < closedList.size(); i++) cout << " (" << closedList[i].first << "," << closedList[i].second << ")";
            cout << "\n";
        }
    }
}

void problem52() {
    banner(52, "Warehouse Robot Path Finding - Ant Colony Optimisation (grid)");
    initWarehouse();
    int R = 6, C = 6, sr = 0, sc = 0, gr = 5, gc = 5;
    double tau[36][4];                                                  // pheromone on each (cell, direction)
    for (int i = 0; i < 36; i++) for (int d = 0; d < 4; d++) tau[i][d] = 1;
    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    vector<pair<int, int> > best;
    for (int it = 0; it < 60; it++) {
        vector<vector<pair<int, int> > > found;
        for (int a = 0; a < 30; a++) {
            vector<pair<int, int> > path; path.push_back(make_pair(sr, sc));
            bool vis[6][6] = {{false}}; vis[sr][sc] = true;
            int r = sr, c = sc; bool dead = false;
            while (r != gr || c != gc) {
                vector<int> dirs; vector<double> w;
                for (int d = 0; d < 4; d++) {
                    int nr = r + dr[d], nc = c + dc[d];
                    if (nr < 0 || nr >= R || nc < 0 || nc >= C || WAREHOUSE[nr][nc] == '1' || vis[nr][nc]) continue;
                    double h = 1.0 / (1 + abs(nr - gr) + abs(nc - gc));        // closer to goal = more attractive
                    dirs.push_back(d); w.push_back(tau[r * 6 + c][d] * pow(h, 4));
                }
                if (dirs.empty()) { dead = true; break; }
                int d = dirs[pickWeighted(w)];
                r += dr[d]; c += dc[d]; path.push_back(make_pair(r, c)); vis[r][c] = true;
            }
            if (dead) continue;
            found.push_back(path);
            if (best.empty() || path.size() < best.size()) best = path;
        }
        for (int i = 0; i < 36; i++) for (int d = 0; d < 4; d++) tau[i][d] *= 0.7;
        if (!best.empty()) found.push_back(best);
        for (size_t p = 0; p < found.size(); p++)
            for (size_t k = 0; k + 1 < found[p].size(); k++) {
                int r = found[p][k].first, c = found[p][k].second;
                for (int d = 0; d < 4; d++) if (r + dr[d] == found[p][k + 1].first && c + dc[d] == found[p][k + 1].second) tau[r * 6 + c][d] += 10.0 / found[p].size();
            }
    }
    vector<pair<int, int> > none;
    cout << "Grid (S start, G goal, # obstacle):\n"; showGrid(WAREHOUSE, none);
    cout << "\nACO path (" << best.size() - 1 << " moves):\n"; showGrid(WAREHOUSE, best);
    vector<pair<int, int> > ap; int ex;
    gridSearch(WAREHOUSE, true, false, ap, ex);
    cout << "A* reference length: " << ap.size() - 1 << " moves\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem52();
    return 0;
}
