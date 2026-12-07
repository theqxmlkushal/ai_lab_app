/*
 * AI Lab - Practice Problem 6: Smart city A* + warehouse grid A*
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q06.cpp -o q06
 * Run     : ./q06          (Windows: q06.exe)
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

struct Graph {
    vector<string> names;
    map<string, int> id;
    vector<vector<pair<int, double> > > adj;     // adj[u] = list of (v, weight)
    int node(string s) {
        if (id.count(s) == 0) {
            id[s] = names.size();
            names.push_back(s);
            adj.push_back(vector<pair<int, double> >());
        }
        return id[s];
    }
    void edge(string a, string b, double w) {    // undirected edge
        int u = node(a), v = node(b);
        adj[u].push_back(make_pair(v, w));
        adj[v].push_back(make_pair(u, w));
    }
    int n() { return names.size(); }
    void sortAdj() {                             // neighbours in alphabetical order
        for (int u = 0; u < n(); u++)
            for (size_t i = 0; i < adj[u].size(); i++)
                for (size_t j = i + 1; j < adj[u].size(); j++)
                    if (names[adj[u][j].first] < names[adj[u][i].first]) swap(adj[u][i], adj[u][j]);
    }
    double w(int u, int v) {
        for (size_t i = 0; i < adj[u].size(); i++) if (adj[u][i].first == v) return adj[u][i].second;
        return INF;
    }
};

string pathStr(Graph& g, vector<int>& p) {
    string s = "";
    for (size_t i = 0; i < p.size(); i++) { if (i) s += " -> "; s += g.names[p[i]]; }
    return s;
}
double pathCost(Graph& g, vector<int>& p) {
    double c = 0;
    for (size_t i = 0; i + 1 < p.size(); i++) c += g.w(p[i], p[i + 1]);
    return c;
}

void showOpen(Graph& g, vector<double>& gc, vector<double>& h, vector<bool>& open, bool useG) {
    vector<int> ids;
    for (int i = 0; i < g.n(); i++) if (open[i]) ids.push_back(i);
    for (size_t i = 1; i < ids.size(); i++) {
        int key = ids[i]; int j = i - 1;
        double fk = (useG ? gc[key] : 0) + h[key];
        while (j >= 0) {
            double fj = (useG ? gc[ids[j]] : 0) + h[ids[j]];
            if (fj > fk + 1e-9 || (fabs(fj - fk) < 1e-9 && g.names[ids[j]] > g.names[key])) { ids[j + 1] = ids[j]; j--; }
            else break;
        }
        ids[j + 1] = key;
    }
    cout << "[";
    for (size_t i = 0; i < ids.size(); i++) {
        int x = ids[i];
        if (i) cout << ", ";
        cout << g.names[x];
        if (useG) cout << "(g=" << gc[x] << ",h=" << h[x] << ",f=" << gc[x] + h[x] << ")";
        else cout << "(h=" << h[x] << ")";
    }
    cout << "]";
}

// A*  (useG = true)   or   Greedy Best-First (useG = false). Prints OPEN/CLOSED each iteration.
bool bestFirst(Graph& g, vector<double>& h, int s, int t, bool useG, vector<int>& path, double& cost) {
    int n = g.n();
    vector<double> gc(n, INF);
    vector<int> par(n, -1);
    vector<bool> open(n, false), closed(n, false);
    vector<int> closedList;
    gc[s] = 0; open[s] = true;
    int it = 0;
    cout << "Initial   OPEN: "; showOpen(g, gc, h, open, useG); cout << "\n          CLOSED: []\n";
    while (true) {
        int u = -1;
        for (int i = 0; i < n; i++) {
            if (!open[i]) continue;
            double fi = (useG ? gc[i] : 0) + h[i];
            double fu = (u == -1) ? 0 : (useG ? gc[u] : 0) + h[u];
            if (u == -1 || fi < fu - 1e-9 || (fabs(fi - fu) < 1e-9 && g.names[i] < g.names[u])) u = i;
        }
        if (u == -1) return false;
        open[u] = false; closed[u] = true; closedList.push_back(u); it++;
        cout << "Iteration " << it << ": expand " << g.names[u] << " (g=" << gc[u] << ", h=" << h[u] << ")";
        if (u == t) {
            cout << "  -> GOAL REACHED\n";
            path.clear();
            for (int x = t; x != -1; x = par[x]) path.push_back(x);
            reverse(path.begin(), path.end());
            cost = pathCost(g, path);
            return true;
        }
        cout << "\n";
        for (size_t k = 0; k < g.adj[u].size(); k++) {
            int v = g.adj[u][k].first; double w = g.adj[u][k].second;
            if (useG) {
                if (gc[u] + w < gc[v] - 1e-9) { gc[v] = gc[u] + w; par[v] = u; open[v] = true; closed[v] = false; }
            } else if (!open[v] && !closed[v]) { gc[v] = gc[u] + w; par[v] = u; open[v] = true; }
        }
        cout << "          OPEN  : "; showOpen(g, gc, h, open, useG); cout << "\n";
        cout << "          CLOSED: [";
        for (size_t i = 0; i < closedList.size(); i++) cout << (i ? ", " : "") << g.names[closedList[i]];
        cout << "]\n";
    }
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

void problem6() {
    banner(6, "Smart City Navigation with A* (open/closed lists) + Warehouse Robot A* on a grid");
    cout << "--- Part (a): smart city road network ---\n";
    string r[9][2] = {{"S", "A"}, {"S", "B"}, {"A", "C"}, {"A", "D"}, {"B", "D"}, {"B", "E"}, {"C", "G"}, {"D", "G"}, {"E", "G"}};
    double w[9] = {4, 3, 5, 10, 7, 6, 6, 3, 5};
    Graph g;
    for (int i = 0; i < 9; i++) g.edge(r[i][0], r[i][1], w[i]);
    g.sortAdj();
    vector<double> h(g.n());
    h[g.id["S"]] = 10; h[g.id["A"]] = 9; h[g.id["B"]] = 8; h[g.id["C"]] = 6; h[g.id["D"]] = 3; h[g.id["E"]] = 4; h[g.id["G"]] = 0;
    vector<int> path; double cost;
    bestFirst(g, h, g.id["S"], g.id["G"], true, path, cost);
    cout << "\nOptimal route: " << pathStr(g, path) << "   total distance = " << cost << "\n";

    cout << "\n--- Part (b): warehouse robot (A*, Manhattan heuristic) ---\n";
    initWarehouse();
    vector<pair<int, int> > none;
    cout << "Warehouse grid (S start, G goal, # obstacle):\n"; showGrid(WAREHOUSE, none);
    vector<pair<int, int> > p; int ex;
    gridSearch(WAREHOUSE, true, true, p, ex);
    cout << "\nOptimal path (" << p.size() - 1 << " moves)\n";
    showGrid(WAREHOUSE, p);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem6();
    return 0;
}
