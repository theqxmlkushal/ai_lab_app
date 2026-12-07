/*
 * AI LAB - SOLUTIONS TO ALL 62 PRACTICE PROBLEMS (simple C++ version)
 * ---------------------------------------------------------------
 * Compile :  g++ -O2 -std=c++11 AI_Lab_All_Solutions.cpp -o ailab
 * Run     :  ./ailab        (shows a menu; enter a problem number, 0 = run all, -1 = quit)
 *
 * Only basic headers are used (iostream, vector, string, map, set, queue, algorithm, cmath).
 * No plots, no numpy, no sklearn. Random data is generated with rand().
 * Sample data is defined at the top of each problem - replace it with your lab data.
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

// ===================================================================
//                          COMMON HELPERS
// ===================================================================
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

// ===================================================================
//                       GRAPH + SEARCH ALGORITHMS
// ===================================================================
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

// BFS: returns path s->t (empty if none); 'order' = visit order. t = -1 -> full traversal
vector<int> bfsPath(Graph& g, int s, int t, vector<int>& order) {
    int n = g.n();
    vector<int> par(n, -2);
    queue<int> q;
    q.push(s); par[s] = -1;
    while (!q.empty()) {
        int u = q.front(); q.pop();
        order.push_back(u);
        if (u == t) break;
        for (size_t i = 0; i < g.adj[u].size(); i++) {
            int v = g.adj[u][i].first;
            if (par[v] == -2) { par[v] = u; q.push(v); }
        }
    }
    vector<int> path;
    if (t >= 0 && par[t] != -2) {
        for (int x = t; x != -1; x = par[x]) path.push_back(x);
        reverse(path.begin(), path.end());
    }
    return path;
}

bool dfsRec(Graph& g, int u, int p, int t, vector<int>& par, vector<int>& order) {
    par[u] = p;
    order.push_back(u);
    if (u == t) return true;
    for (size_t i = 0; i < g.adj[u].size(); i++) {
        int v = g.adj[u][i].first;
        if (par[v] == -2 && dfsRec(g, v, u, t, par, order)) return true;
    }
    return false;
}
vector<int> dfsPath(Graph& g, int s, int t, vector<int>& order) {
    vector<int> par(g.n(), -2);
    dfsRec(g, s, -1, t, par, order);
    vector<int> path;
    if (t >= 0 && par[t] != -2) {
        for (int x = t; x != -1; x = par[x]) path.push_back(x);
        reverse(path.begin(), path.end());
    }
    return path;
}

void compareBfsDfs(Graph& g, string s, string t, vector<int>& bp, vector<int>& dp) {
    int S = g.id[s], T = g.id[t];
    vector<int> bo, dpo;
    bp = bfsPath(g, S, T, bo);
    dp = dfsPath(g, S, T, dpo);
    for (int k = 0; k < 2; k++) {
        vector<int>& p = (k == 0) ? bp : dp;
        vector<int>& o = (k == 0) ? bo : dpo;
        cout << "\n" << (k == 0 ? "BFS" : "DFS") << "\n";
        cout << "  Visited sequence : " << pathStr(g, o) << "\n";
        cout << "  Path found       : " << (p.empty() ? "NO PATH" : pathStr(g, p)) << "\n";
        cout << "  Edges in path    : " << (p.empty() ? 0 : (int)p.size() - 1) << "\n";
        cout << "  Nodes explored   : " << o.size() << "\n";
    }
    if (!bp.empty() && !dp.empty()) {
        cout << "\nComparison:\n  BFS path edges = " << bp.size() - 1 << ", DFS path edges = " << dp.size() - 1 << "\n";
        if (bp.size() < dp.size()) cout << "  -> BFS found the shorter path (BFS always gives the fewest edges).\n";
        else cout << "  -> Same number of edges (BFS is still guaranteed minimal).\n";
        cout << "  Nodes explored: BFS = " << bo.size() << ", DFS = " << dpo.size() << "\n";
    }
}

// Dijkstra (simple O(n^2)) - used as a reference answer
double dijkstra(Graph& g, int s, int t, vector<int>& path) {
    int n = g.n();
    vector<double> d(n, INF);
    vector<int> par(n, -1);
    vector<bool> done(n, false);
    d[s] = 0;
    for (int it = 0; it < n; it++) {
        int u = -1;
        for (int i = 0; i < n; i++) if (!done[i] && d[i] < INF && (u == -1 || d[i] < d[u])) u = i;
        if (u == -1) break;
        done[u] = true;
        for (size_t k = 0; k < g.adj[u].size(); k++) {
            int v = g.adj[u][k].first; double w = g.adj[u][k].second;
            if (d[u] + w < d[v]) { d[v] = d[u] + w; par[v] = u; }
        }
    }
    path.clear();
    if (d[t] >= INF) return INF;
    for (int x = t; x != -1; x = par[x]) path.push_back(x);
    reverse(path.begin(), path.end());
    return d[t];
}

// print OPEN list sorted by f (ties: name)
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

// ---------------------------- grid search ------------------------------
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

// ===================================================================
// PROBLEM 1: Emergency Ambulance Dispatch using A*
// ===================================================================
void problem1() {
    banner(1, "Emergency Ambulance Dispatch using Heuristic Search (A*)");
    string nm[7] = {"S", "A", "B", "C", "D", "E", "G"};
    double X[7] = {0, 2, 5, 4, 7, 8, 10}, Y[7] = {0, 3, 1, 5, 4, 0, 5};
    // roads: from, to, traffic factor (>=1); travel time = distance * factor
    int rf[9] = {0, 0, 1, 2, 2, 3, 4, 5, 5}, rt[9] = {1, 2, 3, 3, 5, 4, 6, 4, 6};
    double fac[9] = {1.2, 1.1, 1.3, 1.5, 1.2, 1.1, 1.4, 1.3, 1.6};
    Graph g;
    for (int i = 0; i < 7; i++) g.node(nm[i]);
    for (int i = 0; i < 9; i++) {
        double d = sqrt((X[rf[i]] - X[rt[i]]) * (X[rf[i]] - X[rt[i]]) + (Y[rf[i]] - Y[rt[i]]) * (Y[rf[i]] - Y[rt[i]]));
        double w = ceil(d * fac[i] * 10) / 10;
        g.edge(nm[rf[i]], nm[rt[i]], w);
    }
    g.sortAdj();
    vector<double> h(7);
    for (int i = 0; i < 7; i++) h[i] = floor(sqrt((X[i] - 10) * (X[i] - 10) + (Y[i] - 5) * (Y[i] - 5)) * 100 + 0.5) / 100;   // straight line to G
    vector<int> path; double cost;
    bestFirst(g, h, 0, 6, true, path, cost);
    cout << "\nFastest route for ambulance: " << pathStr(g, path) << "   (travel time = " << cost << " min)\n";
    vector<int> dp;
    cout << "Check with Dijkstra: cost = " << dijkstra(g, 0, 6, dp) << "\n";
}

// ===================================================================
// PROBLEM 2: Connect-3 (4x4, gravity) - Minimax with Alpha-Beta
// ===================================================================
struct Board { char c[4][4]; };            // c[0][*] = bottom row
int lines3[40][6], nLines3 = 0;
long long nodes3 = 0;
void buildLines3() {
    nLines3 = 0;
    int dR[4] = {0, 1, 1, 1}, dC[4] = {1, 0, 1, -1};
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) for (int d = 0; d < 4; d++) {
        int r2 = r + 2 * dR[d], c2 = c + 2 * dC[d];
        if (r2 < 0 || r2 > 3 || c2 < 0 || c2 > 3) continue;
        for (int k = 0; k < 3; k++) { lines3[nLines3][2 * k] = r + k * dR[d]; lines3[nLines3][2 * k + 1] = c + k * dC[d]; }
        nLines3++;
    }
}
vector<int> moves3(Board& b) {
    int order[4] = {1, 2, 0, 3};            // centre columns first
    vector<int> m;
    for (int i = 0; i < 4; i++) if (b.c[3][order[i]] == ' ') m.push_back(order[i]);
    return m;
}
Board drop3(Board b, int col, char p) {
    for (int r = 0; r < 4; r++) if (b.c[r][col] == ' ') { b.c[r][col] = p; break; }
    return b;
}
char winner3(Board& b) {
    for (int i = 0; i < nLines3; i++) {
        char a = b.c[lines3[i][0]][lines3[i][1]], bb = b.c[lines3[i][2]][lines3[i][3]], cc = b.c[lines3[i][4]][lines3[i][5]];
        if (a != ' ' && a == bb && bb == cc) return a;
    }
    return 0;
}
int eval3(Board& b) {
    int s = 0, val[4] = {0, 1, 10, 0};
    for (int i = 0; i < nLines3; i++) {
        int x = 0, o = 0;
        for (int k = 0; k < 3; k++) { char ch = b.c[lines3[i][2 * k]][lines3[i][2 * k + 1]]; if (ch == 'X') x++; if (ch == 'O') o++; }
        if (o == 0) s += val[x];
        if (x == 0) s -= val[o];
    }
    return s;
}
int minimax3(Board b, int depth, int alpha, int beta, bool maxing) {
    nodes3++;
    char w = winner3(b);
    if (w == 'X') return 1000 + depth;
    if (w == 'O') return -1000 - depth;
    vector<int> m = moves3(b);
    if (m.empty()) return 0;
    if (depth == 0) return eval3(b);
    if (maxing) {
        int val = -1000000;
        for (size_t i = 0; i < m.size(); i++) {
            val = max(val, minimax3(drop3(b, m[i], 'X'), depth - 1, alpha, beta, false));
            alpha = max(alpha, val);
            if (alpha >= beta) break;
        }
        return val;
    }
    int val = 1000000;
    for (size_t i = 0; i < m.size(); i++) {
        val = min(val, minimax3(drop3(b, m[i], 'O'), depth - 1, alpha, beta, true));
        beta = min(beta, val);
        if (alpha >= beta) break;
    }
    return val;
}
void bestMove3(Board& b, char p, int depth, int& bestCol, int& bestVal) {
    vector<int> m = moves3(b);
    bestCol = -1; bestVal = 0;
    for (size_t i = 0; i < m.size(); i++) {
        int v = minimax3(drop3(b, m[i], p), depth - 1, -1000000, 1000000, p == 'O');
        if (bestCol == -1 || (p == 'X' && v > bestVal) || (p == 'O' && v < bestVal)) { bestCol = m[i]; bestVal = v; }
    }
}
void print3(Board& b) {
    for (int r = 3; r >= 0; r--) {
        cout << "   |";
        for (int c = 0; c < 4; c++) cout << " " << b.c[r][c] << " |";
        cout << "\n";
    }
    cout << "     0   1   2   3\n";
}
void problem2() {
    banner(2, "Connect-3 (4x4) game - Minimax with Alpha-Beta pruning");
    buildLines3();
    Board b;
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) b.c[r][c] = ' ';
    char turn = 'X';
    bool human = false;
    if (interactive) {
        cout << "Play as O against the AI (X moves first)? 1 = yes, 0 = watch AI vs AI : ";
        int a; cin >> a; human = (a == 1);
    }
    while (true) {
        vector<int> m = moves3(b);
        int col, val;
        if (turn == 'O' && human) {
            col = -1;
            while (true) {
                cout << "Your column (0-3): "; cin >> col;
                if (col >= 0 && col < 4 && b.c[3][col] == ' ') break;
            }
        } else {
            nodes3 = 0;
            bestMove3(b, turn, turn == 'X' ? 7 : 3, col, val);
            cout << turn << " plays column " << col << "   (minimax value " << val << ", " << nodes3 << " nodes searched)\n";
        }
        b = drop3(b, col, turn);
        print3(b);
        char w = winner3(b);
        if (w) { cout << "*** " << w << " wins ***\n"; break; }
        if (moves3(b).empty()) { cout << "*** Draw ***\n"; break; }
        turn = (turn == 'X') ? 'O' : 'X';
    }
}

// ===================================================================
// PROBLEMS 3, 4, 5: BFS / DFS problems
// ===================================================================
void problem3() {
    banner(3, "Campus Evacuation Route Finder using BFS and DFS");
    string e[9][2] = {{"Science Block", "Admin Block"}, {"Science Block", "Library"}, {"Admin Block", "Cafeteria"},
                      {"Admin Block", "Workshop"}, {"Cafeteria", "Hostel"}, {"Hostel", "Auditorium"},
                      {"Auditorium", "Assembly Point"}, {"Library", "Sports Complex"}, {"Sports Complex", "Assembly Point"}};
    Graph g;
    for (int i = 0; i < 9; i++) g.edge(e[i][0], e[i][1], 1);
    g.sortAdj();
    cout << "Campus graph:\n";
    for (int u = 0; u < g.n(); u++) {
        cout << "   " << pad(g.names[u], 15) << ": ";
        for (size_t k = 0; k < g.adj[u].size(); k++) cout << g.names[g.adj[u][k].first] << ", ";
        cout << "\n";
    }
    cout << "\nSource = Science Block, Safe assembly point = Assembly Point\n";
    vector<int> bp, dp;
    compareBfsDfs(g, "Science Block", "Assembly Point", bp, dp);
    cout << "\nEvacuation path to use (fewest edges) = BFS path.\n";
}

void problem4() {
    banner(4, "Hospital Delivery Robot - route from Pharmacy to Patient Room (BFS & DFS)");
    string e[11][2] = {{"Pharmacy", "Corridor-1"}, {"Pharmacy", "Reception"}, {"Reception", "Corridor-2"}, {"Corridor-1", "Lift-1"},
                       {"Corridor-1", "Ward-A"}, {"Ward-A", "Ward-B"}, {"Lift-1", "Corridor-3"}, {"Corridor-2", "Lift-2"},
                       {"Lift-2", "Corridor-3"}, {"Corridor-3", "Room-305"}, {"Ward-B", "Corridor-3"}};
    Graph g;
    for (int i = 0; i < 11; i++) g.edge(e[i][0], e[i][1], 1);
    g.sortAdj();
    vector<int> bp, dp;
    compareBfsDfs(g, "Pharmacy", "Room-305", bp, dp);
    cout << "\nFinal route for the robot (BFS, fewest hops): " << pathStr(g, bp) << "\n";
}

void problem5() {
    banner(5, "Water Supply Network - Connectivity check using DFS and BFS");
    string e[8][2] = {{"Reservoir", "J1"}, {"J1", "J2"}, {"J1", "J3"}, {"J2", "J4"}, {"J3", "J4"},
                      {"J4", "Residential-Area"}, {"J5", "J6"}, {"J6", "J7"}};   // J5-J6-J7 cut off, J8 isolated
    Graph g;
    for (int i = 0; i < 8; i++) g.edge(e[i][0], e[i][1], 1);
    g.node("J8");
    g.sortAdj();
    int R = g.id["Reservoir"], T = g.id["Residential-Area"];
    vector<int> od, ob;
    vector<int> pd = dfsPath(g, R, T, od), pb = bfsPath(g, R, T, ob);
    cout << "DFS: path exists = " << (pd.empty() ? "NO" : "YES") << "\n   path    : " << pathStr(g, pd) << "\n   visited : " << pathStr(g, od) << "\n";
    cout << "BFS: path exists = " << (pb.empty() ? "NO" : "YES") << "\n   path    : " << pathStr(g, pb) << "\n   visited : " << pathStr(g, ob) << "\n";
    vector<int> all;
    bfsPath(g, R, -1, all);                                   // full traversal
    vector<bool> seen(g.n(), false);
    for (size_t i = 0; i < all.size(); i++) seen[all[i]] = true;
    cout << "\nJunctions reachable from the reservoir : " << pathStr(g, all) << "\nUnreachable junctions (no water)       : ";
    for (int i = 0; i < g.n(); i++) if (!seen[i]) cout << g.names[i] << " ";
    cout << "\n\nCan water reach J7? -> " << (seen[g.id["J7"]] ? "YES" : "NO") << "\n";
}

// ===================================================================
// PROBLEM 6: Smart City A*  +  Warehouse robot A* on grid
// ===================================================================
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
// PROBLEMS 7, 8: Tourist route - A* and Greedy Best-First
// ===================================================================
void buildTourist(Graph& g, vector<double>& h) {
    string r[7][2] = {{"Hotel", "Museum"}, {"Hotel", "Market"}, {"Museum", "Fort"}, {"Market", "Park"}, {"Park", "Lake"}, {"Lake", "Palace"}, {"Fort", "Palace"}};
    double w[7] = {5, 4, 10, 5, 4, 4, 5};
    for (int i = 0; i < 7; i++) g.edge(r[i][0], r[i][1], w[i]);
    g.sortAdj();
    h.assign(g.n(), 0);
    h[g.id["Hotel"]] = 11; h[g.id["Museum"]] = 6; h[g.id["Market"]] = 10; h[g.id["Park"]] = 7;
    h[g.id["Lake"]] = 4; h[g.id["Fort"]] = 5; h[g.id["Palace"]] = 0;       // straight line to Palace
}
void problem7() {
    banner(7, "Tourist Route Recommendation System using A*");
    Graph g; vector<double> h; buildTourist(g, h);
    vector<int> p; double c;
    bestFirst(g, h, g.id["Hotel"], g.id["Palace"], true, p, c);
    cout << "\nRecommended route: " << pathStr(g, p) << "   (" << c << " km)\n";
}
void problem8() {
    banner(8, "Tourist Route Recommendation System using Greedy Best First Search");
    Graph g; vector<double> h; buildTourist(g, h);
    vector<int> p; double c;
    bestFirst(g, h, g.id["Hotel"], g.id["Palace"], false, p, c);
    cout << "\nGreedy route: " << pathStr(g, p) << "   (" << c << " km)\n";
    vector<int> p2; double c2;
    cout << "\n(for comparison) A*:\n";
    bestFirst(g, h, g.id["Hotel"], g.id["Palace"], true, p2, c2);
    cout << "A* route    : " << pathStr(g, p2) << "   (" << c2 << " km)\n";
    cout << "Greedy only looks at h(n): fast, but NOT guaranteed optimal.\n";
}

// ===================================================================
// GOAL-STACK PLANNER (problems 9, 10, 11)
// ===================================================================
struct Action { string name; vector<string> pre, add, del; };
vector<string> V(string a = "", string b = "", string c = "", string d = "", string e = "", string f = "") {
    vector<string> v;
    if (a != "") v.push_back(a);
    if (b != "") v.push_back(b);
    if (c != "") v.push_back(c);
    if (d != "") v.push_back(d);
    if (e != "") v.push_back(e);
    if (f != "") v.push_back(f);
    return v;
}
Action makeAct(string name, vector<string> pre, vector<string> add, vector<string> del) {
    Action a; a.name = name; a.pre = pre; a.add = add; a.del = del; return a;
}
struct Item { int kind; string x; vector<string> goals; };     // kind: 0 = GOALS (conjunction), 1 = GOAL, 2 = ACTION

void goalStack(vector<string> init, vector<string> goal, vector<Action>& acts) {
    set<string> state(init.begin(), init.end());
    vector<string> plan;
    vector<Item> st;
    Item top; top.kind = 0; top.goals = goal; st.push_back(top);
    for (int i = (int)goal.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = goal[i]; st.push_back(it); }
    while (!st.empty()) {
        Item cur = st.back(); st.pop_back();
        if (cur.kind == 0) {
            vector<string> uns;
            for (size_t i = 0; i < cur.goals.size(); i++) if (!state.count(cur.goals[i])) uns.push_back(cur.goals[i]);
            cout << "  pop GOALS (" << uns.size() << " unsatisfied)\n";
            if (!uns.empty()) {
                st.push_back(cur);                                    // re-check after sub-goals
                for (int i = (int)uns.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = uns[i]; st.push_back(it); }
            }
        } else if (cur.kind == 1) {
            if (state.count(cur.x)) continue;
            int best = -1, bestUnmet = 1000000;
            for (size_t a = 0; a < acts.size(); a++) {
                if (!has(acts[a].add, cur.x)) continue;
                int unmet = 0;
                for (size_t k = 0; k < acts[a].pre.size(); k++) if (!state.count(acts[a].pre[k])) unmet++;
                if (unmet < bestUnmet) { bestUnmet = unmet; best = a; }
            }
            if (best == -1) { cout << "  no action achieves " << cur.x << "\n"; return; }
            cout << "  pop GOAL " << cur.x << "  -> choose action " << acts[best].name << "\n";
            Item ai; ai.kind = 2; ai.x = acts[best].name; st.push_back(ai);
            if (!acts[best].pre.empty()) {
                Item gs; gs.kind = 0; gs.goals = acts[best].pre; st.push_back(gs);
                for (int i = (int)acts[best].pre.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = acts[best].pre[i]; st.push_back(it); }
            }
        } else {
            for (size_t a = 0; a < acts.size(); a++) {
                if (acts[a].name != cur.x) continue;
                for (size_t k = 0; k < acts[a].del.size(); k++) state.erase(acts[a].del[k]);
                for (size_t k = 0; k < acts[a].add.size(); k++) state.insert(acts[a].add[k]);
            }
            plan.push_back(cur.x);
            cout << "  >>> EXECUTE " << cur.x << "\n      state = ";
            for (set<string>::iterator it = state.begin(); it != state.end(); ++it) cout << *it << " ";
            cout << "\n";
        }
    }
    cout << "\nFINAL PLAN:\n";
    for (size_t i = 0; i < plan.size(); i++) cout << "  " << i + 1 << ". " << plan[i] << "\n";
}

void problem9() {
    banner(9, "Warehouse Robot Package Handling - Goal Stack Planning");
    string loc[3] = {"Home", "StorageA", "LoadingArea"};
    vector<Action> acts;
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (a != b)
        acts.push_back(makeAct("Move(" + loc[a] + "," + loc[b] + ")", V("RobotAt(" + loc[a] + ")"), V("RobotAt(" + loc[b] + ")"), V("RobotAt(" + loc[a] + ")")));
    acts.push_back(makeAct("PickUp(Pkg,StorageA)", V("RobotAt(StorageA)", "PkgAt(StorageA)", "HandEmpty"), V("Holding(Pkg)"), V("PkgAt(StorageA)", "HandEmpty")));
    acts.push_back(makeAct("LoadOnVehicle(Pkg)", V("Holding(Pkg)", "RobotAt(LoadingArea)"), V("PkgOnVehicle", "HandEmpty"), V("Holding(Pkg)")));
    goalStack(V("RobotAt(Home)", "PkgAt(StorageA)", "HandEmpty"), V("PkgOnVehicle"), acts);
}

void problem10() {
    banner(10, "Smart Home Assistant - Goal Stack Planning");
    vector<Action> acts;
    acts.push_back(makeAct("UnlockMainDoor", V("DoorLocked"), V("DoorUnlocked"), V("DoorLocked")));
    acts.push_back(makeAct("OpenCurtains", V("CurtainsClosed"), V("CurtainsOpen"), V("CurtainsClosed")));
    acts.push_back(makeAct("SwitchOnLights", V("PowerAvailable", "LightsOff"), V("LightsOn"), V("LightsOff")));
    acts.push_back(makeAct("SwitchOnAC", V("PowerAvailable", "ACOff"), V("ACOn"), V("ACOff")));
    goalStack(V("PowerAvailable", "DoorLocked", "CurtainsClosed", "LightsOff", "ACOff"), V("LightsOn", "ACOn", "DoorUnlocked", "CurtainsOpen"), acts);
}

void problem11() {
    banner(11, "Hospital Patient Admission - Goal Stack Planning");
    vector<Action> acts;
    acts.push_back(makeAct("Register", V("PatientArrived"), V("Registered"), V()));
    acts.push_back(makeAct("MedicalExamination", V("Registered"), V("Examined"), V()));
    acts.push_back(makeAct("AllocateBed", V("Examined", "BedAvailable"), V("BedAllocated"), V("BedAvailable")));
    acts.push_back(makeAct("ConfirmAdmission", V("Registered", "Examined", "BedAllocated"), V("Admitted"), V()));
    goalStack(V("PatientArrived", "BedAvailable"), V("Admitted"), acts);
}

// ===================================================================
// PROBLEM 12: Partial Order Planning (no delete effects here, so no threats to resolve)
// ===================================================================
bool before(set<pair<string, string> >& order, string a, string b) {     // is a < b implied?
    vector<string> stack; stack.push_back(a);
    set<string> seen;
    while (!stack.empty()) {
        string x = stack.back(); stack.pop_back();
        for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it) {
            if (it->first == x && !seen.count(it->second)) {
                if (it->second == b) return true;
                seen.insert(it->second); stack.push_back(it->second);
            }
        }
    }
    return false;
}
void problem12() {
    banner(12, "University Technical Symposium - Partial Order Planning");
    vector<Action> ops;
    ops.push_back(makeAct("BookVenue", V(), V("VenueBooked"), V()));
    ops.push_back(makeAct("ConfirmSpeaker", V("VenueBooked"), V("SpeakerConfirmed"), V()));
    ops.push_back(makeAct("DistributeInvitations", V("VenueBooked", "SpeakerConfirmed"), V("InvitationsSent"), V()));
    ops.push_back(makeAct("InstallEquipment", V("VenueBooked"), V("EquipmentInstalled"), V()));
    ops.push_back(makeAct("FinalEventPreparation", V("InvitationsSent", "EquipmentInstalled"), V("EventReady"), V()));
    vector<string> steps; steps.push_back("Start"); steps.push_back("Finish");
    map<string, Action> A;
    A["Start"] = makeAct("Start", V(), V(), V());
    A["Finish"] = makeAct("Finish", V("EventReady"), V(), V());
    set<pair<string, string> > order; order.insert(make_pair("Start", "Finish"));
    vector<vector<string> > links;
    vector<pair<string, string> > agenda;                       // (open precondition, step that needs it)
    agenda.push_back(make_pair("EventReady", "Finish"));
    size_t head = 0;
    while (head < agenda.size()) {
        string p = agenda[head].first, need = agenda[head].second; head++;
        string chosen = "", how = "existing step";
        for (size_t i = 0; i < steps.size(); i++)
            if (steps[i] != need && has(A[steps[i]].add, p) && !before(order, need, steps[i])) { chosen = steps[i]; break; }
        if (chosen == "") {
            for (size_t i = 0; i < ops.size(); i++) if (has(ops[i].add, p)) {
                chosen = ops[i].name; A[chosen] = ops[i]; steps.push_back(chosen); how = "NEW step";
                order.insert(make_pair("Start", chosen)); order.insert(make_pair(chosen, "Finish"));
                for (size_t k = 0; k < ops[i].pre.size(); k++) agenda.push_back(make_pair(ops[i].pre[k], chosen));
                break;
            }
        }
        vector<string> l; l.push_back(chosen); l.push_back(p); l.push_back(need); links.push_back(l);
        order.insert(make_pair(chosen, need));
        cout << "Open precondition '" << p << "' of " << pad(need, 22) << " -> achieved by " << chosen << " (" << how << ")\n";
    }
    vector<string> real;
    for (size_t i = 0; i < steps.size(); i++) if (steps[i] != "Start" && steps[i] != "Finish") real.push_back(steps[i]);
    cout << "\nCAUSAL LINKS (producer --condition--> consumer):\n";
    for (size_t i = 0; i < links.size(); i++) cout << "   " << links[i][0] << " --" << links[i][1] << "--> " << links[i][2] << "\n";
    cout << "\nORDERING CONSTRAINTS:\n";
    for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it)
        if (it->first != "Start" && it->second != "Finish") cout << "   " << it->first << " < " << it->second << "\n";
    // stages: repeatedly take all steps whose predecessors are done (Kahn's algorithm)
    vector<string> done;
    int stage = 0;
    cout << "\nEXECUTION PLAN (steps in the same stage may run in parallel):\n";
    while (done.size() < real.size()) {
        vector<string> lvl;
        for (size_t i = 0; i < real.size(); i++) {
            if (has(done, real[i])) continue;
            bool ok = true;
            for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it)
                if (it->second == real[i] && has(real, it->first) && !has(done, it->first)) ok = false;
            if (ok) lvl.push_back(real[i]);
        }
        sort(lvl.begin(), lvl.end());
        cout << "   Stage " << ++stage << ": ";
        for (size_t i = 0; i < lvl.size(); i++) { cout << lvl[i] << (i + 1 < lvl.size() ? ", " : ""); done.push_back(lvl[i]); }
        cout << "\n";
    }
}

// ===================================================================
// PROBLEM 13: Tic-Tac-Toe (Human vs Minimax AI)
// ===================================================================
int TL[8][3] = {{0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}};
char tttWinner(string& b) {
    for (int i = 0; i < 8; i++)
        if (b[TL[i][0]] != ' ' && b[TL[i][0]] == b[TL[i][1]] && b[TL[i][1]] == b[TL[i][2]]) return b[TL[i][0]];
    return 0;
}
int tttMinimax(string b, char turn, char ai) {
    char w = tttWinner(b);
    int empties = 0;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') empties++;
    if (w) return (w == ai) ? empties + 1 : -(empties + 1);      // faster win = better
    if (empties == 0) return 0;
    char nxt = (turn == 'X') ? 'O' : 'X';
    int best = (turn == ai) ? -1000 : 1000;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') {
        b[i] = turn;
        int v = tttMinimax(b, nxt, ai);
        b[i] = ' ';
        if (turn == ai) best = max(best, v); else best = min(best, v);
    }
    return best;
}
int tttBest(string b, char ai) {
    char human = (ai == 'O') ? 'X' : 'O';
    int bestI = -1, bestV = -1000;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') {
        b[i] = ai;
        int v = tttMinimax(b, human, ai);
        b[i] = ' ';
        if (v > bestV) { bestV = v; bestI = i; }
    }
    return bestI;
}
void tttShow(string& b) {
    for (int r = 0; r < 3; r++) {
        cout << "   " << b[3 * r] << " | " << b[3 * r + 1] << " | " << b[3 * r + 2] << "\n";
        if (r < 2) cout << "  ---+---+---\n";
    }
}
void problem13() {
    banner(13, "Intelligent Tic-Tac-Toe (Human vs Minimax AI)");
    string board(9, ' ');
    char ai = 'O', human = 'X', turn = 'X';
    bool play = false;
    if (interactive) { cout << "Play yourself as X? 1 = yes, 0 = random X vs AI : "; int a; cin >> a; play = (a == 1); }
    if (play) cout << "Cells:\n   1 | 2 | 3\n  ---+---+---\n   4 | 5 | 6\n  ---+---+---\n   7 | 8 | 9\n";
    while (true) {
        int mv;
        if (turn == human) {
            if (play) {
                mv = -1;
                while (mv < 0 || mv > 8 || board[mv] != ' ') { cout << "Your move (1-9): "; cin >> mv; mv--; }
            } else {
                do { mv = rand() % 9; } while (board[mv] != ' ');
            }
        } else {
            mv = tttBest(board, ai);
            cout << "AI plays cell " << mv + 1 << "\n";
        }
        board[mv] = turn;
        tttShow(board); cout << "\n";
        char w = tttWinner(board);
        if (w) { cout << w << " wins!\n"; break; }
        if (board.find(' ') == string::npos) { cout << "It's a draw!\n"; break; }
        turn = (turn == human) ? ai : human;
    }
}

// ===================================================================
//   GENERIC CSP SOLVER  (backtracking + MRV + forward checking)
//   dom[v]  = list of values for variable v,   asg[v] = -1 if unassigned
//   neq     = pairs of variables that must take DIFFERENT values
//   extra constraints are written per problem inside cspOk()
// ===================================================================
int cspId = 0, NV = 0;
vector<vector<int> > dom;
vector<int> asg;
vector<pair<int, int> > neq;
long long cspNodes = 0, cspLimit = 0;

void cspInit(int nv, int id) {
    NV = nv; cspId = id;
    dom.assign(nv, vector<int>()); asg.assign(nv, -1);
    neq.clear(); cspNodes = 0; cspLimit = 0;
}
void rangeDomain(int v, int lo, int hi) { for (int x = lo; x <= hi; x++) dom[v].push_back(x); }

// ---- data of the individual CSP problems (globals so cspOk can see them) ----
int NEED16[3] = {2, 3, 3};                    // problem 16
int FDEP[5] = {6, 9, 11, 14, 17}, FARR[5] = {10, 13, 16, 18, 21};   // problem 18
struct Crew { int pilot, c1, c2; };
vector<Crew> CREW[5];
int MAXDUTY[10] = {9, 8, 9, 8, 8, 8, 8, 8, 8, 8};
int JMACH[9], JDUR[9];                        // problem 19  (variable v = job*3 + op)
int DEM20[10] = {20, 35, 15, 40, 25, 30, 10, 45, 20, 35};            // problem 20
int WIN20[10][2] = {{8,12},{9,14},{8,11},{10,16},{12,18},{8,13},{14,20},{9,15},{13,19},{11,17}};
int CAP20[5] = {70, 60, 60, 50, 60}, SHIFT20[5][2] = {{8,16},{8,16},{10,18},{12,20},{8,20}};
int TTFAC[5] = {0, 1, 0, 2, 1}, TTGRP[5] = {1, 1, 2, 2, 3};          // problem 62

bool check18(int v) {
    // no double booking on overlapping flights
    for (int o = 0; o < 5; o++) {
        if (o == v || asg[o] == -1) continue;
        if (FDEP[v] < FARR[o] && FDEP[o] < FARR[v]) {
            Crew a = CREW[v][asg[v]], b = CREW[o][asg[o]];
            if (a.pilot == b.pilot || a.pilot == b.c1 || a.pilot == b.c2) return false;
            if (a.c1 == b.pilot || a.c1 == b.c1 || a.c1 == b.c2) return false;
            if (a.c2 == b.pilot || a.c2 == b.c1 || a.c2 == b.c2) return false;
        }
    }
    // duty-hour limit
    int hrs[10] = {0};
    for (int f = 0; f < 5; f++) {
        if (asg[f] == -1) continue;
        Crew c = CREW[f][asg[f]];
        int d = FARR[f] - FDEP[f];
        hrs[c.pilot] += d; hrs[c.c1] += d; hrs[c.c2] += d;
    }
    for (int i = 0; i < 10; i++) if (hrs[i] > MAXDUTY[i]) return false;
    return true;
}
bool check19(int v) {
    for (int o = 0; o < 9; o++) {
        if (o == v || asg[o] == -1) continue;
        if (o / 3 == v / 3) {                                   // same job: operations in order
            if (o == v + 1 && asg[o] < asg[v] + JDUR[v]) return false;
            if (o == v - 1 && asg[v] < asg[o] + JDUR[o]) return false;
        } else if (JMACH[o] == JMACH[v]) {                      // same machine: no overlap
            if (!(asg[v] + JDUR[v] <= asg[o] || asg[o] + JDUR[o] <= asg[v])) return false;
        }
    }
    return true;
}
bool check20(int v) {
    int veh = asg[v], load = 0;
    vector<pair<int, int> > stops;                              // (deadline, location)
    for (int l = 0; l < 10; l++) if (asg[l] == veh) { load += DEM20[l]; stops.push_back(make_pair(WIN20[l][1], l)); }
    if (load > CAP20[veh]) return false;
    sort(stops.begin(), stops.end());                           // earliest deadline first
    int t = SHIFT20[veh][0];
    for (size_t i = 0; i < stops.size(); i++) {
        int l = stops[i].second;
        int start = max(t, WIN20[l][0]);
        if (start + 1 > min(WIN20[l][1], SHIFT20[veh][1])) return false;
        t = start + 1;
    }
    return true;
}
bool check16() {
    for (int sh = 0; sh < 3; sh++) {
        int have = 0, can = 0;
        for (int e = 0; e < NV; e++) {
            if (asg[e] == sh) have++;
            else if (asg[e] == -1 && find(dom[e].begin(), dom[e].end(), sh) != dom[e].end()) can++;
        }
        if (have + can < NEED16[sh]) return false;              // impossible to reach the minimum
    }
    return true;
}
bool check62(int v) {
    for (int o = 0; o < 5; o++) {
        if (o == v || asg[o] == -1) continue;
        if (asg[o] / 3 == asg[v] / 3)                           // same slot
            if (TTFAC[o] == TTFAC[v] || TTGRP[o] == TTGRP[v] || asg[o] % 3 == asg[v] % 3) return false;
    }
    return true;
}

bool cspOk(int v, int val) {
    for (size_t i = 0; i < neq.size(); i++) {
        int a = neq[i].first, b = neq[i].second;
        if (a == v && asg[b] != -1 && asg[b] == val) return false;
        if (b == v && asg[a] != -1 && asg[a] == val) return false;
    }
    asg[v] = val;
    bool good = true;
    if (cspId == 16) good = check16();
    else if (cspId == 18) good = check18(v);
    else if (cspId == 19) good = check19(v);
    else if (cspId == 20) good = check20(v);
    else if (cspId == 21) { for (int o = 0; o < NV; o++) if (o != v && asg[o] != -1 && (asg[o] & val) != 0) good = false; }
    else if (cspId == 22) { for (int o = 0; o < NV; o++) if (o != v && asg[o] != -1 && abs(asg[o] - val) == abs(o - v)) good = false; }
    else if (cspId == 62) good = check62(v);
    asg[v] = -1;
    return good;
}
bool cspSolve() {
    int best = -1;
    vector<int> bestVals;
    for (int v = 0; v < NV; v++) {                              // MRV: variable with fewest legal values
        if (asg[v] != -1) continue;
        vector<int> vals;
        for (size_t i = 0; i < dom[v].size(); i++) if (cspOk(v, dom[v][i])) vals.push_back(dom[v][i]);
        if (vals.empty()) return false;                         // forward-check failure
        if (best == -1 || vals.size() < bestVals.size()) { best = v; bestVals = vals; }
    }
    if (best == -1) return true;                                // all assigned
    if (cspLimit && cspNodes > cspLimit) return false;
    cspNodes++;
    for (size_t i = 0; i < bestVals.size(); i++) {
        asg[best] = bestVals[i];
        if (cspSolve()) return true;
        asg[best] = -1;
    }
    return false;
}

// ===================================================================
// PROBLEM 14: Examination timetable (CSP)
// ===================================================================
void problem14() {
    banner(14, "Examination Timetable - CSP (5 subjects, 3 days x 4 slots)");
    string sub[5] = {"AI", "CN", "DBMS", "OS", "ML"};
    int sh[6][2] = {{0,4},{0,2},{1,3},{2,3},{4,1},{0,1}};       // pairs sharing students -> different slot
    cspInit(5, 14);
    for (int v = 0; v < 5; v++) rangeDomain(v, 0, 11);          // value = (day-1)*4 + (slot-1)
    for (int i = 0; i < 6; i++) neq.push_back(make_pair(sh[i][0], sh[i][1]));
    bool ok = cspSolve();
    cout << "Search nodes: " << cspNodes << "\n\n";
    if (!ok) { cout << "No valid timetable\n"; return; }
    printRow(V("Subject", "Day", "Slot"));
    for (int v = 0; v < 5; v++) printRow(V(sub[v], Si(asg[v] / 4 + 1), Si(asg[v] % 4 + 1)));
    bool good = true;
    for (int i = 0; i < 6; i++) if (asg[sh[i][0]] == asg[sh[i][1]]) good = false;
    cout << "\nAll constraints satisfied: " << (good ? "YES" : "NO") << "\n";
}

// ===================================================================
// PROBLEM 15: Classroom allocation (CSP)
// ===================================================================
bool allocate15(int ncs[6], vector<int>& rooms) {
    cspInit(6, 15);
    for (int c = 0; c < 6; c++) for (size_t r = 0; r < rooms.size(); r++) if (rooms[r] >= ncs[c]) dom[c].push_back(r);
    for (int a = 0; a < 6; a++) for (int b = a + 1; b < 6; b++) neq.push_back(make_pair(a, b));     // one course per room
    return cspSolve();
}
void problem15() {
    banner(15, "Classroom Allocation - CSP");
    int courses[6] = {40, 25, 60, 30, 50, 20};
    vector<int> rooms; int rc[5] = {30, 45, 65, 55, 25};
    for (int i = 0; i < 5; i++) rooms.push_back(rc[i]);
    bool ok = allocate15(courses, rooms);
    if (!ok) {
        cout << "With 5 rooms and 6 simultaneous courses NO allocation exists (pigeonhole).\nAdding a 6th room R6 (capacity 35) and solving again...\n";
        rooms.push_back(35);
        ok = allocate15(courses, rooms);
    }
    if (!ok) { cout << "No valid allocation\n"; return; }
    printRow(V("Course", "Students", "Room", "Capacity"));
    for (int c = 0; c < 6; c++) printRow(V("C" + Si(c + 1), Si(courses[c]), "R" + Si(asg[c] + 1), Si(rooms[asg[c]])));
    cout << "\nValid allocation found (" << cspNodes << " search nodes).\n";
}

// ===================================================================
// PROBLEM 16: Hospital shift scheduling (CSP)
// ===================================================================
void problem16() {
    banner(16, "Hospital Employee Shift Scheduling - CSP");
    string emp[8] = {"Asha", "Bala", "Chitra", "Dev", "Esha", "Farid", "Gita", "Hari"};
    string shn[3] = {"Morning", "Afternoon", "Night"};
    int av[8][4] = {{0,1,-1,-1},{0,2,-1,-1},{1,2,-1,-1},{0,1,2,-1},{0,-1,-1,-1},{2,1,-1,-1},{1,-1,-1,-1},{2,0,-1,-1}};
    cspInit(8, 16);
    for (int e = 0; e < 8; e++) for (int k = 0; k < 4; k++) if (av[e][k] != -1) dom[e].push_back(av[e][k]);
    bool ok = cspSolve();
    if (!ok) { cout << "No feasible schedule\n"; return; }
    for (int s = 0; s < 3; s++) {
        cout << "  " << pad(shn[s], 10) << ": ";
        int cnt = 0;
        for (int e = 0; e < 8; e++) if (asg[e] == s) { cout << emp[e] << " "; cnt++; }
        cout << "  (staff " << cnt << " >= " << NEED16[s] << ")\n";
    }
    cout << "Valid schedule found (" << cspNodes << " search nodes).\n";
}

// ===================================================================
// PROBLEM 17: Map colouring (CSP)
// ===================================================================
void problem17() {
    banner(17, "Map Colouring - CSP (7 states, 4 colours)");
    string st[7] = {"Maharashtra", "Gujarat", "MadhyaPradesh", "Chhattisgarh", "Telangana", "Karnataka", "Goa"};
    string col[4] = {"Red", "Green", "Blue", "Yellow"};
    int ed[11][2] = {{0,1},{0,2},{0,3},{0,4},{0,5},{0,6},{1,2},{2,3},{3,4},{4,5},{5,6}};
    cspInit(7, 17);
    for (int v = 0; v < 7; v++) rangeDomain(v, 0, 3);
    for (int i = 0; i < 11; i++) neq.push_back(make_pair(ed[i][0], ed[i][1]));
    bool ok = cspSolve();
    if (!ok) { cout << "No colouring\n"; return; }
    printRow(V("State", "Colour"), 16);
    for (int v = 0; v < 7; v++) printRow(V(st[v], col[asg[v]]), 16);
    cout << "\nSearch nodes: " << cspNodes << "\n";
}

// ===================================================================
// PROBLEM 18: Airline crew assignment (CSP)
// ===================================================================
void problem18() {
    banner(18, "Airline Crew Assignment - CSP");
    // flight types: 1 = A320, 2 = B737 ; pilot qualification as bit mask
    int ftype[5] = {1, 1, 2, 1, 2};
    int pq[4] = {3, 1, 2, 3}, pfrom[4] = {5, 5, 8, 5}, pto[4] = {22, 20, 22, 22};
    cspInit(5, 18);
    for (int f = 0; f < 5; f++) {
        CREW[f].clear();
        for (int p = 0; p < 4; p++) {
            if (!(pq[p] & ftype[f]) || pfrom[p] > FDEP[f] || FARR[f] > pto[p]) continue;
            for (int c1 = 0; c1 < 6; c1++) for (int c2 = c1 + 1; c2 < 6; c2++) {   // 1 pilot + 2 cabin crew
                Crew c; c.pilot = p; c.c1 = 4 + c1; c.c2 = 4 + c2;
                CREW[f].push_back(c);
            }
        }
        rangeDomain(f, 0, (int)CREW[f].size() - 1);
    }
    bool ok = cspSolve();
    if (!ok) { cout << "No valid assignment\n"; return; }
    int hrs[10] = {0};
    for (int f = 0; f < 5; f++) {
        Crew c = CREW[f][asg[f]];
        cout << "  F" << f + 1 << " (" << FDEP[f] << "-" << FARR[f] << ", " << (ftype[f] == 1 ? "A320" : "B737") << "): pilot=P" << c.pilot + 1
             << ", cabin crew=C" << c.c1 - 3 << ", C" << c.c2 - 3 << "\n";
        int d = FARR[f] - FDEP[f]; hrs[c.pilot] += d; hrs[c.c1] += d; hrs[c.c2] += d;
    }
    cout << "  Duty hours: ";
    for (int i = 0; i < 10; i++) if (hrs[i]) cout << (i < 4 ? "P" + Si(i + 1) : "C" + Si(i - 3)) << "=" << hrs[i] << " ";
    cout << "\n  Valid assignment found (" << cspNodes << " search nodes).\n";
}

// ===================================================================
// PROBLEM 19: Job-shop scheduling (CSP)
// ===================================================================
void problem19() {
    banner(19, "Manufacturing Job Scheduling - CSP");
    int mach[3][3] = {{0,1,2},{1,2,0},{2,0,1}};                 // machine of op k of job j (M1=0,M2=1,M3=2)
    int dur[3][3] = {{3,2,2},{2,1,4},{3,2,3}};
    for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) { JMACH[j * 3 + k] = mach[j][k]; JDUR[j * 3 + k] = dur[j][k]; }
    int lb = 0, total = 0, msum[3] = {0, 0, 0};
    for (int j = 0; j < 3; j++) { int s = 0; for (int k = 0; k < 3; k++) { s += dur[j][k]; msum[mach[j][k]] += dur[j][k]; total += dur[j][k]; } lb = max(lb, s); }
    for (int m = 0; m < 3; m++) lb = max(lb, msum[m]);
    bool ok = false; int H = lb;
    for (int tryH = lb; tryH <= lb + 6 && !ok; tryH++) {
        H = (tryH == lb + 6) ? total : tryH;                    // last try: loose horizon
        cspInit(9, 19);
        cspLimit = 20000;
        for (int v = 0; v < 9; v++) rangeDomain(v, 0, H - JDUR[v]);
        ok = cspSolve();
    }
    if (!ok) { cout << "No schedule found\n"; return; }
    cout << "Lower bound on makespan = " << lb << "; schedule found with horizon " << H << "\n";
    printRow(V("Operation", "Machine", "Start", "End"));
    int mk = 0;
    for (int v = 0; v < 9; v++) {
        printRow(V("J" + Si(v / 3 + 1) + "-op" + Si(v % 3 + 1), "M" + Si(JMACH[v] + 1), Si(asg[v]), Si(asg[v] + JDUR[v])));
        mk = max(mk, asg[v] + JDUR[v]);
    }
    cout << "Makespan = " << mk << "\n";
    for (int m = 0; m < 3; m++) {
        string line(mk, '.');
        for (int v = 0; v < 9; v++) if (JMACH[v] == m) for (int t = asg[v]; t < asg[v] + JDUR[v]; t++) line[t] = '1' + v / 3;
        cout << "  M" << m + 1 << ": " << line << "\n";
    }
}

// ===================================================================
// PROBLEM 20: Delivery vehicle assignment (CSP)
// ===================================================================
void problem20() {
    banner(20, "Logistics Delivery Assignment - CSP (capacity + time windows)");
    cspInit(10, 20);
    for (int l = 0; l < 10; l++) rangeDomain(l, 0, 4);
    bool ok = cspSolve();
    if (!ok) { cout << "No valid assignment\n"; return; }
    for (int v = 0; v < 5; v++) {
        int load = 0;
        cout << "  V" << v + 1 << ": stops=";
        for (int l = 0; l < 10; l++) if (asg[l] == v) { cout << "L" << l + 1 << " "; load += DEM20[l]; }
        cout << " load=" << load << "/" << CAP20[v] << " shift=" << SHIFT20[v][0] << "-" << SHIFT20[v][1] << "\n";
    }
    cout << "  Valid assignment found (" << cspNodes << " search nodes).\n";
}

// ===================================================================
// PROBLEM 21: Student project group allocation (CSP)  (bit masks)
// ===================================================================
void problem21() {
    banner(21, "Student Project Allocation - CSP");
    // skill bits: python=1 ml=2 web=4 db=8 stats=16 ui=32
    int skill[10] = {1|2, 1|4, 4|8, 8|1, 2|16, 16|1, 4|32, 32|8, 2|8, 4|1};
    string pn[3] = {"ChatBot", "Analytics", "WebApp"};
    int req[3] = {1|2|4, 8|16|1, 4|32|8};
    cspInit(3, 21);
    for (int p = 0; p < 3; p++)
        for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) for (int k = j + 1; k < 10; k++) {
            int cover = skill[i] | skill[j] | skill[k];
            if ((cover & req[p]) == req[p]) dom[p].push_back((1 << i) | (1 << j) | (1 << k));      // value = bit mask of the 3 students
        }
    cout << "Eligible groups per project: " << dom[0].size() << ", " << dom[1].size() << ", " << dom[2].size() << "\n";
    bool ok = cspSolve();
    if (!ok) { cout << "No valid allocation\n"; return; }
    for (int p = 0; p < 3; p++) {
        cout << "  " << pad(pn[p], 10) << " -> team: ";
        for (int i = 0; i < 10; i++) if (asg[p] & (1 << i)) cout << "S" << i + 1 << " ";
        cout << "\n";
    }
    cout << "  No student is used twice. (" << cspNodes << " search nodes)\n";
}

// ===================================================================
// PROBLEM 22: N-Queens (CSP)
// ===================================================================
void problem22() {
    banner(22, "N-Queens using CSP");
    int N = 8;
    cspInit(N, 22);
    for (int r = 0; r < N; r++) rangeDomain(r, 0, N - 1);        // variable = row, value = column
    for (int a = 0; a < N; a++) for (int b = a + 1; b < N; b++) neq.push_back(make_pair(a, b));
    cspSolve();
    cout << "N = " << N << ", search nodes = " << cspNodes << "\n";
    for (int r = 0; r < N; r++) {
        cout << "   ";
        for (int c = 0; c < N; c++) cout << (asg[r] == c ? "Q " : ". ");
        cout << "\n";
    }
}

// ===================================================================
// PROBLEM 61: College timetable - DFS with backtracking
// ===================================================================
string TTN[5] = {"AI", "CN", "DBMS", "OS", "ML"};
string TTFN[3] = {"Faculty A", "Faculty B", "Faculty C"};
int ttSlot[5], ttRoom[5];
long long ttNodes = 0;
bool ttOk(int c, int s, int r) {
    for (int o = 0; o < c; o++)
        if (ttSlot[o] == s && (TTFAC[o] == TTFAC[c] || TTGRP[o] == TTGRP[c] || ttRoom[o] == r)) return false;
    return true;
}
bool ttDfs(int i) {
    ttNodes++;
    if (i == 5) return true;
    for (int s = 1; s <= 4; s++) for (int r = 1; r <= 3; r++) {
        if (ttOk(i, s, r)) {
            ttSlot[i] = s; ttRoom[i] = r;
            if (ttDfs(i + 1)) return true;                       // else backtrack
        }
    }
    return false;
}
void problem61() {
    banner(61, "College Timetable Generator - DFS with backtracking");
    bool ok = ttDfs(0);
    if (!ok) { cout << "No timetable\n"; return; }
    printRow(V("Course", "Faculty", "Group", "Slot", "Room"));
    for (int c = 0; c < 5; c++) printRow(V(TTN[c], TTFN[TTFAC[c]], "Group " + Si(TTGRP[c]), Si(ttSlot[c]), "Room " + Si(ttRoom[c])));
    cout << "\nValid timetable found after visiting " << ttNodes << " search nodes.\n";
}

// ===================================================================
// PROBLEM 62: College timetable - CSP (MRV + forward checking)
// ===================================================================
void problem62() {
    banner(62, "College Timetable Generator - CSP algorithm (MRV + forward checking)");
    cspInit(5, 62);
    for (int c = 0; c < 5; c++) rangeDomain(c, 0, 11);           // value = slot_index*3 + room_index
    bool ok = cspSolve();
    if (!ok) { cout << "No timetable\n"; return; }
    printRow(V("Course", "Faculty", "Group", "Slot", "Room"));
    for (int c = 0; c < 5; c++) printRow(V(TTN[c], TTFN[TTFAC[c]], "Group " + Si(TTGRP[c]), Si(asg[c] / 3 + 1), "Room " + Si(asg[c] % 3 + 1)));
    cout << "\nValid timetable found (" << cspNodes << " search nodes).\n";
}

// ===================================================================
//                    GENETIC ALGORITHM ENGINE (problems 23-34)
//   gaMode 0 = permutation of 0..n-1   (order crossover + swap mutation)
//   gaMode 1 = real numbers in [gaLo, gaHi] (arithmetic crossover + gaussian mutation)
//   gaMode 2 = integers in [0, gaHi-1]   (one-point crossover + reset mutation)
//   Selection: tournament of 3 (population is sorted, so smaller index = fitter). Elitism = 2.
// ===================================================================
struct Indiv { vector<double> g; double f; };
int gaMode = 0, gaN = 0;
double (*gaFit)(vector<double>&) = 0;
vector<double> gaLo, gaHi, gaSig;
bool gaMin = true;

bool gaLess(const Indiv& a, const Indiv& b) { return gaMin ? a.f < b.f : a.f > b.f; }

void gaInit(Indiv& ind) {
    ind.g.assign(gaN, 0);
    if (gaMode == 0) {
        for (int i = 0; i < gaN; i++) ind.g[i] = i;
        for (int i = gaN - 1; i > 0; i--) swap(ind.g[i], ind.g[rand() % (i + 1)]);
    } else if (gaMode == 1) {
        for (int i = 0; i < gaN; i++) ind.g[i] = rndR(gaLo[i], gaHi[i]);
    } else {
        for (int i = 0; i < gaN; i++) ind.g[i] = rand() % (int)gaHi[i];
    }
}
vector<double> orderCross(vector<double>& a, vector<double>& b, int i, int j) {
    vector<double> child(gaN, -1);
    vector<bool> used(gaN, false);
    for (int k = i; k <= j; k++) { child[k] = a[k]; used[(int)a[k]] = true; }
    int pos = 0;
    for (int k = 0; k < gaN; k++) {
        if (used[(int)b[k]]) continue;
        while (child[pos] != -1) pos++;
        child[pos] = b[k];
    }
    return child;
}
void gaCross(vector<double>& a, vector<double>& b, vector<double>& c1, vector<double>& c2) {
    if (gaMode == 0) {
        int i = rand() % gaN, j = rand() % gaN;
        if (i > j) swap(i, j);
        c1 = orderCross(a, b, i, j); c2 = orderCross(b, a, i, j);
    } else if (gaMode == 1) {
        double al = rnd();
        c1.assign(gaN, 0); c2.assign(gaN, 0);
        for (int i = 0; i < gaN; i++) { c1[i] = al * a[i] + (1 - al) * b[i]; c2[i] = al * b[i] + (1 - al) * a[i]; }
    } else {
        int k = 1 + rand() % (gaN - 1);
        c1 = a; c2 = b;
        for (int i = k; i < gaN; i++) { c1[i] = b[i]; c2[i] = a[i]; }
    }
}
void gaMutate(vector<double>& c) {
    if (gaMode == 0) {
        int i = rand() % gaN, j = rand() % gaN;
        swap(c[i], c[j]);
    } else if (gaMode == 1) {
        int i = rand() % gaN;
        c[i] = clampD(c[i] + gauss() * gaSig[i], gaLo[i], gaHi[i]);
    } else {
        int i = rand() % gaN;
        c[i] = rand() % (int)gaHi[i];
    }
}
// returns best fitness; best = best chromosome; hist = best fitness per generation
double runGA(int pop, int gens, double mutRate, vector<double>& best, vector<double>& hist) {
    vector<Indiv> P(pop);
    for (int i = 0; i < pop; i++) gaInit(P[i]);
    double bestF = 0; bool have = false;
    hist.clear();
    for (int gen = 0; gen < gens; gen++) {
        for (int i = 0; i < pop; i++) P[i].f = gaFit(P[i].g);
        sort(P.begin(), P.end(), gaLess);
        if (!have || (gaMin ? P[0].f < bestF : P[0].f > bestF)) { bestF = P[0].f; best = P[0].g; have = true; }
        hist.push_back(bestF);
        vector<Indiv> nxt;
        nxt.push_back(P[0]); nxt.push_back(P[1]);                    // elitism
        while ((int)nxt.size() < pop) {
            int a = min(min(rand() % pop, rand() % pop), rand() % pop);
            int b = min(min(rand() % pop, rand() % pop), rand() % pop);
            vector<double> c1, c2;
            if (rnd() < 0.9) gaCross(P[a].g, P[b].g, c1, c2); else { c1 = P[a].g; c2 = P[b].g; }
            if (rnd() < mutRate) gaMutate(c1);
            if (rnd() < mutRate) gaMutate(c2);
            Indiv i1, i2; i1.g = c1; i2.g = c2;
            nxt.push_back(i1);
            if ((int)nxt.size() < pop) nxt.push_back(i2);
        }
        P = nxt;
    }
    return bestF;
}
void gaSetReal(int n, double lo, double hi) {
    gaMode = 1; gaN = n;
    gaLo.assign(n, lo); gaHi.assign(n, hi); gaSig.assign(n, 0.1 * (hi - lo));
}
void gaSetInt(int n, int range) { gaMode = 2; gaN = n; gaHi.assign(n, range); }
void gaSetPerm(int n) { gaMode = 0; gaN = n; }
void showHist(vector<double>& h) {
    cout << "Best fitness: generation 1 = " << h[0] << "  ->  last generation = " << h[h.size() - 1] << "\n";
}

// ===================================================================
//                SHARED MODELS (used by both GA and PSO problems)
// ===================================================================
// ---- traffic (GA #29 and PSO #35) ----
double TR_CYCLE = 90, TR_LOST = 10, SAT = 0.5, G_MIN = 15, G_MAX = 60;
double TR_NS[4] = {0.20, 0.15, 0.25, 0.18}, TR_EW[4] = {0.12, 0.22, 0.10, 0.20};
double phaseDelay(double q, double g) {
    double C = TR_CYCLE, lam = g / C;
    double x = q / (SAT * lam);                                       // degree of saturation
    double d = 0.5 * C * (1 - lam) * (1 - lam) / (1 - min(1.0, x) * lam);   // Webster uniform delay
    if (x > 1) d += 0.5 * (x - 1) * C;
    return d;
}
double trafficWait(vector<double>& green) {                           // average waiting time (s/vehicle)
    double totQ = 0, totD = 0;
    for (int i = 0; i < 4; i++) {
        double g = clampD(green[i], G_MIN, G_MAX);
        double gew = TR_CYCLE - TR_LOST - g;
        totD += TR_NS[i] * phaseDelay(TR_NS[i], g) + TR_EW[i] * phaseDelay(TR_EW[i], gew);
        totQ += TR_NS[i] + TR_EW[i];
    }
    return totD / totQ;
}

// ---- cloud VM allocation (GA #28 and PSO #37) ----
int VMT[20][2], VMC[10][2];                                           // task (cpu,mem), VM capacity (cpu,mem)
double vmCU[10], vmMU[10], vmOver, vmWaste, vmImb;
void vmInit() {
    for (int i = 0; i < 20; i++) { VMT[i][0] = rndI(2, 9); VMT[i][1] = rndI(2, 13); }
    for (int i = 0; i < 10; i++) { VMC[i][0] = rndI(14, 21); VMC[i][1] = rndI(20, 33); }
}
double vmEval(vector<int>& a) {
    double cpu[10] = {0}, mem[10] = {0};
    for (int t = 0; t < 20; t++) { cpu[a[t]] += VMT[t][0]; mem[a[t]] += VMT[t][1]; }
    vmOver = 0; double wsum = 0, mean = 0; int active = 0;
    double load[10];
    for (int v = 0; v < 10; v++) {
        vmCU[v] = cpu[v] / VMC[v][0]; vmMU[v] = mem[v] / VMC[v][1];
        vmOver += max(0.0, vmCU[v] - 1) + max(0.0, vmMU[v] - 1);
        if (cpu[v] > 0) { wsum += fabs(vmCU[v] - vmMU[v]); active++; }
        load[v] = (vmCU[v] + vmMU[v]) / 2; mean += load[v] / 10;
    }
    vmWaste = active ? wsum / active : 0;
    double var = 0;
    for (int v = 0; v < 10; v++) var += (load[v] - mean) * (load[v] - mean) / 10;
    vmImb = sqrt(var);
    return 1000 * vmOver + vmWaste + vmImb;
}
void vmReport(string title, vector<int>& a) {
    double c = vmEval(a);
    cout << "  " << title << ": cost=" << c << "  overload=" << vmOver << "  wastage=" << vmWaste << "  imbalance=" << vmImb << "\n";
    for (int v = 0; v < 10; v++) {
        cout << "     VM" << v << ": cpu " << vmCU[v] * 100 << "%  mem " << vmMU[v] * 100 << "%  tasks=";
        for (int t = 0; t < 20; t++) if (a[t] == v) cout << t << " ";
        cout << "\n";
    }
}
vector<int> toInts(vector<double>& g) { vector<int> a(g.size()); for (size_t i = 0; i < g.size(); i++) a[i] = (int)g[i]; return a; }

// ---- economic load dispatch (GA #30 and PSO #39) ----
double GP[5][5] = {{10,75,0.0080,2.0,25},{10,100,0.0090,2.2,30},{20,150,0.0070,1.8,40},{20,120,0.0075,2.1,35},{30,200,0.0060,1.9,50}};
double DEMAND = 450;
double eldCost(vector<double>& P) {
    double c = 0;
    for (int i = 0; i < 5; i++) c += GP[i][2] * P[i] * P[i] + GP[i][3] * P[i] + GP[i][4];
    return c;
}
void eldRepair(vector<double>& P) {                                   // clip, then spread the mismatch over generators with room
    for (int i = 0; i < 5; i++) P[i] = clampD(P[i], GP[i][0], GP[i][1]);
    for (int it = 0; it < 60; it++) {
        double sum = 0; for (int i = 0; i < 5; i++) sum += P[i];
        double diff = DEMAND - sum;
        if (fabs(diff) < 1e-6) break;
        double room[5], rs = 0;
        for (int i = 0; i < 5; i++) { room[i] = diff > 0 ? GP[i][1] - P[i] : P[i] - GP[i][0]; rs += room[i]; }
        if (rs < 1e-9) break;
        for (int i = 0; i < 5; i++) P[i] = clampD(P[i] + diff * room[i] / rs, GP[i][0], GP[i][1]);
    }
}
vector<double> eldLambda() {                                          // classical equal-incremental-cost solution (reference)
    double lo = 0, hi = 10; vector<double> P(5);
    for (int it = 0; it < 100; it++) {
        double lam = (lo + hi) / 2, sum = 0;
        for (int i = 0; i < 5; i++) { P[i] = clampD((lam - GP[i][3]) / (2 * GP[i][2]), GP[i][0], GP[i][1]); sum += P[i]; }
        if (sum > DEMAND) hi = lam; else lo = lam;
    }
    return P;
}

// ---- electric-vehicle routing (GA #26 and PSO #36) ----
double EVX[30], EVY[30], EVD[30], DEPX = 50, DEPY = 50;
int EV_NVEH = 10, EV_CAP = 40;
double EV_BATT = 60, EV_E0 = 0.25, EV_E1 = 0.01;
void evInit() { for (int i = 0; i < 30; i++) { EVX[i] = rndR(0, 100); EVY[i] = rndR(0, 100); EVD[i] = rndI(2, 8); } }
double evRouteEnergy(vector<int>& route) {                            // heavier load = more energy per km
    double load = 0; for (size_t i = 0; i < route.size(); i++) load += EVD[route[i]];
    double px = DEPX, py = DEPY, e = 0;
    for (size_t i = 0; i < route.size(); i++) {
        int c = route[i];
        e += sqrt((px - EVX[c]) * (px - EVX[c]) + (py - EVY[c]) * (py - EVY[c])) * (EV_E0 + EV_E1 * load);
        load -= EVD[c]; px = EVX[c]; py = EVY[c];
    }
    return e + sqrt((px - DEPX) * (px - DEPX) + (py - DEPY) * (py - DEPY)) * EV_E0;
}
vector<vector<int> > evDecode(vector<int>& perm) {                    // walk the order; start a new vehicle when load/battery exceeded
    vector<vector<int> > routes(1);
    for (size_t i = 0; i < perm.size(); i++) {
        vector<int> trial = routes.back(); trial.push_back(perm[i]);
        double load = 0; for (size_t k = 0; k < trial.size(); k++) load += EVD[trial[k]];
        if (load <= EV_CAP && evRouteEnergy(trial) <= EV_BATT) routes.back() = trial;
        else { vector<int> nr; nr.push_back(perm[i]); routes.push_back(nr); }
    }
    return routes;
}
double evCost(vector<int>& perm) {
    vector<vector<int> > r = evDecode(perm);
    double e = 0; for (size_t i = 0; i < r.size(); i++) e += evRouteEnergy(r[i]);
    return e + 500 * max(0, (int)r.size() - EV_NVEH);
}
void evPrint(vector<int>& perm) {
    vector<vector<int> > r = evDecode(perm);
    double tot = 0;
    cout << "  Vehicles used: " << r.size() << " / " << EV_NVEH << "\n";
    for (size_t i = 0; i < r.size(); i++) {
        double load = 0; for (size_t k = 0; k < r[i].size(); k++) load += EVD[r[i][k]];
        cout << "   Vehicle " << i + 1 << ": Depot";
        for (size_t k = 0; k < r[i].size(); k++) cout << " -> C" << r[i][k];
        double e = evRouteEnergy(r[i]); tot += e;
        cout << " -> Depot | load=" << load << "/" << EV_CAP << " | energy=" << e << "/" << EV_BATT << " kWh\n";
    }
    cout << "  TOTAL ENERGY = " << tot << " kWh\n";
}

// ---- sensor coverage (GA #34 and PSO #38) ----
double AREA = 100, SENSE_R = 15;
double GPX[2500], GPY[2500];
void gridInit() { int k = 0; for (int i = 0; i < 50; i++) for (int j = 0; j < 50; j++) { GPX[k] = 1 + 2 * i; GPY[k] = 1 + 2 * j; k++; } }
void coverage(vector<double>& sx, vector<double>& sy, double& cov, double& overlap) {
    int covered = 0, extra = 0;
    for (int p = 0; p < 2500; p++) {
        int cnt = 0;
        for (size_t s = 0; s < sx.size(); s++) {
            double dx = GPX[p] - sx[s], dy = GPY[p] - sy[s];
            if (dx * dx + dy * dy <= SENSE_R * SENSE_R) cnt++;
        }
        if (cnt > 0) { covered++; extra += cnt - 1; }
    }
    cov = covered / 2500.0; overlap = covered ? (double)extra / covered : 0;
}

// ---- network routing (GA #31, PSO #45, ACO #49) : edge = (u, v, cost, delay) ----
double NETE[16][4] = {{0,1,4,2},{0,2,3,3},{1,2,1,1},{1,3,5,4},{2,4,6,5},{3,4,2,1},{3,5,7,6},{4,6,4,3},
                      {5,6,1,1},{5,7,3,2},{6,8,5,4},{7,8,2,1},{7,9,6,5},{8,9,3,2},{2,3,2,1},{4,5,3,2}};
void buildNet(Graph& g, int mode) {          // mode 0 = cost, 1 = delay, 2 = 0.6*cost + 0.4*delay
    for (int i = 0; i < 10; i++) g.node(Si(i));
    for (int i = 0; i < 16; i++) {
        double w = (mode == 0) ? NETE[i][2] : (mode == 1 ? NETE[i][3] : floor((0.6 * NETE[i][2] + 0.4 * NETE[i][3]) * 100 + 0.5) / 100);
        g.edge(Si((int)NETE[i][0]), Si((int)NETE[i][1]), w);
    }
    g.sortAdj();
}
// priority encoding: from each router go to the unvisited neighbour with the highest priority x[v]
bool netDecode(Graph& g, vector<double>& x, int S, int T, vector<int>& path) {
    path.clear(); path.push_back(S);
    vector<bool> vis(g.n(), false); vis[S] = true;
    while (path.back() != T) {
        int u = path.back(), best = -1;
        for (size_t k = 0; k < g.adj[u].size(); k++) {
            int v = g.adj[u][k].first;
            if (!vis[v] && (best == -1 || x[v] > x[best])) best = v;
        }
        if (best == -1) return false;
        path.push_back(best); vis[best] = true;
    }
    return true;
}

// ===================================================================
//     SYNTHETIC DATASETS + k-NN + tiny neural network (replace scikit-learn)
// ===================================================================
struct Data { vector<vector<double> > X; vector<int> y; };
// first 'ninf' columns informative, next 'nred' are linear mixes of them, rest is noise
Data makeData(int n, int nf, int ninf, int nred, double flip) {
    Data d; d.X.assign(n, vector<double>(nf, 0)); d.y.assign(n, 0);
    double coef[10][10];
    for (int i = 0; i < ninf; i++) for (int j = 0; j < nred; j++) coef[i][j] = rndR(-1, 1);
    for (int i = 0; i < n; i++) {
        int y = rand() % 2;
        for (int j = 0; j < ninf; j++) d.X[i][j] = gauss() + (y ? 1.0 : -1.0);
        for (int j = 0; j < nred; j++) { double s = 0; for (int k = 0; k < ninf; k++) s += coef[k][j] * d.X[i][k]; d.X[i][ninf + j] = s; }
        for (int j = ninf + nred; j < nf; j++) d.X[i][j] = gauss();
        if (rnd() < flip) y = 1 - y;
        d.y[i] = y;
    }
    return d;
}
Data subset(Data& d, int from, int to) {
    Data s;
    for (int i = from; i < to; i++) { s.X.push_back(d.X[i]); s.y.push_back(d.y[i]); }
    return s;
}
// k-NN accuracy: train set (tr) and test set (te) restricted to the columns in 'cols'
double knnAcc(Data& tr, Data& te, vector<int>& cols, int k) {
    int correct = 0;
    for (size_t t = 0; t < te.X.size(); t++) {
        vector<pair<double, int> > d;
        for (size_t i = 0; i < tr.X.size(); i++) {
            double s = 0;
            for (size_t c = 0; c < cols.size(); c++) { double diff = te.X[t][cols[c]] - tr.X[i][cols[c]]; s += diff * diff; }
            d.push_back(make_pair(s, tr.y[i]));
        }
        sort(d.begin(), d.end());
        int ones = 0;
        for (int i = 0; i < k; i++) ones += d[i].second;
        int pred = (2 * ones > k) ? 1 : 0;
        if (pred == te.y[t]) correct++;
    }
    return (double)correct / te.X.size();
}
Data FS_ALL, FS_TR, FS_TE;
map<int, double> fsCache;
void fsInit() {
    FS_ALL = makeData(500, 20, 5, 5, 0.0);
    FS_TR = subset(FS_ALL, 0, 350); FS_TE = subset(FS_ALL, 350, 500);
    fsCache.clear();
}
// fitness of a feature mask = 3-fold CV accuracy of 5-NN - 0.01 * (number of features)
double fsFit(vector<double>& g) {
    int key = 0; vector<int> cols;
    for (size_t i = 0; i < g.size(); i++) if (g[i] > 0.5) { key |= (1 << i); cols.push_back(i); }
    if (cols.empty()) return 0;
    if (fsCache.count(key)) return fsCache[key];
    double acc = 0;
    for (int f = 0; f < 3; f++) {
        Data a, b;
        for (size_t i = 0; i < FS_TR.X.size(); i++) {
            Data& dst = ((int)i % 3 == f) ? b : a;
            dst.X.push_back(FS_TR.X[i]); dst.y.push_back(FS_TR.y[i]);
        }
        acc += knnAcc(a, b, cols, 5) / 3;
    }
    return fsCache[key] = acc - 0.01 * cols.size();
}
void fsReport(vector<double>& g) {
    vector<int> cols, all;
    for (size_t i = 0; i < g.size(); i++) { all.push_back(i); if (g[i] > 0.5) cols.push_back(i); }
    cout << "  Binary mask       : ";
    for (size_t i = 0; i < g.size(); i++) cout << (g[i] > 0.5 ? 1 : 0);
    cout << "\n  Selected features : ";
    for (size_t i = 0; i < cols.size(); i++) cout << cols[i] << " ";
    cout << "(" << cols.size() << " of 20)\n";
    cout << "  Test accuracy, all 20 features : " << knnAcc(FS_TR, FS_TE, all, 5) << "\n";
    cout << "  Test accuracy, selected subset : " << knnAcc(FS_TR, FS_TE, cols, 5) << "\n";
}

// ---- small multi-layer perceptron: tanh hidden layers, sigmoid output, mini-batch SGD ----
double mlpAccuracy(double lr, int layers, int neurons, int batch, Data& tr, Data& ev) {
    int nf = tr.X[0].size(), L = layers + 1;
    vector<int> sz(L + 1);
    sz[0] = nf; for (int l = 1; l <= layers; l++) sz[l] = neurons; sz[L] = 1;
    vector<vector<vector<double> > > W(L), gW(L);
    vector<vector<double> > B(L), gB(L);
    for (int l = 0; l < L; l++) {
        W[l].assign(sz[l + 1], vector<double>(sz[l], 0));
        for (int j = 0; j < sz[l + 1]; j++) for (int i = 0; i < sz[l]; i++) W[l][j][i] = gauss() * sqrt(1.0 / sz[l]);
        gW[l] = W[l]; B[l].assign(sz[l + 1], 0); gB[l] = B[l];
    }
    vector<vector<double> > a(L + 1), d(L + 1);
    for (int l = 0; l <= L; l++) { a[l].assign(sz[l], 0); d[l].assign(sz[l], 0); }
    int n = tr.X.size();
    for (int ep = 0; ep < 30; ep++) {
        for (int s = 0; s < n; s += batch) {
            int e = min(n, s + batch);
            for (int l = 0; l < L; l++) { for (size_t j = 0; j < gW[l].size(); j++) { fill(gW[l][j].begin(), gW[l][j].end(), 0.0); } fill(gB[l].begin(), gB[l].end(), 0.0); }
            for (int k = s; k < e; k++) {
                a[0] = tr.X[k];
                for (int l = 0; l < L; l++)                                         // forward
                    for (int j = 0; j < sz[l + 1]; j++) {
                        double z = B[l][j];
                        for (int i = 0; i < sz[l]; i++) z += W[l][j][i] * a[l][i];
                        a[l + 1][j] = (l == L - 1) ? 1.0 / (1.0 + exp(-z)) : tanh(z);
                    }
                d[L][0] = a[L][0] - tr.y[k];                                        // backward
                for (int l = L - 1; l >= 0; l--) {
                    for (int j = 0; j < sz[l + 1]; j++) {
                        gB[l][j] += d[l + 1][j];
                        for (int i = 0; i < sz[l]; i++) gW[l][j][i] += d[l + 1][j] * a[l][i];
                    }
                    if (l > 0) for (int i = 0; i < sz[l]; i++) {
                        double sum = 0;
                        for (int j = 0; j < sz[l + 1]; j++) sum += W[l][j][i] * d[l + 1][j];
                        d[l][i] = sum * (1 - a[l][i] * a[l][i]);
                    }
                }
            }
            double sc = lr / (e - s);
            for (int l = 0; l < L; l++) for (int j = 0; j < sz[l + 1]; j++) {
                B[l][j] -= sc * gB[l][j];
                for (int i = 0; i < sz[l]; i++) W[l][j][i] -= sc * gW[l][j][i];
            }
        }
    }
    int correct = 0;
    for (size_t k = 0; k < ev.X.size(); k++) {
        a[0] = ev.X[k];
        for (int l = 0; l < L; l++)
            for (int j = 0; j < sz[l + 1]; j++) {
                double z = B[l][j];
                for (int i = 0; i < sz[l]; i++) z += W[l][j][i] * a[l][i];
                a[l + 1][j] = (l == L - 1) ? 1.0 / (1.0 + exp(-z)) : tanh(z);
            }
        if ((a[L][0] > 0.5 ? 1 : 0) == ev.y[k]) correct++;
    }
    return (double)correct / ev.X.size();
}
// hyper-parameter vector = [log10(learning rate), hidden layers, neurons per layer, batch-size index]
Data MLP_ALL, MLP_TR, MLP_VA, MLP_TE;
map<string, double> mlpCache;
int BATCHES[4] = {16, 32, 64, 128};
void mlpInit() {
    MLP_ALL = makeData(400, 15, 8, 3, 0.05);
    MLP_TR = subset(MLP_ALL, 0, 240); MLP_VA = subset(MLP_ALL, 240, 320); MLP_TE = subset(MLP_ALL, 320, 400);
    mlpCache.clear();
}
void mlpDecode(vector<double>& g, double& lr, int& layers, int& neurons, int& bi) {
    lr = pow(10.0, floor(g[0] * 100 + 0.5) / 100);
    layers = (int)clampD(roundI(g[1]), 1, 3);
    neurons = (int)clampD(roundI(g[2]), 4, 64);
    bi = (int)clampD(roundI(g[3]), 0, 3);
}
double mlpFit(vector<double>& g) {                                     // validation accuracy (cached)
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    string key = Sd(lr, 5) + "_" + Si(ly) + "_" + Si(nu) + "_" + Si(bi);
    if (!mlpCache.count(key)) mlpCache[key] = mlpAccuracy(lr, ly, nu, BATCHES[bi], MLP_TR, MLP_VA);
    return mlpCache[key];
}
double mlpTest(vector<double>& g) {
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    return mlpAccuracy(lr, ly, nu, BATCHES[bi], MLP_TR, MLP_TE);
}
void mlpShow(vector<double>& g) {
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    cout << "Best hyper-parameters: learning rate = " << Sd(lr, 5) << ", hidden layers = " << ly << ", neurons/layer = " << nu << ", batch size = " << BATCHES[bi] << "\n";
}

// ===================================================================
// PROBLEM 23: Delivery route optimisation - GA (TSP, 10 customers)
// ===================================================================
double CX[12], CY[12];
double tourLen(vector<int>& t) {                                      // t = full tour including start/end city 0
    double d = 0;
    for (size_t i = 0; i + 1 < t.size(); i++) d += sqrt((CX[t[i]] - CX[t[i + 1]]) * (CX[t[i]] - CX[t[i + 1]]) + (CY[t[i]] - CY[t[i + 1]]) * (CY[t[i]] - CY[t[i + 1]]));
    return d;
}
double fit23(vector<double>& g) {
    vector<int> t; t.push_back(0);
    for (size_t i = 0; i < g.size(); i++) t.push_back((int)g[i] + 1);
    t.push_back(0);
    return tourLen(t);
}
void problem23() {
    banner(23, "Delivery Route Optimisation - Genetic Algorithm (TSP, 10 customers)");
    CX[0] = 50; CY[0] = 50;
    for (int i = 1; i <= 10; i++) { CX[i] = rndR(0, 100); CY[i] = rndR(0, 100); }
    gaSetPerm(10); gaFit = fit23; gaMin = true;
    vector<double> best, hist;
    double bf = runGA(100, 150, 0.3, best, hist);
    cout << "Warehouse = W, customers = 1..10\nBest route: W";
    for (size_t i = 0; i < best.size(); i++) cout << " -> " << (int)best[i] + 1;
    cout << " -> W\nMinimum distance: " << bf << "\n";
    showHist(hist);
}

// ===================================================================
// PROBLEM 24: Employee-task assignment - GA
// ===================================================================
int SK24[8] = {9, 7, 8, 5, 6, 10, 4, 7}, RQ24[8] = {8, 6, 9, 4, 7, 10, 5, 6};
double prod24(int e, int t) { double d = SK24[e] - RQ24[t]; return d < 0 ? 10 - 3 * (-d) : 10 - 0.5 * d; }
double fit24(vector<double>& g) { double s = 0; for (int e = 0; e < 8; e++) s += prod24(e, (int)g[e]); return s; }
void problem24() {
    banner(24, "Employee-Task Assignment - Genetic Algorithm");
    gaSetPerm(8); gaFit = fit24; gaMin = false;
    vector<double> best, hist;
    double bf = runGA(60, 100, 0.3, best, hist);
    printRow(V("Employee", "Skill", "Task", "Req", "Productivity"));
    for (int e = 0; e < 8; e++) printRow(V("E" + Si(e + 1), Si(SK24[e]), "T" + Si((int)best[e] + 1), Si(RQ24[(int)best[e]]), Sd(prod24(e, (int)best[e]), 1)));
    cout << "\nTotal productivity (GA) = " << bf << "\n";
    vector<int> p(8); for (int i = 0; i < 8; i++) p[i] = i;           // brute force over all 8! assignments (40320)
    double opt = -1e9;
    do { double s = 0; for (int e = 0; e < 8; e++) s += prod24(e, p[e]); opt = max(opt, s); } while (next_permutation(p.begin(), p.end()));
    cout << "True optimum (brute force) = " << opt << "\n";
}

// ===================================================================
// PROBLEM 25: Examination timetable optimisation - GA
// ===================================================================
bool CONF25[10][10];
double fit25(vector<double>& g) {
    int per = 3, days = 5;
    double pen = 0;
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) {
        if (!CONF25[i][j]) continue;
        int a = (int)g[i], b = (int)g[j];
        if (a == b) pen += 1000;                                      // hard: same slot
        else if (a / per == b / per) { pen += 20; if (abs(a - b) == 1) pen += 5; }   // soft: same day / back-to-back
    }
    double load[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 10; i++) load[(int)g[i] / per]++;
    double mean = 2, var = 0;
    for (int d = 0; d < days; d++) var += (load[d] - mean) * (load[d] - mean) / days;
    return pen + 3 * var;
}
void problem25() {
    banner(25, "Examination Timetable Optimisation - Genetic Algorithm");
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) CONF25[i][j] = (rnd() < 0.35);
    gaSetInt(10, 15); gaFit = fit25; gaMin = true;                    // gene = slot 0..14 (5 days x 3 slots)
    vector<double> best, hist;
    double bf = runGA(150, 250, 0.4, best, hist);
    int hard = 0;
    printRow(V("Subject", "Day", "Slot"));
    for (int i = 0; i < 10; i++) printRow(V("Sub" + Si(i + 1), Si((int)best[i] / 3 + 1), Si((int)best[i] % 3 + 1)));
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) if (CONF25[i][j] && best[i] == best[j]) hard++;
    cout << "\nHard conflicts (same slot) = " << hard << "   total penalty = " << bf << "\n";
    cout << (hard == 0 ? "CONFLICT-FREE timetable\n" : "minimum-conflict timetable\n");
}

// ===================================================================
// PROBLEM 26: Electric-vehicle delivery energy - GA
// ===================================================================
double fit26(vector<double>& g) { vector<int> p = toInts(g); return evCost(p); }
void problem26() {
    banner(26, "Electric Vehicle Delivery Energy Minimisation - Genetic Algorithm");
    evInit();
    cout << "10 EVs, 30 customers, load capacity " << EV_CAP << ", battery " << EV_BATT << " kWh\n";
    gaSetPerm(30); gaFit = fit26; gaMin = true;
    vector<double> best, hist;
    runGA(120, 250, 0.4, best, hist);
    showHist(hist);
    cout << "\nOPTIMISED PLAN\n";
    vector<int> p = toInts(best); evPrint(p);
}

// ===================================================================
// PROBLEM 27: Production scheduling (makespan) - GA
// ===================================================================
int J27[5][3][2] = {{{0,3},{1,2},{2,2}}, {{1,4},{0,2},{2,3}}, {{2,3},{1,3},{0,2}}, {{0,2},{2,4},{1,3}}, {{1,2},{2,2},{0,4}}};   // (machine, time)
int DOWN27[3][2] = {{10, 13}, {6, 8}, {12, 14}};                      // maintenance window per machine
double sched27(vector<int>& seq, bool print) {
    int nxt[5] = {0}, jr[5] = {0}, mr[3] = {0};
    for (size_t i = 0; i < seq.size(); i++) {
        int j = seq[i], m = J27[j][nxt[j]][0], d = J27[j][nxt[j]][1];
        int s = max(jr[j], mr[m]);
        if (s < DOWN27[m][1] && s + d > DOWN27[m][0]) s = DOWN27[m][1];     // overlaps maintenance -> wait
        jr[j] = mr[m] = s + d;
        if (print) printRow(V("P" + Si(j + 1), Si(nxt[j] + 1), "M" + Si(m + 1), Si(s), Si(s + d)));
        nxt[j]++;
    }
    int mk = 0; for (int j = 0; j < 5; j++) mk = max(mk, jr[j]);
    return mk;
}
double fit27(vector<double>& g) { vector<int> s(15); for (int i = 0; i < 15; i++) s[i] = (int)g[i] % 5; return sched27(s, false); }   // gene % 5 = product
void problem27() {
    banner(27, "Production Scheduling (Makespan) - Genetic Algorithm");
    gaSetPerm(15); gaFit = fit27; gaMin = true;
    vector<double> best, hist;
    runGA(80, 120, 0.3, best, hist);
    vector<int> s(15); for (int i = 0; i < 15; i++) s[i] = (int)best[i] % 5;
    cout << "Maintenance windows (machine: from-to): M1 10-13, M2 6-8, M3 12-14\n";
    printRow(V("Product", "Op", "Machine", "Start", "End"));
    double mk = sched27(s, true);
    cout << "\nMINIMUM MAKESPAN = " << mk << "\n";
}

// ===================================================================
// PROBLEM 28: Cloud task -> VM allocation - GA
// ===================================================================
double fit28(vector<double>& g) { vector<int> a = toInts(g); return vmEval(a); }
void problem28() {
    banner(28, "Cloud Task-to-VM Allocation - Genetic Algorithm");
    vmInit();
    vector<int> before(20); for (int t = 0; t < 20; t++) before[t] = t % 10;       // round-robin baseline
    gaSetInt(20, 10); gaFit = fit28; gaMin = true;
    vector<double> best, hist;
    runGA(150, 300, 0.5, best, hist);
    vmReport("BEFORE (round-robin)", before); cout << "\n";
    vector<int> a = toInts(best); vmReport("AFTER  (GA optimised)", a);
}

// ===================================================================
// PROBLEM 29: Traffic signal timing - GA
// ===================================================================
double fit29(vector<double>& g) { return trafficWait(g); }
void problem29() {
    banner(29, "Traffic Signal Timing Optimisation - Genetic Algorithm");
    gaSetReal(4, G_MIN, G_MAX); gaSig.assign(4, 6.0); gaFit = fit29; gaMin = true;
    vector<double> best, hist, init(4, 30.0);
    double bf = runGA(60, 120, 0.5, best, hist);
    printRow(V("Signal", "Initial green(s)", "Optimised green(s)"), 18);
    for (int i = 0; i < 4; i++) printRow(V("S" + Si(i + 1), Sd(init[i], 1), Sd(best[i], 1)), 18);
    double w0 = trafficWait(init);
    cout << "\nAverage waiting time: initial = " << w0 << " s  ->  optimised = " << bf << " s (" << 100 * (1 - bf / w0) << "% lower)\n";
}

// ===================================================================
// PROBLEM 30: Economic load dispatch - GA
// ===================================================================
double fit30(vector<double>& g) { vector<double> p = g; eldRepair(p); return eldCost(p); }
void problem30() {
    banner(30, "Economic Load Dispatch - Genetic Algorithm");
    gaMode = 1; gaN = 5; gaLo.assign(5, 0); gaHi.assign(5, 0); gaSig.assign(5, 15.0);
    for (int i = 0; i < 5; i++) { gaLo[i] = GP[i][0]; gaHi[i] = GP[i][1]; }
    gaFit = fit30; gaMin = true;
    vector<double> best, hist;
    runGA(80, 200, 0.5, best, hist);
    eldRepair(best);
    double tot = 0;
    printRow(V("Generator", "Pmin", "Pmax", "GA output (MW)"));
    for (int i = 0; i < 5; i++) { printRow(V("G" + Si(i + 1), Si((int)GP[i][0]), Si((int)GP[i][1]), Sd(best[i]))); tot += best[i]; }
    vector<double> ref = eldLambda();
    cout << "\nDemand = " << DEMAND << " MW  total generation = " << tot << " MW   Total cost (GA) = " << eldCost(best) << " Rs/h\n";
    cout << "Analytical (equal incremental cost) cost = " << eldCost(ref) << " Rs/h   <- reference\n";
}

// ===================================================================
// PROBLEM 31: Network routing - GA  (priority encoding of the path)
// ===================================================================
Graph NETG;
double fit31(vector<double>& g) { vector<int> p; if (!netDecode(NETG, g, 0, 9, p)) return 1000; return pathCost(NETG, p); }
void problem31() {
    banner(31, "Network Routing Optimisation - Genetic Algorithm");
    NETG = Graph(); buildNet(NETG, 0);
    gaSetReal(10, 0, 1); gaFit = fit31; gaMin = true;
    vector<double> best, hist;
    double bf = runGA(60, 60, 0.4, best, hist);
    vector<int> p; netDecode(NETG, best, 0, 9, p);
    cout << "Routers 0..9, source = 0, destination = 9\nBest route: " << pathStr(NETG, p) << " | total cost = " << bf << "\n";
    vector<int> dp; double dc = dijkstra(NETG, 0, 9, dp);
    cout << "Dijkstra reference: " << pathStr(NETG, dp) << " | cost = " << dc << "\n";
}

// ===================================================================
// PROBLEM 32: Feature selection - GA (20 binary genes)
// ===================================================================
void problem32() {
    banner(32, "Feature Selection - Genetic Algorithm (20 binary genes)");
    fsInit();
    gaSetInt(20, 2); gaFit = fsFit; gaMin = false;
    vector<double> best, hist;
    double bf = runGA(30, 25, 0.5, best, hist);
    cout << "Best fitness (CV accuracy - 0.01*features) = " << bf << "\n";
    fsReport(best);
}

// ===================================================================
// PROBLEM 33: Neural-network hyper-parameter optimisation - GA
// ===================================================================
void problem33() {
    banner(33, "Neural Network Hyper-parameter Optimisation - Genetic Algorithm");
    mlpInit();
    gaMode = 1; gaN = 4;
    double lo[4] = {-4, 1, 4, 0}, hi[4] = {-1, 3, 64, 3};
    gaLo.assign(lo, lo + 4); gaHi.assign(hi, hi + 4); gaSig.assign(4, 0);
    for (int i = 0; i < 4; i++) gaSig[i] = 0.3 * (hi[i] - lo[i]);
    gaFit = mlpFit; gaMin = false;
    vector<double> best, hist;
    double bf = runGA(8, 6, 0.6, best, hist);
    cout << "Best validation accuracy per generation:"; for (size_t i = 0; i < hist.size(); i++) cout << " " << hist[i];
    cout << "\n"; mlpShow(best);
    vector<double> def; def.push_back(-3); def.push_back(1); def.push_back(32); def.push_back(1);
    cout << "Validation accuracy = " << bf << "   Test accuracy = " << mlpTest(best) << "\n";
    cout << "Default MLP (lr=1e-3, 1 layer x 32, batch 32) test accuracy = " << mlpTest(def) << "\n";
}

// ===================================================================
// PROBLEM 34: Wireless sensor placement - GA
// ===================================================================
double fit34(vector<double>& g) {                                     // gene triple = (x, y, active flag)
    vector<double> sx, sy;
    for (int i = 0; i < 14; i++) if (g[3 * i + 2] > 0.5) { sx.push_back(g[3 * i]); sy.push_back(g[3 * i + 1]); }
    double cov, ov; coverage(sx, sy, cov, ov);
    return cov * 100 - 1.5 * sx.size() - 8 * ov;                      // coverage reward - sensor cost - overlap penalty
}
void problem34() {
    banner(34, "Wireless Sensor Placement - Genetic Algorithm");
    gridInit();
    int K = 14;
    gaMode = 1; gaN = 3 * K; gaLo.assign(gaN, 0); gaHi.assign(gaN, AREA); gaSig.assign(gaN, 8.0);
    for (int i = 0; i < K; i++) { gaHi[3 * i + 2] = 1; gaSig[3 * i + 2] = 0.5; }
    gaFit = fit34; gaMin = false;
    vector<double> best, hist;
    runGA(80, 150, 0.7, best, hist);
    vector<double> sx, sy;
    for (int i = 0; i < K; i++) if (best[3 * i + 2] > 0.5) { sx.push_back(best[3 * i]); sy.push_back(best[3 * i + 1]); }
    double cov, ov; coverage(sx, sy, cov, ov);
    cout << "Area 100x100, sensing radius " << SENSE_R << "\nSensors used: " << sx.size() << " / " << K << "   Coverage = " << cov * 100 << "%   Overlap ratio = " << ov << "\n";
    for (size_t i = 0; i < sx.size(); i++) cout << "   sensor " << i + 1 << ": (" << sx[i] << ", " << sy[i] << ")\n";
}

// ===================================================================
//                 PARTICLE SWARM OPTIMISATION ENGINE (35-46)
//   continuous PSO: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x),  x = x + v  (clipped to [lo,hi])
// ===================================================================
double (*psoFit)(vector<double>&) = 0;
void (*psoRepair)(vector<double>&) = 0;
vector<double> psoLo, psoHi;

void psoSetBounds(int D, double lo, double hi) { psoLo.assign(D, lo); psoHi.assign(D, hi); }
double runPSO(int D, int np, int iters, bool minimize, vector<double>& gbest, vector<double>& hist) {
    double w = 0.72, c1 = 1.5, c2 = 1.5;
    vector<vector<double> > X(np, vector<double>(D)), V(np, vector<double>(D)), pb(np);
    vector<double> pf(np);
    for (int i = 0; i < np; i++) {
        for (int d = 0; d < D; d++) {
            X[i][d] = rndR(psoLo[d], psoHi[d]);
            V[i][d] = rndR(-(psoHi[d] - psoLo[d]), psoHi[d] - psoLo[d]) * 0.1;
        }
        if (psoRepair) psoRepair(X[i]);
        pb[i] = X[i]; pf[i] = psoFit(X[i]);
    }
    int gi = 0;
    for (int i = 1; i < np; i++) if (minimize ? pf[i] < pf[gi] : pf[i] > pf[gi]) gi = i;
    gbest = pb[gi]; double gfit = pf[gi];
    hist.clear();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < np; i++) {
            for (int d = 0; d < D; d++) {
                double vmax = 0.5 * (psoHi[d] - psoLo[d]);
                V[i][d] = w * V[i][d] + c1 * rnd() * (pb[i][d] - X[i][d]) + c2 * rnd() * (gbest[d] - X[i][d]);
                V[i][d] = clampD(V[i][d], -vmax, vmax);
                X[i][d] = clampD(X[i][d] + V[i][d], psoLo[d], psoHi[d]);
            }
            if (psoRepair) psoRepair(X[i]);
            double f = psoFit(X[i]);
            if (minimize ? f < pf[i] : f > pf[i]) { pf[i] = f; pb[i] = X[i]; }
            if (minimize ? pf[i] < gfit : pf[i] > gfit) { gfit = pf[i]; gbest = pb[i]; }
        }
        hist.push_back(gfit);
    }
    return gfit;
}
// Binary PSO: sigmoid(velocity) = probability that a bit is 1. Maximises psoFit.
double runBinaryPSO(int D, int np, int iters, vector<double>& gbest, vector<double>& hist) {
    double w = 0.8, c1 = 1.5, c2 = 1.5, vmax = 4.0;
    vector<vector<double> > X(np, vector<double>(D)), V(np, vector<double>(D)), pb(np);
    vector<double> pf(np);
    for (int i = 0; i < np; i++) {
        for (int d = 0; d < D; d++) { X[i][d] = rand() % 2; V[i][d] = rndR(-1, 1); }
        pb[i] = X[i]; pf[i] = psoFit(X[i]);
    }
    int gi = 0;
    for (int i = 1; i < np; i++) if (pf[i] > pf[gi]) gi = i;
    gbest = pb[gi]; double gfit = pf[gi];
    hist.clear();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < np; i++) {
            for (int d = 0; d < D; d++) {
                V[i][d] = clampD(w * V[i][d] + c1 * rnd() * (pb[i][d] - X[i][d]) + c2 * rnd() * (gbest[d] - X[i][d]), -vmax, vmax);
                X[i][d] = (rnd() < 1.0 / (1.0 + exp(-V[i][d]))) ? 1 : 0;
            }
            double f = psoFit(X[i]);
            if (f > pf[i]) { pf[i] = f; pb[i] = X[i]; }
            if (pf[i] > gfit) { gfit = pf[i]; gbest = pb[i]; }
        }
        hist.push_back(gfit);
    }
    return gfit;
}
vector<int> argsort(vector<double>& x) {
    vector<pair<double, int> > p;
    for (size_t i = 0; i < x.size(); i++) p.push_back(make_pair(x[i], (int)i));
    sort(p.begin(), p.end());
    vector<int> r; for (size_t i = 0; i < p.size(); i++) r.push_back(p[i].second);
    return r;
}

// ===================================================================
// PROBLEM 35: Traffic signal timing - PSO
// ===================================================================
void problem35() {
    banner(35, "Traffic Signal Timing Optimisation - Particle Swarm Optimisation");
    psoSetBounds(4, G_MIN, G_MAX); psoFit = trafficWait; psoRepair = 0;
    vector<double> best, hist, init(4, 30.0);
    double bf = runPSO(4, 30, 100, true, best, hist);
    cout << "Particle = 4 green durations in [" << G_MIN << ", " << G_MAX << "] s;  w=0.72, c1=c2=1.5\n";
    printRow(V("Signal", "Initial green(s)", "PSO green(s)"), 18);
    for (int i = 0; i < 4; i++) printRow(V("S" + Si(i + 1), Sd(init[i], 1), Sd(best[i], 1)), 18);
    cout << "\nAverage waiting time: initial = " << trafficWait(init) << " s  ->  PSO = " << bf << " s\n";
}

// ===================================================================
// PROBLEM 36: EV fleet energy - PSO  (random-key encoding: argsort gives visiting order)
// ===================================================================
double fit36(vector<double>& x) { vector<int> p = argsort(x); return evCost(p); }
void problem36() {
    banner(36, "Electric Vehicle Fleet Energy Minimisation - Particle Swarm Optimisation");
    evInit();
    vector<int> before(30); for (int i = 0; i < 30; i++) before[i] = i;
    double e0 = evCost(before);
    psoSetBounds(30, 0, 1); psoFit = fit36; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(30, 40, 200, true, best, hist);
    cout << "Energy BEFORE optimisation (customers in index order): " << e0 << " kWh\n\nPSO solution:\n";
    vector<int> p = argsort(best); evPrint(p);
    cout << "\nEnergy AFTER optimisation: " << bf << " kWh   (saving " << 100 * (1 - bf / e0) << "%)\n";
}

// ===================================================================
// PROBLEM 37: Cloud VM allocation - PSO
// ===================================================================
double fit37(vector<double>& x) { vector<int> a(20); for (int i = 0; i < 20; i++) a[i] = min(9, (int)x[i]); return vmEval(a); }
void problem37() {
    banner(37, "Cloud Task-to-VM Allocation - Particle Swarm Optimisation");
    vmInit();
    psoSetBounds(20, 0, 10); psoFit = fit37; psoRepair = 0;
    vector<double> best, hist;
    runPSO(20, 60, 300, true, best, hist);
    vector<int> before(20); for (int t = 0; t < 20; t++) before[t] = t % 10;
    vmReport("BEFORE (round-robin)", before); cout << "\n";
    vector<int> a(20); for (int i = 0; i < 20; i++) a[i] = min(9, (int)best[i]);
    vmReport("AFTER  (PSO)", a);
}

// ===================================================================
// PROBLEM 38: Sensor placement for maximum coverage - PSO
// ===================================================================
double fit38(vector<double>& x) {
    vector<double> sx, sy;
    for (size_t i = 0; i + 1 < x.size(); i += 2) { sx.push_back(x[i]); sy.push_back(x[i + 1]); }
    double cov, ov; coverage(sx, sy, cov, ov);
    return cov;
}
void problem38() {
    banner(38, "Wireless Sensor Placement for Maximum Coverage - Particle Swarm Optimisation");
    gridInit();
    int K = 12;
    psoSetBounds(2 * K, 0, AREA); psoFit = fit38; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(2 * K, 40, 150, false, best, hist);
    cout << "Area 100x100, " << K << " sensors, sensing radius " << SENSE_R << "\n";
    for (int i = 0; i < K; i++) cout << "   sensor " << i + 1 << ": (" << best[2 * i] << ", " << best[2 * i + 1] << ")\n";
    cout << "MAXIMUM COVERAGE = " << bf * 100 << "%\n";
}

// ===================================================================
// PROBLEM 39: Economic load dispatch - PSO
// ===================================================================
void problem39() {
    banner(39, "Economic Load Dispatch - Particle Swarm Optimisation");
    psoLo.assign(5, 0); psoHi.assign(5, 0);
    for (int i = 0; i < 5; i++) { psoLo[i] = GP[i][0]; psoHi[i] = GP[i][1]; }
    psoFit = eldCost; psoRepair = eldRepair;                          // repair keeps sum(P) = demand
    vector<double> best, hist;
    double bf = runPSO(5, 40, 150, true, best, hist);
    double tot = 0;
    printRow(V("Generator", "Pmin", "Pmax", "PSO output (MW)"));
    for (int i = 0; i < 5; i++) { printRow(V("G" + Si(i + 1), Si((int)GP[i][0]), Si((int)GP[i][1]), Sd(best[i]))); tot += best[i]; }
    vector<double> ref = eldLambda();
    cout << "\nTotal generation = " << tot << " MW   Minimum cost (PSO) = " << bf << " Rs/h\n";
    cout << "Analytical reference cost = " << eldCost(ref) << " Rs/h\n";
}

// ===================================================================
// PROBLEM 40: Production allocation (cost + time) - PSO
// ===================================================================
double DEM40[4] = {100, 80, 60, 120};
double PT40[4][3] = {{.10,.12,.15},{.20,.15,.18},{.12,.10,.14},{.08,.09,.07}};     // hours per unit
double UC40[4][3] = {{5,6,7},{8,7,6},{6,5,7},{4,5,4}};                              // cost per unit
double CAP40[3] = {16, 14, 12};
void alloc40(vector<double>& x, double u[4][3]) {                     // x -> share of each product on each machine
    for (int p = 0; p < 4; p++) {
        double s = 0; for (int m = 0; m < 3; m++) s += x[p * 3 + m] + 1e-9;
        for (int m = 0; m < 3; m++) u[p][m] = DEM40[p] * (x[p * 3 + m] + 1e-9) / s;
    }
}
double fit40(vector<double>& x) {
    double u[4][3], hrs[3] = {0, 0, 0}, cost = 0, pen = 0, mx = 0;
    alloc40(x, u);
    for (int p = 0; p < 4; p++) for (int m = 0; m < 3; m++) { hrs[m] += u[p][m] * PT40[p][m]; cost += u[p][m] * UC40[p][m]; }
    for (int m = 0; m < 3; m++) { mx = max(mx, hrs[m]); pen += max(0.0, hrs[m] - CAP40[m]); }
    return cost + 20 * mx + 1000 * pen;
}
void problem40() {
    banner(40, "Production Allocation (cost + time) - Particle Swarm Optimisation");
    psoSetBounds(12, 0, 1); psoFit = fit40; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(12, 40, 200, true, best, hist);
    double u[4][3], hrs[3] = {0, 0, 0}, cost = 0, mx = 0;
    alloc40(best, u);
    printRow(V("Product", "Machine M1", "Machine M2", "Machine M3"));
    for (int p = 0; p < 4; p++) {
        printRow(V("P" + Si(p + 1), Sd(u[p][0], 1), Sd(u[p][1], 1), Sd(u[p][2], 1)));
        for (int m = 0; m < 3; m++) { hrs[m] += u[p][m] * PT40[p][m]; cost += u[p][m] * UC40[p][m]; }
    }
    for (int m = 0; m < 3; m++) mx = max(mx, hrs[m]);
    cout << "\nMachine hours: " << hrs[0] << " " << hrs[1] << " " << hrs[2] << "  (capacity 16 14 12)\n";
    cout << "Total cost = " << cost << "   Completion time (busiest machine) = " << mx << " h   Fitness = " << bf << "\n";
}

// ===================================================================
// PROBLEM 41: Water distribution pumping energy - PSO
// ===================================================================
double DEM41[5] = {30, 20, 25, 15, 35};
double E41[3][5] = {{1.0,1.4,2.0,2.5,3.0},{2.2,1.0,1.2,1.8,2.4},{3.0,2.1,1.5,1.0,1.1}};   // kWh per m3
double PIPE41 = 25, PUMP41 = 60;
void repair41(vector<double>& x) {                                    // top up every area to its demand using the cheapest pipes
    for (int i = 0; i < 15; i++) x[i] = clampD(x[i], 0, PIPE41);
    for (int a = 0; a < 5; a++) {
        double deficit = DEM41[a];
        for (int s = 0; s < 3; s++) deficit -= x[s * 5 + a];
        int order[3] = {0, 1, 2};
        for (int i = 0; i < 3; i++) for (int j = i + 1; j < 3; j++) if (E41[order[j]][a] < E41[order[i]][a]) swap(order[i], order[j]);
        for (int k = 0; k < 3 && deficit > 0; k++) {
            int s = order[k];
            double add = min(deficit, PIPE41 - x[s * 5 + a]);
            x[s * 5 + a] += add; deficit -= add;
        }
    }
}
double fit41(vector<double>& x) {
    double e = 0, sq = 0, pen = 0;
    for (int s = 0; s < 3; s++) {
        double tot = 0;
        for (int a = 0; a < 5; a++) { e += E41[s][a] * x[s * 5 + a]; sq += x[s * 5 + a] * x[s * 5 + a]; tot += x[s * 5 + a]; }
        pen += max(0.0, tot - PUMP41);
    }
    return e + 0.01 * sq + 1000 * pen;
}
void problem41() {
    banner(41, "Water Distribution - Pumping Energy Minimisation using PSO");
    psoSetBounds(15, 0, PIPE41); psoFit = fit41; psoRepair = repair41;
    vector<double> best, hist;
    double bf = runPSO(15, 60, 300, true, best, hist);
    printRow(V("Pump", "Area1", "Area2", "Area3", "Area4", "Area5"), 9);
    double del[5] = {0, 0, 0, 0, 0};
    for (int s = 0; s < 3; s++) {
        vector<string> row; row.push_back("P" + Si(s + 1)); double t = 0;
        for (int a = 0; a < 5; a++) { row.push_back(Sd(best[s * 5 + a], 1)); t += best[s * 5 + a]; del[a] += best[s * 5 + a]; }
        row.push_back(Sd(t, 1)); printRow(row, 9);
    }
    cout << "\nDelivered :"; for (int a = 0; a < 5; a++) cout << " " << del[a];
    cout << "\nDemand    :"; for (int a = 0; a < 5; a++) cout << " " << DEM41[a];
    cout << "\nMinimum pumping energy = " << bf << " kWh\n";
}

// ===================================================================
// PROBLEM 42: Solar panel tilt angle - PSO (1 dimension)
// ===================================================================
double solarEnergy(double betaDeg) {                                  // clear-sky annual energy (kWh/m2), site latitude 20 N
    double phi = 20.0 * PI / 180, b = betaDeg * PI / 180, total = 0;
    for (int day = 1; day < 366; day += 5) {
        double dec = 23.45 * sin(360.0 * (284 + day) / 365.0 * PI / 180) * PI / 180;
        for (int k = -12; k <= 12; k++) {                             // hour angle -90..+90 deg in half-hour steps
            double w = 15.0 * (k * 0.5) * PI / 180;
            double cz = sin(phi) * sin(dec) + cos(phi) * cos(dec) * cos(w);          // cos(zenith)
            if (cz <= 0.05) continue;
            double ci = sin(dec) * sin(phi - b) + cos(dec) * cos(phi - b) * cos(w);  // cos(incidence angle)
            double dni = 1.353 * pow(0.7, pow(1.0 / cz, 0.678));
            total += dni * max(ci, 0.0) + 0.1 * dni * cz * (1 + cos(b)) / 2;
        }
    }
    return total * 0.5 * 5;
}
double fit42(vector<double>& x) { return solarEnergy(x[0]); }
void problem42() {
    banner(42, "Solar Panel Tilt Angle Optimisation - Particle Swarm Optimisation");
    psoSetBounds(1, 0, 90); psoFit = fit42; psoRepair = 0;
    vector<double> best, hist;
    runPSO(1, 15, 30, false, best, hist);
    cout << "Site latitude assumed = 20 deg N, clear-sky model, panel faces the equator, tilt limits 0-90 deg\n";
    double area = 1000, eff = 0.18, angs[3] = {0, 45, best[0]};
    string nm[3] = {"Initial (flat, 0 deg)", "Initial (45 deg)", "PSO optimum"};
    for (int i = 0; i < 3; i++)
        cout << "  " << pad(nm[i], 22) << ": tilt = " << angs[i] << " deg -> " << solarEnergy(angs[i]) << " kWh/m2/yr  => "
             << solarEnergy(angs[i]) * area * eff / 1000 << " MWh/yr for 1000 m2 @ 18%\n";
    int scan = 0; double bs = -1;
    for (int a = 0; a <= 90; a++) { double e = solarEnergy(a); if (e > bs) { bs = e; scan = a; } }
    cout << "  Brute-force scan optimum (1 deg steps) = " << scan << " deg\n";
}

// ===================================================================
// PROBLEM 43: Neural-network hyper-parameters - PSO
// ===================================================================
void problem43() {
    banner(43, "Neural Network Hyper-parameter Optimisation - Particle Swarm Optimisation");
    mlpInit();
    double lo[4] = {-4, 1, 4, 0}, hi[4] = {-1, 3, 64, 3};
    psoLo.assign(lo, lo + 4); psoHi.assign(hi, hi + 4);
    psoFit = mlpFit; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(4, 8, 6, false, best, hist);
    cout << "gBest validation accuracy per iteration:"; for (size_t i = 0; i < hist.size(); i++) cout << " " << hist[i];
    cout << "\n"; mlpShow(best);
    vector<double> def; def.push_back(-3); def.push_back(1); def.push_back(32); def.push_back(1);
    cout << "BEFORE (default lr=1e-3, 1x32, batch 32): val = " << mlpFit(def) << "  test = " << mlpTest(def) << "\n";
    cout << "AFTER  (PSO)                            : val = " << bf << "  test = " << mlpTest(best) << "\n";
    cout << "(If test accuracy does not improve, the search over-fitted the small validation set.)\n";
}

// ===================================================================
// PROBLEM 44: Feature selection - Binary PSO
// ===================================================================
void problem44() {
    banner(44, "Feature Selection - Binary Particle Swarm Optimisation");
    fsInit();
    psoFit = fsFit;
    vector<double> best, hist;
    double bf = runBinaryPSO(20, 20, 25, best, hist);
    cout << "Best fitness (CV accuracy - 0.01*features) = " << bf << "\n";
    fsReport(best);
}

// ===================================================================
// PROBLEM 45: Network routing - PSO  (fitness = 0.6*cost + 0.4*delay)
// ===================================================================
Graph NETC;
double fit45(vector<double>& x) { vector<int> p; if (!netDecode(NETC, x, 0, 9, p)) return 1000; return pathCost(NETC, p); }
void problem45() {
    banner(45, "Network Routing Optimisation - Particle Swarm Optimisation");
    NETC = Graph(); buildNet(NETC, 2);
    psoSetBounds(10, 0, 1); psoFit = fit45; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(10, 60, 150, true, best, hist);
    vector<int> p; netDecode(NETC, best, 0, 9, p);
    Graph gc, gd; buildNet(gc, 0); buildNet(gd, 1);
    cout << "Fitness of a link = 0.6*cost + 0.4*delay\nPSO path     : " << pathStr(NETC, p) << " | weighted cost = " << bf
         << " (cost " << pathCost(gc, p) << ", delay " << pathCost(gd, p) << ")\n";
    vector<int> dp; double dc = dijkstra(NETC, 0, 9, dp);
    cout << "Dijkstra ref : " << pathStr(NETC, dp) << " | weighted cost = " << dc << "\n";
}

// ===================================================================
// PROBLEM 46: Image segmentation - PSO + multilevel Otsu
// ===================================================================
int IMG[120][120];
double OTSU_H[256];
void makeImage() {                                                    // dark background, grey organ, bright lesion + noise
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) {
        double v = 40;
        if ((y - 60.0) * (y - 60.0) + (x - 60.0) * (x - 60.0) < (120 * 0.38) * (120 * 0.38)) v = 120;
        if ((y - 48.0) * (y - 48.0) + (x - 66.0) * (x - 66.0) < (120 * 0.12) * (120 * 0.12)) v = 210;
        v += gauss() * 12;
        IMG[y][x] = (int)clampD(floor(v), 0, 255);
    }
    for (int i = 0; i < 256; i++) OTSU_H[i] = 0;
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) OTSU_H[IMG[y][x]]++;
}
double otsuVar(vector<int>& t) {                                      // sum_k w_k * (mu_k - mu_total)^2   (maximise)
    double total = 0, muT = 0;
    for (int i = 0; i < 256; i++) total += OTSU_H[i];
    for (int i = 0; i < 256; i++) muT += i * OTSU_H[i] / total;
    vector<int> e; e.push_back(0);
    vector<int> ts = t; sort(ts.begin(), ts.end());
    for (size_t i = 0; i < ts.size(); i++) e.push_back(ts[i]);
    e.push_back(256);
    double var = 0;
    for (size_t k = 0; k + 1 < e.size(); k++) {
        double w = 0, mu = 0;
        for (int i = e[k]; i < e[k + 1]; i++) { w += OTSU_H[i] / total; mu += i * OTSU_H[i] / total; }
        if (w > 0) { mu /= w; var += w * (mu - muT) * (mu - muT); }
    }
    return var;
}
double fit46(vector<double>& x) { vector<int> t; t.push_back(roundI(x[0])); t.push_back(roundI(x[1])); return otsuVar(t); }
void problem46() {
    banner(46, "Medical Image Segmentation - PSO with Otsu between-class variance");
    makeImage();
    psoSetBounds(2, 1, 254); psoFit = fit46; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(2, 20, 40, false, best, hist);
    vector<int> t; t.push_back(roundI(best[0])); t.push_back(roundI(best[1])); sort(t.begin(), t.end());
    cout << "Synthetic 3-region image (background / organ / lesion), 2 thresholds -> 3 classes\n";
    cout << "PSO thresholds = [" << t[0] << ", " << t[1] << "]   between-class variance = " << bf << "\n";
    double bv = -1; int b1 = 0, b2 = 0;                                // exhaustive reference
    for (int a = 1; a < 254; a++) for (int b = a + 1; b < 255; b++) {
        vector<int> tt; tt.push_back(a); tt.push_back(b);
        double v = otsuVar(tt);
        if (v > bv) { bv = v; b1 = a; b2 = b; }
    }
    cout << "Exhaustive Otsu reference = [" << b1 << ", " << b2 << "]   variance = " << bv << "\n";
    int cnt[3] = {0, 0, 0};
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) { int p = IMG[y][x]; cnt[(p >= t[0]) + (p >= t[1])]++; }
    for (int c = 0; c < 3; c++) cout << "   class " << c << ": " << cnt[c] << " pixels\n";
}

// ===================================================================
//                    ANT COLONY OPTIMISATION (47-58)
// ===================================================================
// ---- ACO for the travelling salesman problem (47, 50) ----
int TN = 0;
double TD[12][12];
double acoTSP(int ants, int iters, double alpha, double beta, double rho, double Q, vector<int>& bestTour, vector<double>& hist) {
    double tau[12][12], eta[12][12], bestLen = INF;
    for (int i = 0; i < TN; i++) for (int j = 0; j < TN; j++) { tau[i][j] = 1; eta[i][j] = 1.0 / (TD[i][j] + (i == j ? 1 : 0)); }
    hist.clear();
    for (int it = 0; it < iters; it++) {
        vector<vector<int> > tours; vector<double> lens;
        for (int a = 0; a < ants; a++) {
            vector<int> tour; tour.push_back(0);
            vector<bool> vis(TN, false); vis[0] = true;
            while ((int)tour.size() < TN) {
                int i = tour.back();
                vector<int> cand; vector<double> w;
                for (int j = 0; j < TN; j++) if (!vis[j]) { cand.push_back(j); w.push_back(pow(tau[i][j], alpha) * pow(eta[i][j], beta)); }
                int nx = cand[pickWeighted(w)];
                tour.push_back(nx); vis[nx] = true;
            }
            double L = 0;
            for (int k = 0; k < TN; k++) L += TD[tour[k]][tour[(k + 1) % TN]];
            tours.push_back(tour); lens.push_back(L);
            if (L < bestLen) { bestLen = L; bestTour = tour; }
        }
        for (int i = 0; i < TN; i++) for (int j = 0; j < TN; j++) tau[i][j] *= (1 - rho);       // evaporation
        for (size_t a = 0; a < tours.size(); a++)                                                  // deposit
            for (int k = 0; k < TN; k++) {
                int x = tours[a][k], y = tours[a][(k + 1) % TN];
                tau[x][y] += Q / lens[a]; tau[y][x] += Q / lens[a];
            }
        hist.push_back(bestLen);
    }
    bestTour.push_back(0);
    return bestLen;
}

// ---- ACO for the shortest path in a graph (48, 49) ----
double acoPath(Graph& g, int src, int dst, int ants, int iters, double alpha, double beta, double rho, double Q, vector<int>& best, vector<double>& hist) {
    int n = g.n();
    vector<vector<double> > tau(n, vector<double>(n, 1.0));
    double bestLen = INF;
    hist.clear();
    for (int it = 0; it < iters; it++) {
        vector<vector<int> > sols; vector<double> lens;
        for (int a = 0; a < ants; a++) {
            vector<int> path; path.push_back(src);
            vector<bool> vis(n, false); vis[src] = true;
            int u = src; bool dead = false;
            while (u != dst) {
                vector<int> cand; vector<double> w;
                for (size_t k = 0; k < g.adj[u].size(); k++) {
                    int v = g.adj[u][k].first;
                    if (vis[v]) continue;
                    cand.push_back(v); w.push_back(pow(tau[u][v], alpha) * pow(1.0 / g.adj[u][k].second, beta));
                }
                if (cand.empty()) { dead = true; break; }              // dead end -> ant dies
                u = cand[pickWeighted(w)]; path.push_back(u); vis[u] = true;
            }
            if (dead) continue;
            double L = pathCost(g, path);
            sols.push_back(path); lens.push_back(L);
            if (L < bestLen) { bestLen = L; best = path; }
        }
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) tau[i][j] *= (1 - rho);
        for (size_t s = 0; s < sols.size(); s++)
            for (size_t k = 0; k + 1 < sols[s].size(); k++) { int x = sols[s][k], y = sols[s][k + 1]; tau[x][y] += Q / lens[s]; tau[y][x] += Q / lens[s]; }
        if (bestLen < INF)                                              // elitist ant: reinforce best-so-far path again
            for (size_t k = 0; k + 1 < best.size(); k++) { int x = best[k], y = best[k + 1]; tau[x][y] += 2 * Q / bestLen; tau[y][x] += 2 * Q / bestLen; }
        hist.push_back(bestLen);
    }
    return bestLen;
}

// ===================================================================
// PROBLEM 47: Delivery route optimisation - ACO (warehouse + 10 customers)
// ===================================================================
void problem47() {
    banner(47, "Delivery Route Optimisation - Ant Colony Optimisation (warehouse + 10 customers)");
    TN = 11; CX[0] = 50; CY[0] = 50;
    for (int i = 1; i < 11; i++) { CX[i] = rndR(0, 100); CY[i] = rndR(0, 100); }
    cout << "Distance matrix (rounded):\n";
    for (int i = 0; i < TN; i++) {
        cout << "  ";
        for (int j = 0; j < TN; j++) {
            TD[i][j] = sqrt((CX[i] - CX[j]) * (CX[i] - CX[j]) + (CY[i] - CY[j]) * (CY[i] - CY[j]));
            cout << setw(4) << (int)floor(TD[i][j] + 0.5);
        }
        cout << "\n";
    }
    vector<int> tour; vector<double> hist;
    double L = acoTSP(8, 60, 1, 2, 0.5, 100, tour, hist);
    cout << "\nParameters: ants=8, iterations=60, alpha=1, beta=2, evaporation rho=0.5, Q=100\nBest route  : ";
    for (size_t i = 0; i < tour.size(); i++) { if (i) cout << " -> "; if (tour[i] == 0) cout << "W"; else cout << tour[i]; }
    cout << "\nMinimum distance = " << L << "   (initial best " << hist[0] << ")\n";
}

// ===================================================================
// PROBLEM 48: Ambulance shortest-time route - ACO
// ===================================================================
void problem48() {
    banner(48, "Ambulance Shortest-Time Route - Ant Colony Optimisation");
    string r[14][2] = {{"Hospital","I1"},{"Hospital","I2"},{"I1","I3"},{"I1","I4"},{"I2","I4"},{"I2","I5"},{"I3","I6"},
                       {"I4","I6"},{"I4","I5"},{"I5","I7"},{"I6","Emergency"},{"I7","Emergency"},{"I3","I4"},{"I6","I7"}};
    double w[14] = {4, 6, 5, 8, 3, 7, 6, 4, 2, 5, 5, 6, 2, 3};
    Graph g;
    for (int i = 0; i < 14; i++) g.edge(r[i][0], r[i][1], w[i]);
    g.sortAdj();
    vector<int> best, dp; vector<double> hist;
    double L = acoPath(g, g.id["Hospital"], g.id["Emergency"], 30, 80, 1, 1, 0.1, 5, best, hist);
    cout << "tau init = 1; P(next) ~ tau^1 * (1/time)^1; evaporation 0.1; deposit = Q/time, Q=5 (+ elitist ant)\n";
    cout << "ACO route : " << pathStr(g, best) << " | time = " << L << " min\n";
    double dc = dijkstra(g, g.id["Hospital"], g.id["Emergency"], dp);
    cout << "Dijkstra  : " << pathStr(g, dp) << " | time = " << dc << " min\n";
}

// ===================================================================
// PROBLEM 49: Network routing - ACO
// ===================================================================
void problem49() {
    banner(49, "Network Routing Optimisation - Ant Colony Optimisation");
    Graph g; buildNet(g, 0);
    vector<int> best, dp; vector<double> hist;
    double L = acoPath(g, 0, 9, 30, 80, 1, 1, 0.1, 5, best, hist);
    cout << "ACO path : " << pathStr(g, best) << " | total cost = " << L << "\n";
    cout << "Dijkstra : "; double dc = dijkstra(g, 0, 9, dp); cout << pathStr(g, dp) << " | cost = " << dc << "\n";
}

// ===================================================================
// PROBLEM 50: Tourist itinerary - ACO (hotel + 8 attractions)
// ===================================================================
void problem50() {
    banner(50, "Tourist Route Recommendation - Ant Colony Optimisation (hotel + 8 attractions)");
    string names[9] = {"Hotel", "Fort", "Museum", "Lake", "Temple", "Garden", "Market", "Palace", "Beach"};
    TN = 9;
    for (int i = 0; i < 9; i++) { CX[i] = rndR(0, 20); CY[i] = rndR(0, 20); }
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) TD[i][j] = sqrt((CX[i] - CX[j]) * (CX[i] - CX[j]) + (CY[i] - CY[j]) * (CY[i] - CY[j]));
    vector<int> tour; vector<double> hist;
    double L = acoTSP(15, 80, 1, 3, 0.5, 50, tour, hist);
    cout << "Optimised itinerary:\n";
    for (size_t i = 0; i + 1 < tour.size(); i++)
        cout << "  " << i + 1 << ". " << pad(names[tour[i]], 8) << " -> " << pad(names[tour[i + 1]], 8) << " " << TD[tour[i]][tour[i + 1]] << " km\n";
    cout << "TOTAL DISTANCE = " << L << " km\n";
    vector<int> p(8); for (int i = 0; i < 8; i++) p[i] = i + 1;        // brute force all 8! tours (reference)
    double best = INF;
    do {
        double d = TD[0][p[0]];
        for (int i = 0; i + 1 < 8; i++) d += TD[p[i]][p[i + 1]];
        d += TD[p[7]][0];
        best = min(best, d);
    } while (next_permutation(p.begin(), p.end()));
    cout << "Brute-force optimum (8! tours) = " << best << " km\n";
}

// ===================================================================
// PROBLEM 51: Job sequencing - ACO (10 jobs, 5 machines, precedence)
// ===================================================================
int PT51[10][5];
double makespan51(vector<int>& seq) {                                 // flow-shop completion time
    double C[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < seq.size(); i++) {
        double prev = 0;
        for (int m = 0; m < 5; m++) { C[m] = max(C[m], prev) + PT51[seq[i]][m]; prev = C[m]; }
    }
    return C[4];
}
void problem51() {
    banner(51, "Production Job Sequencing - Ant Colony Optimisation (10 jobs, 5 machines)");
    int n = 10;
    for (int j = 0; j < n; j++) for (int m = 0; m < 5; m++) PT51[j][m] = (rnd() < 0.25) ? 0 : rndI(1, 8);   // 0 = machine not needed
    for (int j = 0; j < n; j++) if (PT51[j][0] == 0) PT51[j][0] = 1;
    int prec[5][2] = {{0,3},{1,4},{2,5},{3,8},{6,9}};                   // job a must come before job b
    cout << "Processing-time matrix (jobs x machines):\n";
    for (int j = 0; j < n; j++) { cout << "  J" << j << ":"; for (int m = 0; m < 5; m++) cout << " " << PT51[j][m]; cout << "\n"; }
    double tau[11][10], eta[10];
    for (int i = 0; i <= n; i++) for (int j = 0; j < n; j++) tau[i][j] = 1;
    for (int j = 0; j < n; j++) { int s = 0; for (int m = 0; m < 5; m++) s += PT51[j][m]; eta[j] = 1.0 / s; }
    vector<int> best; double bl = INF;
    for (int it = 0; it < 60; it++) {
        vector<vector<int> > seqs; vector<double> lens;
        for (int a = 0; a < 15; a++) {
            vector<int> seq; vector<bool> done(n, false); int prev = n;
            while ((int)seq.size() < n) {
                vector<int> cand; vector<double> w;
                for (int j = 0; j < n; j++) {
                    if (done[j]) continue;
                    bool ready = true;
                    for (int p = 0; p < 5; p++) if (prec[p][1] == j && !done[prec[p][0]]) ready = false;   // predecessors finished?
                    if (ready) { cand.push_back(j); w.push_back(tau[prev][j] * eta[j] * eta[j]); }
                }
                int j = cand[pickWeighted(w)];
                seq.push_back(j); done[j] = true; prev = j;
            }
            double L = makespan51(seq);
            seqs.push_back(seq); lens.push_back(L);
            if (L < bl) { bl = L; best = seq; }
        }
        for (int i = 0; i <= n; i++) for (int j = 0; j < n; j++) tau[i][j] *= 0.6;
        for (size_t s = 0; s < seqs.size(); s++) {
            int p = n;
            for (int k = 0; k < n; k++) { tau[p][seqs[s][k]] += 20.0 / lens[s]; p = seqs[s][k]; }
        }
    }
    vector<int> base(n); for (int i = 0; i < n; i++) base[i] = i;
    cout << "Precedence (a before b): 0<3 1<4 2<5 3<8 6<9\nBaseline sequence 0..9 makespan: " << makespan51(base) << "\nACO sequence :";
    for (int i = 0; i < n; i++) cout << " " << best[i];
    cout << "\nMINIMUM COMPLETION TIME = " << bl << "\n";
}

// ===================================================================
// PROBLEM 52: Warehouse robot path - ACO on a grid
// ===================================================================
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
// PROBLEM 53: EV route planning with charging stations - ACO
// ===================================================================
// nodes: 0 Start, 1 A, 2 B, 3 C, 4 D, 5 S1, 6 S2, 7 S3, 8 Dest
string N53[9] = {"Start", "A", "B", "C", "D", "S1", "S2", "S3", "Dest"};
double DI53[9][9], EN53[9][9];
double BATT53 = 30, CHG53 = 10;
double refCost53 = INF; vector<int> refPath53, refChg53;
double cost53(vector<int>& path, int charges) {
    double d = 0; for (size_t i = 0; i + 1 < path.size(); i++) d += DI53[path[i]][path[i + 1]];
    return d + CHG53 * charges;
}
void dfs53(int u, double b, vector<int>& path, vector<int>& ch) {     // exhaustive search (reference)
    if (u == 8) { double c = cost53(path, ch.size()); if (c < refCost53) { refCost53 = c; refPath53 = path; refChg53 = ch; } return; }
    for (int v = 0; v < 9; v++) {
        if (DI53[u][v] == 0 || find(path.begin(), path.end(), v) != path.end() || EN53[u][v] > b + 1e-9) continue;
        double nb = b - EN53[u][v];
        bool station = (v >= 5 && v <= 7);
        path.push_back(v);
        if (station) { bool charged = nb < BATT53; if (charged) ch.push_back(v); dfs53(v, BATT53, path, ch); if (charged) ch.pop_back(); }
        else dfs53(v, nb, path, ch);
        path.pop_back();
    }
}
void problem53() {
    banner(53, "Electric Vehicle Route Planning with Charging Stations - Ant Colony Optimisation");
    double r[15][4] = {{0,1,40,10},{0,2,55,14},{1,3,50,13},{1,5,30,7},{2,5,25,6.5},{2,4,60,16},{5,3,40,10},{5,6,45,11},
                       {3,8,70,18},{3,6,35,9},{6,8,50,13},{4,7,30,8},{7,8,45,11},{4,8,85,22},{1,2,35,9}};
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) { DI53[i][j] = 0; EN53[i][j] = 0; }
    for (int i = 0; i < 15; i++) {
        int u = (int)r[i][0], v = (int)r[i][1];
        DI53[u][v] = DI53[v][u] = r[i][2]; EN53[u][v] = EN53[v][u] = r[i][3];
    }
    double tau[9][9];
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) tau[i][j] = 1;
    vector<int> best, bestCh; double bc = INF;
    for (int it = 0; it < 60; it++) {
        vector<vector<int> > sols; vector<double> costs;
        for (int a = 0; a < 20; a++) {
            int u = 0; double b = BATT53; vector<int> path, chg; path.push_back(0); bool dead = false;
            while (u != 8) {
                vector<int> cand; vector<double> w;
                for (int v = 0; v < 9; v++) {
                    if (DI53[u][v] == 0 || find(path.begin(), path.end(), v) != path.end() || EN53[u][v] > b + 1e-9) continue;   // battery constraint
                    cand.push_back(v); w.push_back(tau[u][v] * pow(1.0 / DI53[u][v], 2));
                }
                if (cand.empty()) { dead = true; break; }
                int v = cand[pickWeighted(w)];
                b -= EN53[u][v]; u = v; path.push_back(u);
                if (u >= 5 && u <= 7) { if (b < BATT53) chg.push_back(u); b = BATT53; }                                   // recharge to full
            }
            if (dead) continue;
            double c = cost53(path, chg.size());
            sols.push_back(path); costs.push_back(c);
            if (c < bc) { bc = c; best = path; bestCh = chg; }
        }
        for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) tau[i][j] *= 0.6;
        for (size_t s = 0; s < sols.size(); s++)
            for (size_t k = 0; k + 1 < sols[s].size(); k++) { int x = sols[s][k], y = sols[s][k + 1]; tau[x][y] += 100.0 / costs[s]; tau[y][x] += 100.0 / costs[s]; }
    }
    refCost53 = INF; vector<int> p0, c0; p0.push_back(0);
    dfs53(0, BATT53, p0, c0);
    cout << "Battery " << BATT53 << " kWh, each charging stop = " << CHG53 << " km-equivalent. Stations: S1 S2 S3\n";
    cout << "ACO route     : "; for (size_t i = 0; i < best.size(); i++) cout << (i ? " -> " : "") << N53[best[i]];
    cout << " | charging stops: " << bestCh.size() << " | cost = " << bc << "\n";
    cout << "Exhaustive ref: "; for (size_t i = 0; i < refPath53.size(); i++) cout << (i ? " -> " : "") << N53[refPath53[i]];
    cout << " | charging stops: " << refChg53.size() << " | cost = " << refCost53 << "\n";
}

// ===================================================================
// PROBLEM 54: Water pipeline network design (min installation cost) - ACO
// ===================================================================
void problem54() {
    banner(54, "Water Distribution Network Design (minimum installation cost) - Ant Colony Optimisation");
    int n = 8;
    double px[8], py[8], cost[8][8], tau[8][8];
    for (int i = 0; i < n; i++) { px[i] = rndR(0, 20); py[i] = rndR(0, 20); }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { cost[i][j] = floor(sqrt((px[i] - px[j]) * (px[i] - px[j]) + (py[i] - py[j]) * (py[i] - py[j])) * 10 + 0.5); tau[i][j] = 1; }
    vector<pair<int, int> > best; double bc = INF;
    for (int it = 0; it < 60; it++) {
        vector<vector<pair<int, int> > > sols; vector<double> costs;
        for (int a = 0; a < 15; a++) {
            vector<bool> in(n, false); in[0] = true; int cnt = 1;
            vector<pair<int, int> > edges; double total = 0;
            while (cnt < n) {                                             // grow a tree from the reservoir, guided by pheromone
                vector<pair<int, int> > cand; vector<double> w;
                for (int i = 0; i < n; i++) if (in[i]) for (int j = 0; j < n; j++) if (!in[j]) {
                    cand.push_back(make_pair(i, j)); w.push_back(tau[i][j] * pow(1.0 / (cost[i][j] + 1e-9), 3));
                }
                pair<int, int> e = cand[pickWeighted(w)];
                in[e.second] = true; cnt++; edges.push_back(e); total += cost[e.first][e.second];
            }
            sols.push_back(edges); costs.push_back(total);
            if (total < bc) { bc = total; best = edges; }
        }
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) tau[i][j] *= 0.6;
        for (size_t s = 0; s < sols.size(); s++)
            for (size_t k = 0; k < sols[s].size(); k++) { int i = sols[s][k].first, j = sols[s][k].second; tau[i][j] += 100 / costs[s]; tau[j][i] += 100 / costs[s]; }
    }
    // Kruskal minimum spanning tree = exact optimum (reference)
    vector<vector<double> > edges;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) { vector<double> e; e.push_back(cost[i][j]); e.push_back(i); e.push_back(j); edges.push_back(e); }
    sort(edges.begin(), edges.end());
    int par[8]; for (int i = 0; i < n; i++) par[i] = i;
    double kc = 0;
    for (size_t k = 0; k < edges.size(); k++) {
        int a = (int)edges[k][1], b = (int)edges[k][2];
        while (par[a] != a) a = par[a];
        while (par[b] != b) b = par[b];
        if (a != b) { par[a] = b; kc += edges[k][0]; }
    }
    cout << "Pipeline network chosen by ACO:\n";
    for (size_t k = 0; k < best.size(); k++) cout << "   " << (best[k].first == 0 ? "Reservoir" : "A" + Si(best[k].first)) << " -- A" << best[k].second << "  cost " << cost[best[k].first][best[k].second] << "\n";
    cout << "TOTAL INSTALLATION COST (ACO) = " << bc << "   |   optimal (Kruskal MST) = " << kc << "\n";
}

// ===================================================================
// PROBLEM 55: Feature selection - ACO
// ===================================================================
void problem55() {
    banner(55, "Feature Selection - Ant Colony Optimisation");
    fsInit();
    double eta[20], tau[20], maxRel = 0;
    for (int f = 0; f < 20; f++) {                                       // heuristic = class separation of each feature
        double m[2] = {0, 0}, c[2] = {0, 0}, v = 0;
        for (size_t i = 0; i < FS_TR.X.size(); i++) { m[FS_TR.y[i]] += FS_TR.X[i][f]; c[FS_TR.y[i]]++; }
        m[0] /= c[0]; m[1] /= c[1];
        for (size_t i = 0; i < FS_TR.X.size(); i++) { double d = FS_TR.X[i][f] - m[FS_TR.y[i]]; v += d * d; }
        v = sqrt(v / FS_TR.X.size());
        eta[f] = fabs(m[1] - m[0]) / (v + 1e-9); maxRel = max(maxRel, eta[f]); tau[f] = 1;
    }
    for (int f = 0; f < 20; f++) eta[f] = eta[f] / maxRel + 0.05;
    vector<double> best; double bf = -INF;
    for (int it = 0; it < 20; it++) {
        vector<vector<double> > masks; vector<double> fits;
        for (int a = 0; a < 12; a++) {
            int k = rndI(3, 10);
            vector<int> avail; for (int i = 0; i < 20; i++) avail.push_back(i);
            vector<double> mask(20, 0);
            for (int s = 0; s < k; s++) {                                // ant builds a subset feature by feature
                vector<double> w; for (size_t i = 0; i < avail.size(); i++) w.push_back(tau[avail[i]] * eta[avail[i]] * eta[avail[i]]);
                int pi = pickWeighted(w);
                mask[avail[pi]] = 1; avail.erase(avail.begin() + pi);
            }
            double f = fsFit(mask);
            masks.push_back(mask); fits.push_back(f);
            if (f > bf) { bf = f; best = mask; }
        }
        for (int f = 0; f < 20; f++) tau[f] *= 0.7;
        for (int t = 0; t < 3; t++) {                                    // the 3 best ants deposit pheromone
            int bi = 0; for (size_t i = 1; i < fits.size(); i++) if (fits[i] > fits[bi]) bi = i;
            for (int f = 0; f < 20; f++) if (masks[bi][f] > 0.5) tau[f] += 2 * fits[bi];
            fits[bi] = -INF;
        }
    }
    cout << "Best fitness (CV accuracy - 0.01*features) = " << bf << "\n";
    fsReport(best);
}

// ===================================================================
// PROBLEM 56: Image segmentation - ACO threshold search
// ===================================================================
void problem56() {
    banner(56, "Medical Image Segmentation - Ant Colony Optimisation (threshold search)");
    makeImage();
    double smooth[256], mx = 0, eta[256], tau[2][256];
    for (int i = 0; i < 256; i++) {                                      // moving average of histogram (window 9)
        double s = 0; for (int k = -4; k <= 4; k++) if (i + k >= 0 && i + k < 256) s += OTSU_H[i + k];
        smooth[i] = s / 9; mx = max(mx, smooth[i]);
    }
    for (int i = 0; i < 256; i++) { eta[i] = 1.0 / (1.0 + smooth[i] / mx * 20); tau[0][i] = tau[1][i] = 1; }   // valleys = good thresholds
    vector<int> best; double bf = -1;
    for (int it = 0; it < 40; it++) {
        vector<vector<int> > ts; vector<double> fs;
        for (int a = 0; a < 20; a++) {
            vector<int> t; int low = 1;
            for (int k = 0; k < 2; k++) {                                // thresholds are chosen in increasing order
                int hiLim = 255 - (1 - k) * 10;
                vector<int> lv; vector<double> w;
                for (int x = low; x < hiLim; x++) { lv.push_back(x); w.push_back(tau[k][x] * eta[x] * eta[x]); }
                int x = lv[pickWeighted(w)];
                t.push_back(x); low = x + 10;
            }
            double f = otsuVar(t);
            ts.push_back(t); fs.push_back(f);
            if (f > bf) { bf = f; best = t; }
        }
        for (int k = 0; k < 2; k++) for (int i = 0; i < 256; i++) tau[k][i] *= 0.7;
        for (int r = 0; r < 3; r++) {
            int bi = 0; for (size_t i = 1; i < fs.size(); i++) if (fs[i] > fs[bi]) bi = i;
            for (int k = 0; k < 2; k++) for (int x = max(0, ts[bi][k] - 2); x <= min(255, ts[bi][k] + 2); x++) tau[k][x] += fs[bi] / bf;
            fs[bi] = -1;
        }
    }
    double bv = -1; int b1 = 0, b2 = 0;
    for (int a = 1; a < 254; a++) for (int b = a + 1; b < 255; b++) { vector<int> t; t.push_back(a); t.push_back(b); double v = otsuVar(t); if (v > bv) { bv = v; b1 = a; b2 = b; } }
    vector<int> man; man.push_back(100); man.push_back(200);
    cout << "ACO thresholds         = [" << best[0] << ", " << best[1] << "]   between-class variance = " << bf << "\n";
    cout << "Exhaustive Otsu        = [" << b1 << ", " << b2 << "]   between-class variance = " << bv << "\n";
    cout << "Manual guess (100,200) = [100, 200]   between-class variance = " << otsuVar(man) << "\n";
}

// ===================================================================
// PROBLEM 57: Communication tower placement - ACO (coverage vs cost)
// ===================================================================
void problem57() {
    banner(57, "Communication Tower Placement - Ant Colony Optimisation (coverage vs cost)");
    gridInit();
    int n = 25; double RAD = 22, TARGET = 0.95;
    double lx[25], ly[25], cost[25], tau[25];
    static bool cov[25][2500];
    for (int i = 0; i < n; i++) {
        lx[i] = 10 + 20 * (i % 5) + rndR(-8, 8); ly[i] = 10 + 20 * (i / 5) + rndR(-8, 8); cost[i] = rndI(10, 30); tau[i] = 1;   // 5x5 jittered grid of candidate sites
        for (int p = 0; p < 2500; p++) cov[i][p] = ((GPX[p] - lx[i]) * (GPX[p] - lx[i]) + (GPY[p] - ly[i]) * (GPY[p] - ly[i]) <= RAD * RAD);
    }
    vector<int> best; double bc = INF;
    // ACO loop
    for (int it = 0; it < 50; it++) {
        vector<vector<int> > sols; vector<double> costs;
        for (int a = 0; a < 15; a++) {
            vector<bool> covered(2500, false), used(n, false);
            vector<int> chosen; int cnt = 0;
            while (cnt < TARGET * 2500 && (int)chosen.size() < n) {
                vector<double> w(n, 0); double sum = 0;
                for (int i = 0; i < n; i++) {
                    if (used[i]) continue;
                    int gain = 0; for (int p = 0; p < 2500; p++) if (cov[i][p] && !covered[p]) gain++;
                    w[i] = tau[i] * pow((double)gain / cost[i], 2); sum += w[i];
                }
                if (sum == 0) break;
                int i = pickWeighted(w);
                used[i] = true; chosen.push_back(i);
                for (int p = 0; p < 2500; p++) if (cov[i][p] && !covered[p]) { covered[p] = true; cnt++; }
            }
            if (cnt >= TARGET * 2500) {
                double c = 0; for (size_t k = 0; k < chosen.size(); k++) c += cost[chosen[k]];
                sols.push_back(chosen); costs.push_back(c);
                if (c < bc) { bc = c; best = chosen; }
            }
        }
        for (int i = 0; i < n; i++) tau[i] *= 0.7;
        for (size_t s = 0; s < sols.size(); s++) for (size_t k = 0; k < sols[s].size(); k++) tau[sols[s][k]] += 100 / costs[s];
    }
    // plain greedy reference: always take the best coverage-per-cost tower
    vector<bool> covered(2500, false), used(n, false); vector<int> gch; int cnt = 0; double gc = 0;
    while (cnt < TARGET * 2500 && (int)gch.size() < n) {
        int bi = -1; double bg = -1;
        for (int i = 0; i < n; i++) {
            if (used[i]) continue;
            int gain = 0; for (int p = 0; p < 2500; p++) if (cov[i][p] && !covered[p]) gain++;
            if ((double)gain / cost[i] > bg) { bg = (double)gain / cost[i]; bi = i; }
        }
        used[bi] = true; gch.push_back(bi); gc += cost[bi];
        for (int p = 0; p < 2500; p++) if (cov[bi][p] && !covered[p]) { covered[p] = true; cnt++; }
    }
    cout << n << " candidate sites, coverage radius " << RAD << ", target coverage " << TARGET * 100 << "%\n";
    if (best.empty()) { cout << "ACO found no feasible solution\n"; return; }
    sort(best.begin(), best.end());
    cout << "ACO towers : "; for (size_t i = 0; i < best.size(); i++) cout << best[i] << " ";
    cout << "| cost = " << bc << "\n";
    cout << "Greedy ref : " << gch.size() << " towers | cost = " << gc << "\n";
    for (size_t k = 0; k < best.size(); k++) cout << "   tower at site " << best[k] << ": (" << lx[best[k]] << ", " << ly[best[k]] << ")  cost " << cost[best[k]] << "\n";
}

// ===================================================================
// PROBLEM 58: Examination timetable - ACO
// ===================================================================
void problem58() {
    banner(58, "Examination Timetable Optimisation - Ant Colony Optimisation");
    int n = 8, slots = 5;
    bool conf[8][8]; int deg[8] = {0};
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) conf[i][j] = false;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (rnd() < 0.45) { conf[i][j] = conf[j][i] = true; deg[i]++; deg[j]++; }
    double tau[8][5];
    for (int i = 0; i < n; i++) for (int t = 0; t < slots; t++) tau[i][t] = 1;
    vector<int> best; int bf = 1000000;
    for (int it = 0; it < 60 && bf > 0; it++) {
        vector<vector<int> > sols; vector<int> fs;
        for (int a = 0; a < 15; a++) {
            vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
            for (int i = n - 1; i > 0; i--) swap(order[i], order[rand() % (i + 1)]);          // random tie-break ...
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (deg[order[j]] > deg[order[i]]) swap(order[i], order[j]);   // ... most-constrained first
            vector<int> sl(n, -1);
            for (int k = 0; k < n; k++) {
                int s = order[k];
                vector<double> w;
                for (int t = 0; t < slots; t++) {
                    int c = 0; for (int o = 0; o < n; o++) if (conf[s][o] && sl[o] == t) c++;
                    w.push_back(tau[s][t] * pow(1.0 / (1 + 10 * c), 2));
                }
                sl[s] = pickWeighted(w);
            }
            int f = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (conf[i][j] && sl[i] == sl[j]) f++;
            sols.push_back(sl); fs.push_back(f);
            if (f < bf) { bf = f; best = sl; }
        }
        for (int i = 0; i < n; i++) for (int t = 0; t < slots; t++) tau[i][t] *= 0.7;
        for (size_t s = 0; s < sols.size(); s++) for (int i = 0; i < n; i++) tau[i][sols[s][i]] += 1.0 / (1 + fs[s]);
    }
    cout << "Conflicting pairs:";
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (conf[i][j]) cout << " (" << i + 1 << "," << j + 1 << ")";
    cout << "\n";
    printRow(V("Subject", "Slot"));
    for (int i = 0; i < n; i++) printRow(V("Sub" + Si(i + 1), Si(best[i] + 1)));
    cout << "\nConflicts (same-slot pairs with common students) = " << bf << "\n";
}

// ===================================================================
// PROBLEMS 59, 60: Warehouse robot navigation - A* and Best-First
// ===================================================================
void problem59() {
    banner(59, "Warehouse Robot Navigation on a 6x6 grid - A* Search");
    initWarehouse();
    vector<pair<int, int> > none, path; int ex;
    cout << "Grid (S start, G goal, # obstacle):\n"; showGrid(WAREHOUSE, none);
    gridSearch(WAREHOUSE, true, false, path, ex);
    cout << "\nA* path found with " << path.size() - 1 << " moves; nodes expanded = " << ex << "\nPath:";
    for (size_t i = 0; i < path.size(); i++) cout << " (" << path[i].first << "," << path[i].second << ")";
    cout << "\n"; showGrid(WAREHOUSE, path);
}
void problem60() {
    banner(60, "Warehouse Robot Navigation on a 6x6 grid - Best First Search");
    initWarehouse();
    vector<pair<int, int> > none, path, ap; int ex, ex2;
    cout << "Grid (S start, G goal, # obstacle):\n"; showGrid(WAREHOUSE, none);
    gridSearch(WAREHOUSE, false, false, path, ex);
    cout << "\nBest-first path found with " << path.size() - 1 << " moves; nodes expanded = " << ex << "\nPath:";
    for (size_t i = 0; i < path.size(); i++) cout << " (" << path[i].first << "," << path[i].second << ")";
    cout << "\n"; showGrid(WAREHOUSE, path);
    gridSearch(WAREHOUSE, true, false, ap, ex2);
    cout << "For comparison A* needs " << ap.size() - 1 << " moves (optimal) and expands " << ex2 << " nodes.\n";
    cout << "Best-first uses only h(n): fast, but the path is not guaranteed to be shortest.\n";
}

// ===================================================================
//                                MENU
// ===================================================================
const char* TITLES[63] = {"",
 "Ambulance dispatch - A*", "Connect-3 - Minimax + Alpha-Beta", "Campus evacuation - BFS & DFS", "Hospital delivery robot - BFS & DFS",
 "Water supply connectivity - DFS & BFS", "Smart city A* + warehouse grid A*", "Tourist route - A*", "Tourist route - Greedy Best-First",
 "Warehouse robot - Goal Stack Planning", "Smart home - Goal Stack Planning", "Hospital admission - Goal Stack Planning", "Symposium - Partial Order Planning",
 "Tic-Tac-Toe - Minimax", "Exam timetable - CSP", "Classroom allocation - CSP", "Shift scheduling - CSP", "Map colouring - CSP",
 "Airline crew assignment - CSP", "Job scheduling - CSP", "Delivery vehicle assignment - CSP", "Project group allocation - CSP", "N-Queens - CSP",
 "Delivery route (TSP) - GA", "Employee-task assignment - GA", "Exam timetable - GA", "EV delivery energy - GA", "Production scheduling - GA",
 "Cloud task to VM - GA", "Traffic signal timing - GA", "Economic load dispatch - GA", "Network routing - GA", "Feature selection - GA",
 "Neural net hyper-parameters - GA", "Sensor placement - GA", "Traffic signal timing - PSO", "EV fleet energy - PSO", "Cloud task to VM - PSO",
 "Sensor placement - PSO", "Economic load dispatch - PSO", "Production allocation - PSO", "Water pumping energy - PSO", "Solar panel tilt - PSO",
 "Neural net hyper-parameters - PSO", "Feature selection - Binary PSO", "Network routing - PSO", "Image segmentation - PSO (Otsu)",
 "Delivery route (TSP) - ACO", "Ambulance route - ACO", "Network routing - ACO", "Tourist itinerary - ACO", "Job sequencing - ACO",
 "Warehouse robot path - ACO", "EV route with charging - ACO", "Water network design - ACO", "Feature selection - ACO", "Image segmentation - ACO",
 "Tower placement - ACO", "Exam timetable - ACO", "Warehouse robot - A*", "Warehouse robot - Best First", "Timetable - DFS backtracking", "Timetable - CSP"};

void runProblem(int n) {
    switch (n) {
        case 1: problem1(); break;   case 2: problem2(); break;   case 3: problem3(); break;   case 4: problem4(); break;
        case 5: problem5(); break;   case 6: problem6(); break;   case 7: problem7(); break;   case 8: problem8(); break;
        case 9: problem9(); break;   case 10: problem10(); break; case 11: problem11(); break; case 12: problem12(); break;
        case 13: problem13(); break; case 14: problem14(); break; case 15: problem15(); break; case 16: problem16(); break;
        case 17: problem17(); break; case 18: problem18(); break; case 19: problem19(); break; case 20: problem20(); break;
        case 21: problem21(); break; case 22: problem22(); break; case 23: problem23(); break; case 24: problem24(); break;
        case 25: problem25(); break; case 26: problem26(); break; case 27: problem27(); break; case 28: problem28(); break;
        case 29: problem29(); break; case 30: problem30(); break; case 31: problem31(); break; case 32: problem32(); break;
        case 33: problem33(); break; case 34: problem34(); break; case 35: problem35(); break; case 36: problem36(); break;
        case 37: problem37(); break; case 38: problem38(); break; case 39: problem39(); break; case 40: problem40(); break;
        case 41: problem41(); break; case 42: problem42(); break; case 43: problem43(); break; case 44: problem44(); break;
        case 45: problem45(); break; case 46: problem46(); break; case 47: problem47(); break; case 48: problem48(); break;
        case 49: problem49(); break; case 50: problem50(); break; case 51: problem51(); break; case 52: problem52(); break;
        case 53: problem53(); break; case 54: problem54(); break; case 55: problem55(); break; case 56: problem56(); break;
        case 57: problem57(); break; case 58: problem58(); break; case 59: problem59(); break; case 60: problem60(); break;
        case 61: problem61(); break; case 62: problem62(); break;
        default: cout << "No problem numbered " << n << "\n";
    }
}

int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    initWarehouse();
    cout << "AI LAB - 62 problems\n\n";
    for (int i = 1; i <= 62; i++) cout << "  " << setw(2) << i << ". " << TITLES[i] << "\n";
    while (true) {
        cout << "\nEnter problem number (1-62), 0 = run all, -1 = quit: ";
        int n;
        if (!(cin >> n) || n < 0) break;
        if (n == 0) { interactive = false; for (int i = 1; i <= 62; i++) runProblem(i); }
        else { interactive = true; runProblem(n); }
    }
    return 0;
}