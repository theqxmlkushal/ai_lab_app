/*
 * AI Lab - Practice Problem 49: Network routing - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q49.cpp -o q49
 * Run     : ./q49          (Windows: q49.exe)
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

void problem49() {
    banner(49, "Network Routing Optimisation - Ant Colony Optimisation");
    Graph g; buildNet(g, 0);
    vector<int> best, dp; vector<double> hist;
    double L = acoPath(g, 0, 9, 30, 80, 1, 1, 0.1, 5, best, hist);
    cout << "ACO path : " << pathStr(g, best) << " | total cost = " << L << "\n";
    cout << "Dijkstra : "; double dc = dijkstra(g, 0, 9, dp); cout << pathStr(g, dp) << " | cost = " << dc << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem49();
    return 0;
}
