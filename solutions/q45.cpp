/*
 * AI Lab - Practice Problem 45: Network routing - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q45.cpp -o q45
 * Run     : ./q45          (Windows: q45.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem45();
    return 0;
}
