/*
 * AI Lab - Practice Problem 1: Ambulance dispatch - A*
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q01.cpp -o q01
 * Run     : ./q01          (Windows: q01.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem1();
    return 0;
}
