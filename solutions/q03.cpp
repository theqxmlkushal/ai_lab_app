/*
 * AI Lab - Practice Problem 3: Campus evacuation - BFS & DFS
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q03.cpp -o q03
 * Run     : ./q03          (Windows: q03.exe)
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
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem3();
    return 0;
}
