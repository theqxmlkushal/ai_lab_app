/*
 * AI Lab - Practice Problem 54: Water network design - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q54.cpp -o q54
 * Run     : ./q54          (Windows: q54.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem54();
    return 0;
}
