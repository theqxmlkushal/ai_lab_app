/*
 * AI Lab - Practice Problem 57: Tower placement - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q57.cpp -o q57
 * Run     : ./q57          (Windows: q57.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem57();
    return 0;
}
