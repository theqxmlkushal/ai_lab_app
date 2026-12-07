/*
 * AI Lab - Practice Problem 36: EV fleet energy - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q36.cpp -o q36
 * Run     : ./q36          (Windows: q36.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem36();
    return 0;
}
