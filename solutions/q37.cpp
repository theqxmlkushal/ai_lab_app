/*
 * AI Lab - Practice Problem 37: Cloud task to VM - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q37.cpp -o q37
 * Run     : ./q37          (Windows: q37.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem37();
    return 0;
}
