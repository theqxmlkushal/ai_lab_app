/*
 * AI Lab - Practice Problem 41: Water pumping energy - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q41.cpp -o q41
 * Run     : ./q41          (Windows: q41.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem41();
    return 0;
}
