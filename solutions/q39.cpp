/*
 * AI Lab - Practice Problem 39: Economic load dispatch - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q39.cpp -o q39
 * Run     : ./q39          (Windows: q39.exe)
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
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem39();
    return 0;
}
