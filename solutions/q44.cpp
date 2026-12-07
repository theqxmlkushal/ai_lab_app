/*
 * AI Lab - Practice Problem 44: Feature selection - Binary PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q44.cpp -o q44
 * Run     : ./q44          (Windows: q44.exe)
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

struct Data { vector<vector<double> > X; vector<int> y; };
// first 'ninf' columns informative, next 'nred' are linear mixes of them, rest is noise
Data makeData(int n, int nf, int ninf, int nred, double flip) {
    Data d; d.X.assign(n, vector<double>(nf, 0)); d.y.assign(n, 0);
    double coef[10][10];
    for (int i = 0; i < ninf; i++) for (int j = 0; j < nred; j++) coef[i][j] = rndR(-1, 1);
    for (int i = 0; i < n; i++) {
        int y = rand() % 2;
        for (int j = 0; j < ninf; j++) d.X[i][j] = gauss() + (y ? 1.0 : -1.0);
        for (int j = 0; j < nred; j++) { double s = 0; for (int k = 0; k < ninf; k++) s += coef[k][j] * d.X[i][k]; d.X[i][ninf + j] = s; }
        for (int j = ninf + nred; j < nf; j++) d.X[i][j] = gauss();
        if (rnd() < flip) y = 1 - y;
        d.y[i] = y;
    }
    return d;
}
Data subset(Data& d, int from, int to) {
    Data s;
    for (int i = from; i < to; i++) { s.X.push_back(d.X[i]); s.y.push_back(d.y[i]); }
    return s;
}
// k-NN accuracy: train set (tr) and test set (te) restricted to the columns in 'cols'
double knnAcc(Data& tr, Data& te, vector<int>& cols, int k) {
    int correct = 0;
    for (size_t t = 0; t < te.X.size(); t++) {
        vector<pair<double, int> > d;
        for (size_t i = 0; i < tr.X.size(); i++) {
            double s = 0;
            for (size_t c = 0; c < cols.size(); c++) { double diff = te.X[t][cols[c]] - tr.X[i][cols[c]]; s += diff * diff; }
            d.push_back(make_pair(s, tr.y[i]));
        }
        sort(d.begin(), d.end());
        int ones = 0;
        for (int i = 0; i < k; i++) ones += d[i].second;
        int pred = (2 * ones > k) ? 1 : 0;
        if (pred == te.y[t]) correct++;
    }
    return (double)correct / te.X.size();
}
Data FS_ALL, FS_TR, FS_TE;
map<int, double> fsCache;
void fsInit() {
    FS_ALL = makeData(500, 20, 5, 5, 0.0);
    FS_TR = subset(FS_ALL, 0, 350); FS_TE = subset(FS_ALL, 350, 500);
    fsCache.clear();
}
// fitness of a feature mask = 3-fold CV accuracy of 5-NN - 0.01 * (number of features)
double fsFit(vector<double>& g) {
    int key = 0; vector<int> cols;
    for (size_t i = 0; i < g.size(); i++) if (g[i] > 0.5) { key |= (1 << i); cols.push_back(i); }
    if (cols.empty()) return 0;
    if (fsCache.count(key)) return fsCache[key];
    double acc = 0;
    for (int f = 0; f < 3; f++) {
        Data a, b;
        for (size_t i = 0; i < FS_TR.X.size(); i++) {
            Data& dst = ((int)i % 3 == f) ? b : a;
            dst.X.push_back(FS_TR.X[i]); dst.y.push_back(FS_TR.y[i]);
        }
        acc += knnAcc(a, b, cols, 5) / 3;
    }
    return fsCache[key] = acc - 0.01 * cols.size();
}
void fsReport(vector<double>& g) {
    vector<int> cols, all;
    for (size_t i = 0; i < g.size(); i++) { all.push_back(i); if (g[i] > 0.5) cols.push_back(i); }
    cout << "  Binary mask       : ";
    for (size_t i = 0; i < g.size(); i++) cout << (g[i] > 0.5 ? 1 : 0);
    cout << "\n  Selected features : ";
    for (size_t i = 0; i < cols.size(); i++) cout << cols[i] << " ";
    cout << "(" << cols.size() << " of 20)\n";
    cout << "  Test accuracy, all 20 features : " << knnAcc(FS_TR, FS_TE, all, 5) << "\n";
    cout << "  Test accuracy, selected subset : " << knnAcc(FS_TR, FS_TE, cols, 5) << "\n";
}

void problem44() {
    banner(44, "Feature Selection - Binary Particle Swarm Optimisation");
    fsInit();
    psoFit = fsFit;
    vector<double> best, hist;
    double bf = runBinaryPSO(20, 20, 25, best, hist);
    cout << "Best fitness (CV accuracy - 0.01*features) = " << bf << "\n";
    fsReport(best);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem44();
    return 0;
}
